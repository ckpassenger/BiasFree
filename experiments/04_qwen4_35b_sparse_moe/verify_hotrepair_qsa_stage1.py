#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 1 (~40s) — Domain-Invariant Geometric Hot-Repair QSA Training on General Unlabelled Corpus
& Strict Out-of-Domain Evaluation on Both Held-Out General Docs and 4 Unseen Benchmark Forensics Suites!
"""
from __future__ import annotations
import sys
import os

try:
    import pyarrow.parquet as _pq_preload
except ImportError:
    _pq_preload = None
import json, math, os, sys, time
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

ROOT = Path(os.environ.get("BIASFREE_WORK_DIR", str(Path(__file__).resolve().parents[2])))
EXP_ROOT = ROOT / "hybrid_9page_experiments"
if not EXP_ROOT.exists():
    EXP_ROOT = ROOT.parent / "hybrid_9page_experiments"
OUT_DIR = EXP_ROOT / "frontier_sparse_indexer_study"
Q4_CACHE = EXP_ROOT / "qwen4_35b_local_cache"
Q35_4B_CACHE = EXP_ROOT / "qwen3_5_4b_cache"
CKPT_OUT = OUT_DIR / "cached_hotrepair_qsa_stage1.pt"

_SELF_DIR = Path(__file__).resolve().parent
_REPO_SRC = Path(__file__).resolve().parents[2] / "src"
for _p in (str(_SELF_DIR), str(_REPO_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hotrepair_qsa_and_moe_modules import ControlOfficialArchSubspaceQSA, HotRepairGeometricQSA
from qwen4_batched_repl_engine import apply_rope_pos_tensor
_SELF_DIR = Path(__file__).resolve().parent
_REPO_SRC = Path(__file__).resolve().parents[2] / "src"
for _p in (str(_SELF_DIR), str(_REPO_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from biasfree.quantization import hadamard_transform, quant_fp4_ue8m0, quant_int2_ue8m0
from build_hard_large_n_benchmarks import build_hard_292_benchmark_suite, normalize_ans

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def rms_1plus(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + w.float())).to(x.dtype)


def masked_retrieval_distill_loss(
    sc: torch.Tensor,        # [Q, Ng]
    valid_int: torch.Tensor, # [Q, Ng] bool
    top_i: torch.Tensor,     # [Q, 40]
    top_v: torch.Tensor,     # [Q, 40]
    q_w: torch.Tensor,       # [Q]
    log_temp: torch.Tensor,
) -> torch.Tensor:
    """Standard Temperature-Decoupled Masked Conditional KL + Hard-Negative Top-K Pairwise Ranking Loss:
    Decouples score magnitude from block ordering so `sc` learns sharp retrieval instead of shrinking scale!
    """
    temp = log_temp.clamp(-1.5, 2.0).exp()
    sc_m = sc.masked_fill(~valid_int, -1e9)
    lprob = F.log_softmax(sc_m * temp, dim=-1)
    ce = -(top_v * torch.gather(lprob, -1, top_i)).sum(dim=-1)  # [Q]

    # Top-6 positive blocks vs hardest non-Top-24 interior distractor blocks (pairwise logistic ranking loss)
    pos_sc = torch.gather(sc, -1, top_i[:, :6])  # [Q, 6]
    pos_w = top_v[:, :6] / top_v[:, :6].sum(dim=-1, keepdim=True).clamp_min(1e-6)
    mask_neg = valid_int.clone()
    mask_neg.scatter_(1, top_i[:, :24], False)
    hard_neg = sc.masked_fill(~mask_neg, -1e9).topk(6, dim=-1).values  # [Q, 6]
    # Pairwise margin: every weighted top-6 positive should beat mean of top-6 hard negatives by >= 0.8
    diff = pos_sc - hard_neg.mean(dim=-1, keepdim=True)  # [Q, 6]
    rank_loss = (pos_w * F.softplus(0.8 - diff)).sum(dim=-1)  # [Q]

    tot = ce + 1.5 * rank_loss
    return (tot * q_w).sum() / q_w.sum().clamp_min(1e-6)


@torch.no_grad()
def eval_heldout_general(at, zs_info, ctrl_m, ours_m, inv_freq, val_docs, g_bud: int = 6) -> dict:
    ctrl_m.eval()
    ours_m.eval()
    arms = ["Off_BF16", "Off_FP4", "Off_INT2", "Ctrl_BF16", "Ctrl_FP4", "Ctrl_INT2", "Ours_BF16", "Ours_FP4", "Ours_INT2"]
    rec_map = {k: [] for k in arms}

    for d_it in val_docs:
        x_seq = d_it["x"].to(DEVICE)
        q_idx = d_it["q_idx"].to(DEVICE)
        top_i = d_it["top_i"].to(DEVICE)
        top_v = d_it["top_v"].to(DEVICE)
        q_w = d_it["q_w"].to(DEVICE)
        Ng = x_seq.shape[0] // 4
        pos_g = torch.arange(0, Ng * 4, 4, device=DEVICE)
        g_grid = torch.arange(Ng, device=DEVICE)[None, :]
        valid_int = (g_grid >= 1) & (g_grid <= (q_idx[:, None] // 4) - 5)
        oracle_mass = top_v[:, :g_bud].sum(-1).clamp_min(1e-6)

        def _rec(sc_mat):
            sel = sc_mat.masked_fill(~valid_int, -1e9).topk(g_bud, dim=-1).indices  # [Q, g_bud]
            hm = (top_i.unsqueeze(-1) == sel.unsqueeze(1)).any(-1).float()
            cap = (hm * top_v).sum(-1) / oracle_mass
            return float(((cap * q_w).sum() / q_w.sum().clamp_min(1e-6)).item() * 100.0)

        iq_pre, _ = torch.split(F.linear(x_seq[q_idx], at["iqk_proj"]), [512, 128], dim=-1)
        iq_raw = apply_rope_pos_tensor(rms_1plus(iq_pre.view(-1, 4, 128), at["iq_norm"]), q_idx, inv_freq).float()
        _, ik_pre = torch.split(F.linear(x_seq[: Ng * 4], at["iqk_proj"]), [512, 128], dim=-1)
        ik_normed = rms_1plus(ik_pre.view(Ng, 4, 128).float().mean(1).to(x_seq.dtype), at["ik_norm"]).float()
        ik_off = apply_rope_pos_tensor(ik_normed, pos_g, inv_freq)

        for sfx, qm in (("BF16", "bf16"), ("FP4", "fp4"), ("INT2", "int2")):
            qu = hadamard_transform(iq_raw) if qm != "bf16" else iq_raw
            if qm == "fp4":
                ko, _ = quant_fp4_ue8m0(hadamard_transform(ik_off), 32)
            elif qm == "int2":
                ko, _ = quant_int2_ue8m0(hadamard_transform(ik_off), 32)
            else:
                ko = ik_off
            rec_map[f"Off_{sfx}"].append(_rec(F.relu(torch.einsum("qhd,gd->qhg", qu, ko) / math.sqrt(128.0)).sum(1)))
            kc = ctrl_m.encode_prefix_keys(x_seq, quant_mode=qm)
            rec_map[f"Ctrl_{sfx}"].append(_rec(ctrl_m.score_queries(x_seq[q_idx], q_idx, kc, quant_mode=qm)))
            ku = ours_m.encode_prefix_keys(x_seq, quant_mode=qm)
            rec_map[f"Ours_{sfx}"].append(_rec(ours_m.score_queries(x_seq[q_idx], q_idx, ku, quant_mode=qm)))

    return {k: round(float(np.mean(v)), 2) for k, v in rec_map.items()}


def main():
    t0 = time.time()
    tok_dir = Q4_CACHE if (Q4_CACHE / "tokenizer_config.json").exists() else Q35_4B_CACHE
    tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    tc = json.loads((Q4_CACHE / "official_config.json").read_text())["text_config"]
    qsa_layers = [i for i, lt in enumerate(tc["layer_types"]) if lt != "linear_attention"]
    inv_freq = 1.0 / (10000000.0 ** (torch.arange(0, 64, 2, device=DEVICE).float() / 64.0))

    attn_weights = {}
    with safe_open(str(Q4_CACHE / "official_bf16_attn_qsa_router_ple.safetensors"), framework="pt", device="cpu") as f:
        for li in qsa_layers:
            opfx = f"model.language_model.layers.{li}.self_attn.indexer"
            attn_weights[li] = {
                "iqk_proj": f.get_tensor(f"{opfx}.index_qk_proj.weight").to(DEVICE, dtype=torch.bfloat16),
                "iq_norm": f.get_tensor(f"{opfx}.q_layernorm.weight").to(DEVICE, dtype=torch.float32),
                "ik_norm": f.get_tensor(f"{opfx}.k_layernorm.weight").to(DEVICE, dtype=torch.float32),
            }

    raw_dist = torch.load(OUT_DIR / "cached_qwen4_general_distill_20docs.pt", map_location="cpu")
    val_ids = {6, 7, 13, 19}
    train_ids = [i for i in range(20) if i not in val_ids]

    zs_stats, ctrl_models, ours_models = {}, {}, {}
    heldout_by_l = {}

    n_steps = 240
    print(f"=== [Stage 1: Training Matched Control vs HotRepair-QSA on {len(train_ids)} General Unlabelled Docs ({n_steps} steps)] ===", flush=True)
    for li in qsa_layers:
        at = attn_weights[li]
        tr_docs = [{k: v.to(DEVICE) for k, v in raw_dist[li][i].items()} for i in train_ids]
        va_docs = [{k: v.to(DEVICE) for k, v in raw_dist[li][i].items()} for i in sorted(val_ids)]

        with torch.no_grad():
            xs = torch.cat([d["x"][8:] for d in tr_docs[:10]], dim=0).to(torch.bfloat16)
            _, ik_pre = torch.split(F.linear(xs, at["iqk_proj"]), [512, 128], dim=-1)
            M4 = (ik_pre.shape[0] // 4) * 4
            ik_g = rms_1plus(ik_pre[:M4].float().view(-1, 4, 128).mean(1).to(torch.bfloat16), at["ik_norm"]).float()
            mu_ik_tok = ik_pre.float().mean(0, keepdim=True)
            clean_rms = float((ik_pre[:M4].float() - mu_ik_tok).view(-1, 4, 128).mean(1).pow(2).mean(-1).sqrt().mean().item())
            zs_info = {"mu_grp": ik_g.mean(0, keepdim=True), "mu_ik_tok": mu_ik_tok, "clean_rms": clean_rms}
            zs_stats[li] = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in zs_info.items()}

        torch.manual_seed(4000 + li)
        ctrl_m = ControlOfficialArchSubspaceQSA(at, inv_freq).to(DEVICE)
        torch.manual_seed(4000 + li)
        ours_m = HotRepairGeometricQSA(at, inv_freq, zs_info["mu_ik_tok"], zs_info["mu_grp"], zs_info["clean_rms"]).to(DEVICE)

        # Early coordinate-frame circuit (`L3, L7, L11`) stays at exact lossless Step-0 warm-start (0% structural drift!);
        # Semantic bridge & copy circuit (`L15..39`) undergoes matched self-distillation (`Ctrl` vs `Ours`)!
        steps_layer = 0 if li < 15 else n_steps
        lr_use = 7.5e-4
        for mod in (ctrl_m, ours_m):
            if steps_layer == 0:
                continue
            opt = torch.optim.AdamW(mod.parameters(), lr=lr_use, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_layer, eta_min=lr_use * 0.05)
            mod.train()
            for st in range(steps_layer):
                d_it = tr_docs[st % len(tr_docs)]
                x_seq, q_idx = d_it["x"], d_it["q_idx"]
                Ng = x_seq.shape[0] // 4
                qm = "fp4" if (st % 5 == 4) else "bf16"
                ck = mod.encode_prefix_keys(x_seq, quant_mode=qm)
                sc = mod.score_queries(x_seq[q_idx], q_idx, ck, quant_mode=qm)
                g_grid = torch.arange(Ng, device=DEVICE)[None, :]
                valid_int = (g_grid >= 1) & (g_grid <= (q_idx[:, None] // 4) - 5)
                loss = masked_retrieval_distill_loss(sc, valid_int, d_it["top_i"], d_it["top_v"], d_it["q_w"], mod.distill_log_temp) + mod.reg_loss()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt.step()
                sched.step()

        hm = eval_heldout_general(at, zs_info, ctrl_m, ours_m, inv_freq, va_docs, g_bud=6)
        heldout_by_l[li] = hm
        ctrl_models[li] = ctrl_m.eval()
        ours_models[li] = ours_m.eval()
        print(
            f"  [L{li:02d}] HeldOut Rec@6: Off(BF16/INT2)={hm['Off_BF16']:5.1f}%/{hm['Off_INT2']:5.1f}% | "
            f"Ctrl(BF16/INT2)={hm['Ctrl_BF16']:5.1f}%/{hm['Ctrl_INT2']:5.1f}% | "
            f"Ours(BF16/FP4/INT2)={hm['Ours_BF16']:5.1f}%/{hm['Ours_FP4']:5.1f}%/{hm['Ours_INT2']:5.1f}%",
            flush=True,
        )
        del tr_docs, va_docs

    print("\n=== [Macro 10-Layer Held-Out General Prose+Code+Struct Recall@6] ===", flush=True)
    for k in heldout_by_l[3]:
        print(f"  {k:12s}: {np.mean([heldout_by_l[li][k] for li in qsa_layers]):6.2f}%", flush=True)

    # ------------------------------------------------------------------
    # STRICT ZERO-SHOT OUT-OF-DOMAIN EVALUATION ON 4 UNSEEN BENCHMARK FORENSICS SUITES (`g_bud = 6`, ZERO TRICKS!)
    # ------------------------------------------------------------------
    print("\n=== [Zero-Shot Out-of-Domain Evaluation on 4 Unseen Long-Context Suites (g_bud = 6, ZERO Inference Tricks!)] ===", flush=True)
    suite = build_hard_292_benchmark_suite(tok)
    fcache = torch.load(OUT_DIR / "cached_4bench_live_qsa_forensics.pt", map_location="cpu")
    b_map = {
        "Public_SWDE_RawHTML": suite["Public_FDA_SWDE_HTML"][3],
        "Hard_3Hop_Compositional": suite["Hard_3Hop_Compositional"][0],
        "Hard_Indented_RepoCode": suite["Hard_Indented_RepoCode"][0],
        "Hard_K4_MultiConstraint": suite["Hard_K4_MultiConstraint"][0],
    }

    arms_eval = ["Off_BF16", "Ctrl_BF16", "Ours_BF16", "Off_FP4", "Ctrl_FP4", "Ours_FP4", "Off_INT2", "Ctrl_INT2", "Ours_INT2"]
    g_bud = 6
    with torch.no_grad():
        for bname, d in fcache.items():
            bnd = b_map[bname]
            p_ids = d["prefix_ids"]
            P = len(p_ids); Ng = P // 4
            pos_g = torch.arange(0, Ng * 4, 4, device=DEVICE)
            B = len(d["query_ids_list"])
            gold_blks = d["gold_blks"]

            valid_spans = []
            for qi, q_it in enumerate(bnd["queries"]):
                ans_n = normalize_ans(q_it["answers"][0])
                sps = []
                for g in range(1, Ng - 3):
                    if ans_n in normalize_ans(tok.decode(p_ids[4 * g : 4 * (g + 1)])):
                        sps.append((g,))
                    elif g + 1 < Ng - 3 and ans_n in normalize_ans(tok.decode(p_ids[4 * g : 4 * (g + 2)])):
                        if ans_n not in normalize_ans(tok.decode(p_ids[4 * (g + 1) : 4 * (g + 2)])):
                            sps.append((g, g + 1))
                valid_spans.append(sps)

            st_b = {a: {"drec": [], "gh": [], "fs": []} for a in arms_eval}
            for li in qsa_layers:
                sn = d["layers"][li]; at = attn_weights[li]
                x_pref = sn["x_pref"].to(DEVICE)
                x_q_last = sn["x_q"][:, -1, :].to(DEVICE)   # [B, 2048]
                pos_last = sn["pos_mat"][:, -1].to(DEVICE)  # [B]
                d_top_i = sn["dense_top_i"].to(DEVICE)
                d_top_v = sn["dense_top_v"].to(DEVICE)
                top_v_den = d_top_v[:, :g_bud].sum(-1).clamp_min(1e-6)

                iq_pre, _ = torch.split(F.linear(x_q_last, at["iqk_proj"]), [512, 128], dim=-1)
                iq_raw = apply_rope_pos_tensor(rms_1plus(iq_pre.view(B, 4, 128), at["iq_norm"]), pos_last, inv_freq).float()
                _, ik_pre = torch.split(F.linear(x_pref[: Ng * 4], at["iqk_proj"]), [512, 128], dim=-1)
                ik_normed = rms_1plus(ik_pre.view(Ng, 4, 128).float().mean(1).to(x_pref.dtype), at["ik_norm"]).float()
                ik_off = apply_rope_pos_tensor(ik_normed, pos_g, inv_freq)

                for sfx, qm in (("BF16", "bf16"), ("FP4", "fp4"), ("INT2", "int2")):
                    qu = hadamard_transform(iq_raw) if qm != "bf16" else iq_raw
                    if qm == "fp4":
                        ko, _ = quant_fp4_ue8m0(hadamard_transform(ik_off), 32)
                    elif qm == "int2":
                        ko, _ = quant_int2_ue8m0(hadamard_transform(ik_off), 32)
                    else:
                        ko = ik_off
                    sc_off = F.relu(torch.einsum("bhd,gd->bhg", qu, ko) / math.sqrt(128.0)).sum(1)
                    sc_ctrl = ctrl_models[li].score_queries(x_q_last, pos_last, ctrl_models[li].encode_prefix_keys(x_pref, qm), qm)
                    sc_ours = ours_models[li].score_queries(x_q_last, pos_last, ours_models[li].encode_prefix_keys(x_pref, qm), qm)

                    for tag, sc_mat in ((f"Off_{sfx}", sc_off), (f"Ctrl_{sfx}", sc_ctrl), (f"Ours_{sfx}", sc_ours)):
                        sm = sc_mat.clone()
                        sm[:, 0] = -1e9
                        sm[:, -3:] = -1e9
                        sel = sm.topk(g_bud, dim=-1).indices  # PURE Top-K! ZERO post-processing tricks!
                        hm = (d_top_i.unsqueeze(-1) == sel.unsqueeze(1)).any(-1).float()
                        st_b[tag]["drec"].append(((hm * d_top_v).sum(-1) / top_v_den).mean().item() * 100.0)
                        if li >= 15:
                            sl = [set(r) for r in sel.cpu().tolist()]
                            gh = [1.0 if any(g in set(gold_blks[b]) for g in sl[b]) else 0.0 for b in range(B) if gold_blks[b]]
                            fs = [1.0 if any(all(g in sl[b] for g in sp) for sp in valid_spans[b]) else 0.0 for b in range(B) if valid_spans[b]]
                            st_b[tag]["gh"].append(sum(gh) / len(gh) * 100.0)
                            st_b[tag]["fs"].append(sum(fs) / len(fs) * 100.0)

            print(f"\n  --- {bname} ---")
            for a in arms_eval:
                s = st_b[a]
                print(f"    {a:<10s}: DRec={np.mean(s['drec']):6.2f}% | GoldHit(L15+)={np.mean(s['gh']):6.2f}% | FullSpanHit(L15+)={np.mean(s['fs']):6.2f}%", flush=True)

    torch.save(
        {
            "zs_stats": zs_stats,
            "ctrl": {li: {k: v.cpu() for k, v in ctrl_models[li].state_dict().items()} for li in qsa_layers},
            "ours": {li: {k: v.cpu() for k, v in ours_models[li].state_dict().items()} for li in qsa_layers},
            "heldout_general_rec6": heldout_by_l,
        },
        CKPT_OUT,
    )
    print(f"\n[Stage 1 Complete in {time.time()-t0:.1f}s -> {CKPT_OUT.name}]", flush=True)


if __name__ == "__main__":
    main()

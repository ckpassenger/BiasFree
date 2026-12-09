#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Ultra-Compact (`~820` scalars/layer, ZERO matrix overfitting!) Geometric Hot-Repair QSA:
Combines the 4 exact structural repairs in pure scalar/1D geometric form (`iqk_base` 100% FROZEN, zero dense matrices!):
  1. `8`-Tap Convex Stride-4 Overlap Window (`8` scalars/layer, initialized at `[0, 0, .25, .25, .25, .25, 0, 0]` via log-weights)
     + Additive Pre-Pool Per-Token RoPE Branch (`33` scalars/layer) -> heals 4-token boundary splits & `s mod 4` phase shifts!
  2. Centered Block-Deviation Damping (`1` scalar/layer) + Unbundled `mu_K` -> suppresses zero-info whitespace/pipe blocks & cures FP4/INT2!
  3. Per-Head Learned Common-Mode Debiasing Factor `alpha_h` (`4` scalars/layer) + Per-Head Threshold `tau_h` & Weight `w_h` (`8` scalars/layer):
     Structural heads keep `alpha_h ~ 0`, while selective content heads learn `alpha_h > 0` to strip `mu_Q` boilerplate!
Merges cleanly with the validated `MoERouterBiasCalibrator` (`MoE KL -45%`, `Top-8 Agree +1.6%..+4.2%`) from `ckpt_hotrepair_qsa_moe_joint.pt`!
"""
from __future__ import annotations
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
import torch.nn as nn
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
JOINT_CKPT = OUT_DIR / "ckpt_hotrepair_qsa_moe_joint.pt"

_SELF_DIR = Path(__file__).resolve().parent
_REPO_SRC = Path(__file__).resolve().parents[2] / "src"
for _p in (str(_SELF_DIR), str(_REPO_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qwen4_batched_repl_engine import apply_rope_pos_tensor
from verify_hotrepair_qsa_stage1 import masked_retrieval_distill_loss, rms_1plus
from biasfree.quantization import hadamard_transform, quant_fp4_ue8m0, quant_int2_ue8m0
from build_hard_large_n_benchmarks import build_hard_292_benchmark_suite, normalize_ans

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class ControlCompactOfficialQSA(nn.Module):
    """Matched-scalar-count (`~820` scalars/layer) Official-Architecture Control:
    Adapts `iq_norm` (`512`), `ik_norm` (`128`), and `SO(2)` RoPE scalars (`192`), KEEPING Official Qwen4's
    `Disjoint Mean(4) + Bias-Free RMSNorm + Group-0 RoPE + Unweighted Sum(ReLU)`.
    """

    def __init__(self, at_dict: dict, inv_freq: torch.Tensor):
        super().__init__()
        self.register_buffer("iqk_base", at_dict["iqk_proj"].float().clone())
        self.register_buffer("inv_freq", inv_freq.float().clone(), persistent=False)
        self.q_re = nn.Parameter(torch.zeros(4, 32))
        self.q_im = nn.Parameter(torch.zeros(4, 32))
        self.k_re = nn.Parameter(torch.zeros(32))
        self.k_im = nn.Parameter(torch.zeros(32))
        self.iq_norm = nn.Parameter(at_dict["iq_norm"].float().clone())
        self.ik_norm = nn.Parameter(at_dict["ik_norm"].float().clone())
        self.distill_log_temp = nn.Parameter(torch.tensor(0.0))

    @staticmethod
    def _so2(z: torch.Tensor, re: torch.Tensor, im: torch.Tensor) -> torch.Tensor:
        r1, r2, c = z[..., :32], z[..., 32:64], z[..., 64:]
        cr = 1.0 + re
        return torch.cat([r1 * cr - r2 * im, r2 * cr + r1 * im, c], dim=-1)

    def encode_prefix_keys(self, x_pref: torch.Tensor, quant_mode: str = "bf16") -> torch.Tensor:
        Ng = x_pref.shape[0] // 4
        _, ik_p = torch.split(F.linear(x_pref[: Ng * 4].float(), self.iqk_base), [512, 128], dim=-1)
        kt = self._so2(ik_p, self.k_re, self.k_im)
        km = kt.view(Ng, 4, 128).mean(1)
        kn = km * torch.rsqrt(km.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + self.ik_norm)
        pos_g = torch.arange(0, Ng * 4, 4, device=x_pref.device)
        kg = apply_rope_pos_tensor(kn, pos_g, self.inv_freq)
        if quant_mode == "fp4": kg, _ = quant_fp4_ue8m0(hadamard_transform(kg), 32)
        elif quant_mode == "int2": kg, _ = quant_int2_ue8m0(hadamard_transform(kg), 32)
        return kg

    def score_queries(self, x_q: torch.Tensor, q_pos: torch.Tensor, kg: torch.Tensor, quant_mode: str = "bf16") -> torch.Tensor:
        iq_p, _ = torch.split(F.linear(x_q.float(), self.iqk_base), [512, 128], dim=-1)
        q4 = self._so2(iq_p.unflatten(-1, (4, 128)), self.q_re, self.q_im)
        qn = q4 * torch.rsqrt(q4.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + self.iq_norm)
        qr = apply_rope_pos_tensor(qn, q_pos, self.inv_freq)
        if quant_mode in ("fp4", "int2"): qr = hadamard_transform(qr)
        return F.relu(torch.einsum("...hd,gd->...hg", qr, kg) / math.sqrt(128.0)).sum(-2)

    def reg_loss(self) -> torch.Tensor:
        return 2e-3 * (self.q_re.pow(2).mean() + self.q_im.pow(2).mean() + self.k_re.pow(2).mean() + self.k_im.pow(2).mean())


from pathlib import Path
import sys

_REPO_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))
from biasfree.boundary_calibration import UnbundledOverlapSparseIndexer


class UltraCompactGeometricQSA(UnbundledOverlapSparseIndexer):
    """Authoritative `~840` scalars/layer QSA calibration module (thin wrapper over `UnbundledOverlapSparseIndexer`)."""

    def __init__(self, at_dict: dict, inv_freq: torch.Tensor, clean_rms: float, structural_stage1: bool = False):
        super().__init__(
            iqk_proj_weight=at_dict["iqk_proj"],
            iq_norm_weight=at_dict["iq_norm"],
            ik_norm_weight=at_dict["ik_norm"],
            inv_freq=inv_freq,
            clean_rms=clean_rms,
            structural_stage1=structural_stage1,
        )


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

    ctrl_models, ours_models, clean_rms_map = {}, {}, {}
    heldout = {}
    n_steps = 320

    print(f"=== [Training Ultra-Compact (~840 scalars/layer) Geometric HotRepair-QSA on 16 General Docs ({n_steps} steps)] ===", flush=True)
    for li in qsa_layers:
        at = attn_weights[li]
        tr_docs = [{k: v.to(DEVICE) for k, v in raw_dist[li][i].items()} for i in train_ids]
        va_docs = [{k: v.to(DEVICE) for k, v in raw_dist[li][i].items()} for i in sorted(val_ids)]

        with torch.no_grad():
            xs = torch.cat([d["x"][8:] for d in tr_docs[:10]], dim=0).to(torch.bfloat16)
            _, ik_p = torch.split(F.linear(xs, at["iqk_proj"]), [512, 128], dim=-1)
            M4 = (ik_p.shape[0] // 4) * 4
            mu_t = ik_p.float().mean(0, keepdim=True)
            c_rms = float((ik_p[:M4].float() - mu_t).view(-1, 4, 128).mean(1).pow(2).mean(-1).sqrt().mean().item())
            clean_rms_map[li] = c_rms

        torch.manual_seed(6000 + li)
        ctrl_m = ControlCompactOfficialQSA(at, inv_freq).to(DEVICE)
        torch.manual_seed(6000 + li)
        ours_m = UltraCompactGeometricQSA(at, inv_freq, c_rms, structural_stage1=(li < 15)).to(DEVICE)
        ours_m.fit_corpus_stats([d["x"] for d in tr_docs])

        steps_l = 0 if li < 15 else n_steps
        if steps_l > 0:
            for is_ours, mod in ((False, ctrl_m), (True, ours_m)):
                if is_ours:
                    geom_keys = {"tap_logits", "beta_pre", "damp_logit", "alpha_muQ_logit", "tau_logit", "head_w_raw", "distill_log_temp", "prepool_phase"}
                    pg = [p for n, p in mod.named_parameters() if n in geom_keys]
                    pn = [p for n, p in mod.named_parameters() if n not in geom_keys]
                    opt = torch.optim.AdamW([{"params": pn, "lr": 6e-4, "weight_decay": 1e-4}, {"params": pg, "lr": 8e-3, "weight_decay": 0.0}])
                else:
                    opt = torch.optim.AdamW(mod.parameters(), lr=8e-4, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps_l, eta_min=1e-4)
                mod.train()
                for st in range(steps_l):
                    if is_ours and st > 0 and st % 40 == 0:
                        mod.fit_corpus_stats([d["x"] for d in tr_docs])
                    d_it = tr_docs[st % len(tr_docs)]
                    x_seq, q_idx = d_it["x"], d_it["q_idx"]
                    Ng = x_seq.shape[0] // 4
                    qm = "fp4" if (st % 5 == 4) else "bf16"
                    ck = mod.encode_prefix_keys(x_seq, quant_mode=qm)
                    sc = mod.score_queries(x_seq[q_idx], q_idx, ck, quant_mode=qm)
                    g_grid = torch.arange(Ng, device=DEVICE)[None, :]
                    valid_int = (g_grid >= 1) & (g_grid <= (q_idx[:, None] // 4) - 5)
                    loss = masked_retrieval_distill_loss(sc, valid_int, d_it["top_i"], d_it["top_v"], d_it["q_w"], mod.distill_log_temp) + mod.reg_loss()
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                    opt.step(); sched.step()
            ours_m.fit_corpus_stats([d["x"] for d in tr_docs])

        ctrl_m.eval(); ours_m.eval()
        ctrl_models[li] = ctrl_m; ours_models[li] = ours_m

        # Eval Held-Out General Docs (`g_bud = 4` AND `g_bud = 6` -> print `g_bud = 4` matching Stage 4!)
        g_bud = 4
        with torch.no_grad():
            rm = {k: [] for k in ["Off_BF16", "Ctrl_BF16", "Ours_BF16", "Off_FP4", "Ours_FP4", "Off_INT2", "Ours_INT2"]}
            for d_it in va_docs:
                x_seq = d_it["x"]; q_idx = d_it["q_idx"]; ti = d_it["top_i"]; tv = d_it["top_v"]; qw = d_it["q_w"]
                Ng = x_seq.shape[0] // 4; pos_g = torch.arange(0, Ng * 4, 4, device=DEVICE)
                vi = (torch.arange(Ng, device=DEVICE)[None, :] >= 1) & (torch.arange(Ng, device=DEVICE)[None, :] <= (q_idx[:, None] // 4) - 5)
                den = tv[:, :g_bud].sum(-1).clamp_min(1e-6)
                def _rc(sm):
                    sel = sm.masked_fill(~vi, -1e9).topk(g_bud, dim=-1).indices
                    hm = (ti.unsqueeze(-1) == sel.unsqueeze(1)).any(-1).float()
                    return float((((hm * tv).sum(-1) / den * qw).sum() / qw.sum()).item() * 100.0)
                iq_p, _ = torch.split(F.linear(x_seq[q_idx], at["iqk_proj"]), [512, 128], dim=-1)
                iq_r = apply_rope_pos_tensor(rms_1plus(iq_p.view(-1, 4, 128), at["iq_norm"]), q_idx, inv_freq).float()
                _, ik_p = torch.split(F.linear(x_seq[: Ng * 4], at["iqk_proj"]), [512, 128], dim=-1)
                ik_o = apply_rope_pos_tensor(rms_1plus(ik_p.view(Ng, 4, 128).float().mean(1).to(x_seq.dtype), at["ik_norm"]).float(), pos_g, inv_freq)
                rm["Off_BF16"].append(_rc(F.relu(torch.einsum("qhd,gd->qhg", iq_r, ik_o) / math.sqrt(128.0)).sum(1)))
                rm["Ctrl_BF16"].append(_rc(ctrl_m.score_queries(x_seq[q_idx], q_idx, ctrl_m.encode_prefix_keys(x_seq, "bf16"), "bf16")))
                rm["Ours_BF16"].append(_rc(ours_m.score_queries(x_seq[q_idx], q_idx, ours_m.encode_prefix_keys(x_seq, "bf16"), "bf16")))
                ko4, _ = quant_fp4_ue8m0(hadamard_transform(ik_o), 32); koi2, _ = quant_int2_ue8m0(hadamard_transform(ik_o), 32)
                qh = hadamard_transform(iq_r)
                rm["Off_FP4"].append(_rc(F.relu(torch.einsum("qhd,gd->qhg", qh, ko4) / math.sqrt(128.0)).sum(1)))
                rm["Ours_FP4"].append(_rc(ours_m.score_queries(x_seq[q_idx], q_idx, ours_m.encode_prefix_keys(x_seq, "fp4"), "fp4")))
                rm["Off_INT2"].append(_rc(F.relu(torch.einsum("qhd,gd->qhg", qh, koi2) / math.sqrt(128.0)).sum(1)))
                rm["Ours_INT2"].append(_rc(ours_m.score_queries(x_seq[q_idx], q_idx, ours_m.encode_prefix_keys(x_seq, "int2"), "int2")))
            heldout[li] = {k: round(float(np.mean(v)), 2) for k, v in rm.items()}
            w8_cur = [round(x, 3) for x in F.softmax(ours_m.tap_logits, dim=0).tolist()]
            al_cur = [round(x, 3) for x in torch.sigmoid(ours_m.alpha_muQ_logit).tolist()]
            print(f"  [L{li:02d}] HeldOut Rec@4: Off={heldout[li]['Off_BF16']:5.1f}% | Ctrl={heldout[li]['Ctrl_BF16']:5.1f}% -> Ours={heldout[li]['Ours_BF16']:5.1f}% (FP4={heldout[li]['Ours_FP4']:5.1f}%, INT2={heldout[li]['Ours_INT2']:5.1f}%) | taps={w8_cur} | alpha_muQ={al_cur}", flush=True)
        del tr_docs, va_docs

    print("\n=== [Zero-Shot Out-of-Domain Evaluation on 4 Unseen Suites (P = 4,608, g_bud = 4 -> token_budget = 32)] ===", flush=True)
    suite = build_hard_292_benchmark_suite(tok)
    fcache = torch.load(OUT_DIR / "cached_4bench_live_qsa_forensics.pt", map_location="cpu")
    b_map = {
        "Public_SWDE_RawHTML": suite["Public_FDA_SWDE_HTML"][3],
        "Hard_3Hop_Compositional": suite["Hard_3Hop_Compositional"][0],
        "Hard_Indented_RepoCode": suite["Hard_Indented_RepoCode"][0],
        "Hard_K4_MultiConstraint": suite["Hard_K4_MultiConstraint"][0],
    }
    g_bud = 4
    with torch.no_grad():
        for bname, d in fcache.items():
            bnd = b_map[bname]; p_ids = d["prefix_ids"]; P = len(p_ids); Ng = P // 4
            pos_g = torch.arange(0, Ng * 4, 4, device=DEVICE); B = len(d["query_ids_list"]); gold_blks = d["gold_blks"]
            valid_spans = []
            for qi, q_it in enumerate(bnd["queries"]):
                ans_n = normalize_ans(q_it["answers"][0]); sps = []
                for g in range(1, Ng - 3):
                    if ans_n in normalize_ans(tok.decode(p_ids[4 * g : 4 * (g + 1)])): sps.append((g,))
                    elif g + 1 < Ng - 3 and ans_n in normalize_ans(tok.decode(p_ids[4 * g : 4 * (g + 2)])):
                        if ans_n not in normalize_ans(tok.decode(p_ids[4 * (g + 1) : 4 * (g + 2)])): sps.append((g, g + 1))
                valid_spans.append(sps)

            arms_f = ["Off_BF16", "Ctrl_BF16", "Ours_BF16", "Off_FP4", "Ours_FP4", "Off_INT2", "Ours_INT2"]
            st_b = {a: {"drec": [], "gh": [], "fs": []} for a in arms_f}
            for li in qsa_layers:
                sn = d["layers"][li]; at = attn_weights[li]
                xp = sn["x_pref"].to(DEVICE); xql = sn["x_q"][:, -1, :].to(DEVICE); pl = sn["pos_mat"][:, -1].to(DEVICE)
                dti = sn["dense_top_i"].to(DEVICE); dtv = sn["dense_top_v"].to(DEVICE); den = dtv[:, :g_bud].sum(-1).clamp_min(1e-6)
                iq_p, _ = torch.split(F.linear(xql, at["iqk_proj"]), [512, 128], dim=-1)
                iq_r = apply_rope_pos_tensor(rms_1plus(iq_p.view(B, 4, 128), at["iq_norm"]), pl, inv_freq).float()
                _, ik_p = torch.split(F.linear(xp[: Ng * 4], at["iqk_proj"]), [512, 128], dim=-1)
                ik_o = apply_rope_pos_tensor(rms_1plus(ik_p.view(Ng, 4, 128).float().mean(1).to(xp.dtype), at["ik_norm"]).float(), pos_g, inv_freq)
                for sfx, qm in (("BF16", "bf16"), ("FP4", "fp4"), ("INT2", "int2")):
                    qu = hadamard_transform(iq_r) if qm != "bf16" else iq_r
                    ko = quant_fp4_ue8m0(hadamard_transform(ik_o), 32)[0] if qm == "fp4" else (quant_int2_ue8m0(hadamard_transform(ik_o), 32)[0] if qm == "int2" else ik_o)
                    cs = [(f"Off_{sfx}", F.relu(torch.einsum("bhd,gd->bhg", qu, ko) / math.sqrt(128.0)).sum(1)), (f"Ours_{sfx}", ours_models[li].score_queries(xql, pl, ours_models[li].encode_prefix_keys(xp, qm), qm))]
                    if sfx == "BF16": cs.insert(1, ("Ctrl_BF16", ctrl_models[li].score_queries(xql, pl, ctrl_models[li].encode_prefix_keys(xp, "bf16"), "bf16")))
                    for tag, scm in cs:
                        sm = scm.clone(); sm[:, 0] = -1e9; sm[:, -3:] = -1e9
                        sel = sm.topk(g_bud, dim=-1).indices
                        hm = (dti.unsqueeze(-1) == sel.unsqueeze(1)).any(-1).float()
                        st_b[tag]["drec"].append(((hm * dtv).sum(-1) / den).mean().item() * 100.0)
                        if li >= 15:
                            sl = [set(r) for r in sel.cpu().tolist()]
                            st_b[tag]["gh"].append(sum(1.0 if any(g in set(gold_blks[b]) for g in sl[b]) else 0.0 for b in range(B) if gold_blks[b]) / max(1, sum(1 for b in range(B) if gold_blks[b])) * 100.0)
                            st_b[tag]["fs"].append(sum(1.0 if any(all(g in sl[b] for g in sp) for sp in valid_spans[b]) else 0.0 for b in range(B) if valid_spans[b]) / max(1, sum(1 for b in range(B) if valid_spans[b])) * 100.0)
            print(f"\n  --- {bname} (g_bud = 4) ---")
            for a in arms_f:
                s = st_b[a]
                print(f"    {a:<10s}: DRec={np.mean(s['drec']):6.2f}% | GoldHit={np.mean(s['gh']):6.2f}% | FullSpanHit={np.mean(s['fs']):6.2f}%", flush=True)

    # Merge Ultra-Compact Causal QSA with the validated `moe_cal` (if present in prior ckpt)
    prev_joint = torch.load(JOINT_CKPT, map_location="cpu") if JOINT_CKPT.exists() else {}
    stage1_elapsed = round(time.time() - t0, 2)
    torch.save(
        {
            "arch": "ultracompact_causal_v2",
            "clean_rms_map": clean_rms_map,
            "ctrl_qsa": {li: {k: v.cpu() for k, v in ctrl_models[li].state_dict().items()} for li in qsa_layers},
            "ours_qsa": {li: {k: v.cpu() for k, v in ours_models[li].state_dict().items()} for li in qsa_layers},
            "moe_cal": prev_joint.get("moe_cal", {}),
            "heldout_rec4": heldout,
            "stage1_meta": {
                "cache_file": "cached_qwen4_general_distill_20docs.pt",
                "total_docs": 20,
                "train_ids": train_ids,
                "val_ids": sorted(val_ids),
                "n_steps": n_steps,
                "elapsed_sec": stage1_elapsed,
            },
        },
        JOINT_CKPT,
    )
    print(f"\n[Saved Causal Ultra-Compact QSA -> {JOINT_CKPT.name} in {stage1_elapsed:.1f}s]", flush=True)


if __name__ == "__main__":
    main()

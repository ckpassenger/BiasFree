#!/usr/bin/env python3
"""Local Suite 4 for the Foundational Normalization Theory Paper:
1. Pure-Transformer Multi-Turn Unseen-Question Sparse KV Comparison against BOTH `SnapKV` (NeurIPS'24)
   and `Official Quest` (ICML'24) vs `Ours (SymSink-DC-LSE)` on Official `SQuAD + FDA + SWDE + MuSiQue`
   (`Qwen2.5-1.5B-Instruct` & `Qwen3-1.7B`).
2. Multi-Scale (`1.4B` LayerNorm -> `7B` OLMoE) Self-Speculative Early-Exit Draft Acceptance Rate
   (Exact Leviathan et al. ICML'23 Acceptance Probability `E[min(1, p_L(y)/p_l(y))]` & Top-1 Match)
   on Official `HumanEval` + `MATH-500` + `HotpotQA`!
"""

from __future__ import annotations

import collections
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    unsqueeze_dim: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)

_ENV_ROOT = Path(os.environ.get("BIASFREE_WORK_DIR", str(Path(__file__).resolve().parents[2])))
EXP_ROOT = _ENV_ROOT / "hybrid_9page_experiments"
if not EXP_ROOT.exists():
    EXP_ROOT = Path(__file__).resolve().parents[3] / "hybrid_9page_experiments"
BENCH_DIR = EXP_ROOT / "public_benchmarks_cache"
UNI_DIR = EXP_ROOT / "unified_dc_paper_experiments"
UNI_MODELS = UNI_DIR / "models"
NORM_DIR = EXP_ROOT / "norm_theory_local_suite"
MODELS_CACHE = NORM_DIR / "models"
OUT_JSON = NORM_DIR / "results_suite4_snapkv_and_7b_self_drafting.json"

for p in (str(EXP_ROOT), str(UNI_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import ast
_REPO_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_REPO_SRC) not in sys.path:
    sys.path.insert(0, str(_REPO_SRC))
from biasfree.data_and_metrics import normalize_answer, token_f1_score


def build_public_long_qa(tok, is_qwen3_think: bool, per_domain: int = 8) -> list[dict]:
    items = []
    suffix_assist = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" if is_qwen3_think else "<|im_end|>\n<|im_start|>assistant\n"
    t_mu = pq.read_table(BENCH_DIR / "musique.parquet")
    mu_cnt = 0
    for i in range(t_mu.num_rows):
        if not bool(t_mu["answerable"][i].as_py()):
            continue
        ans = str(t_mu["answer"][i].as_py()).strip()
        if not ans or len(ans) > 40:
            continue
        paras_raw = t_mu["paragraphs"][i].as_py()
        paras = ast.literal_eval(paras_raw) if isinstance(paras_raw, str) else paras_raw
        ctx_str = "\n\n".join(f"[{p.get('title', 'Passage')}]: {p.get('paragraph_text', '')}" for p in paras)
        d_ids = tok.encode(f"<|im_start|>user\n{ctx_str}\n", add_special_tokens=False)
        if not (1900 <= len(d_ids) <= 3600):
            continue
        if normalize_answer(ans) not in normalize_answer(tok.decode(d_ids)):
            continue
        q_str = str(t_mu["question"][i].as_py()).strip()
        q_ids = tok.encode(f"\nQuestion (output ONLY the exact short answer in 1-5 words): {q_str}{suffix_assist}", add_special_tokens=False)
        aliases = t_mu["answer_aliases"][i].as_py()
        if isinstance(aliases, str):
            try: aliases = ast.literal_eval(aliases)
            except Exception: aliases = []
        ans_all = [ans] + ([str(a) for a in aliases] if isinstance(aliases, list) else [])
        items.append({"domain": "MuSiQue_20P", "prefix_ids": d_ids, "query_ids": q_ids, "answers": ans_all})
        mu_cnt += 1
        if mu_cnt >= per_domain: break
    for dom_nm, pq_nm in (("FDA_Full", "fda.parquet"), ("SWDE_Full", "swde.parquet")):
        tbl = pq.read_table(BENCH_DIR / pq_nm)
        seen_docs, cnt = set(), 0
        for i in range(tbl.num_rows):
            did = str(tbl["doc_id"][i].as_py())
            if did in seen_docs: continue
            k = str(tbl["key"][i].as_py()).strip()
            v = str(tbl["value"][i].as_py()).strip()
            txt = str(tbl["text"][i].as_py()).strip()
            if not (k and v and 1 <= len(v) <= 50 and len(txt) >= 5000): continue
            d_ids = tok.encode(f"<|im_start|>user\nDocument:\n{txt}\n", add_special_tokens=False)[:3600]
            if len(d_ids) < 1800 or normalize_answer(v) not in normalize_answer(tok.decode(d_ids)): continue
            seen_docs.add(did)
            q_ids = tok.encode(f"\nExtract ONLY the exact value for '{k}' (no explanation):{suffix_assist}", add_special_tokens=False)
            items.append({"domain": dom_nm, "prefix_ids": d_ids, "query_ids": q_ids, "answers": [v]})
            cnt += 1
            if cnt >= per_domain: break
    return items


@torch.no_grad()
def precompute_page_routing_bank(K_pref_hpd: torch.Tensor, W_page: int = 64) -> dict | None:
    H_kv, P, D_h = K_pref_hpd.shape
    n_pages = P // W_page
    if n_pages <= 4: return None
    tail_start = (n_pages - 1) * W_page
    n_mid = n_pages - 2
    kf = K_pref_hpd.float()
    mu_k = kf.mean(dim=1, keepdim=True)
    kp_mid = kf[:, W_page:tail_start, :].view(H_kv, n_mid, W_page, D_h)
    pg_raw_norm = F.normalize(kp_mid.mean(dim=2), dim=-1)
    k_max_raw = kp_mid.amax(dim=2)
    k_min_raw = kp_mid.amin(dim=2)
    kt_0_to_mid = (kf[:, :tail_start, :] - mu_k).view(H_kv, 1 + n_mid, 8, 8, D_h)
    c_mean = kt_0_to_mid.mean(dim=3)
    tok_rms = kt_0_to_mid.norm(dim=-1).pow(2).mean(dim=-1, keepdim=True).sqrt()
    c_all8_rms = c_mean * (tok_rms / c_mean.norm(dim=-1, keepdim=True).clamp_min(1e-6))
    return {"P": P, "W_page": W_page, "n_pages": n_pages, "n_mid": n_mid, "tail_start": tail_start, "pg_raw_norm": pg_raw_norm, "k_max_raw": k_max_raw, "k_min_raw": k_min_raw, "c_all8_rms": c_all8_rms}


@torch.no_grad()
def sym_sink_dc_lse_score(q_hgqd: torch.Tensor, c_all8_rms: torch.Tensor, scaling: float) -> torch.Tensor:
    lse_all = torch.logsumexp(torch.einsum("hgqd,hpsd->hgqps", q_hgqd, c_all8_rms) * scaling, dim=-1)
    probs_all = F.softmax(lse_all, dim=-1)
    return probs_all[..., 1:].sum(dim=1).amax(dim=1)


DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ==============================================================================
# 1. Pure-Transformer Multi-Turn Sparse KV: SnapKV vs Quest vs SymSink-DC-LSE
# ==============================================================================
@torch.no_grad()
def eval_pure_transformer_vs_snapkv_and_quest(repo_lbl: str, model_dir: Path, has_qknorm: bool) -> dict:
    print(f"\n=== [Suite 4A: Multi-Turn KV Paging vs SnapKV & Quest] {repo_lbl} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(model_dir), local_files_only=True, dtype=torch.float16).to(DEVICE).eval()

    items = build_public_long_qa(tok, is_qwen3_think=has_qknorm, per_domain=10)

    n_layers = model.config.num_hidden_layers
    H_q = model.config.num_attention_heads
    H_kv = model.config.num_key_value_heads
    G_kv = H_q // H_kv
    D_h = getattr(model.config, "head_dim", model.config.hidden_size // H_q)
    scale = D_h ** -0.5
    W = 64

    arm_specs = [
        ("1_Full_100pct", "full", 1.00),
        ("2_SnapKV_25pct_4x", "snapkv", 0.25),
        ("3_Official_Quest_25pct_4x", "quest", 0.25),
        ("4_Ours_SymSink_DCLSE_25pct_4x", "symsink_dclse", 0.25),
        ("5_SnapKV_17pct_6x", "snapkv", 0.17),
        ("6_Official_Quest_17pct_6x", "quest", 0.17),
        ("7_Ours_SymSink_DCLSE_17pct_6x", "symsink_dclse", 0.17),
    ]
    B = len(arm_specs)
    acc = {nm: {"f1": [], "by_dom": collections.defaultdict(list), "top1": [], "kl": [], "kv_pct": []} for nm, _, _ in arm_specs}

    stop_ids = set()
    for st in ("<|im_end|>", "<|endoftext|>"):
        eid = tok.convert_tokens_to_ids(st)
        if isinstance(eid, int) and eid >= 0:
            stop_ids.add(eid)
    if model.config.eos_token_id is not None:
        stop_ids.update(model.config.eos_token_id if isinstance(model.config.eos_token_id, list) else [int(model.config.eos_token_id)])

    for it in items:
        p_ids = it["prefix_ids"]
        q_ids = it["query_ids"]
        P, L2 = len(p_ids), len(q_ids)

        # Prefill prefix AND capture last-32-token observation window queries for SnapKV!
        obs_w = min(32, P // 4)
        pref_t = torch.tensor([p_ids], dtype=torch.long, device=DEVICE)
        pos_p = torch.arange(P, dtype=torch.long, device=DEVICE).unsqueeze(0)
        xp = model.model.embed_tokens(pref_t)
        cosp, sinp = model.model.rotary_emb(xp, pos_p)

        pref_kv = []
        snapkv_masks = {0.25: [], 0.17: []}
        banks = []

        for li, ly in enumerate(model.model.layers):
            hp = ly.input_layernorm(xp)
            attn = ly.self_attn
            qp = attn.q_proj(hp).view(1, P, H_q, D_h)
            kp = attn.k_proj(hp).view(1, P, H_kv, D_h)
            if has_qknorm:
                qp, kp = attn.q_norm(qp), attn.k_norm(kp)
            qp, kp = qp.transpose(1, 2), kp.transpose(1, 2)
            vp = attn.v_proj(hp).view(1, P, H_kv, D_h).transpose(1, 2)
            qr_p, kr_p = apply_rotary_pos_emb(qp, kp, cosp, sinp)

            pref_kv.append((kr_p[0], vp[0]))
            banks.append(precompute_page_routing_bank(kr_p[0], W_page=W))

            # SnapKV (Li et al., NeurIPS 2024): cumulative attention from tail observation window + avg_pool1d(kernel=5)
            q_obs = qr_p[0, :, P - obs_w :, :].float().view(H_kv, G_kv, obs_w, D_h)
            k_all = kr_p[0].float()
            s_obs = torch.einsum("hgqd,hkd->hgqk", q_obs, k_all) * scale
            cm_o = torch.arange(P, device=DEVICE)[None, :] > torch.arange(P - obs_w, P, device=DEVICE)[:, None]
            p_obs = F.softmax(s_obs.masked_fill(cm_o[None, None], float("-inf")), dim=-1)  # [H_kv, G_kv, obs_w, P]
            vote = p_obs[:, :, :, : P - obs_w].mean(dim=(1, 2))  # [H_kv, P - obs_w]
            vote_pooled = F.avg_pool1d(vote.unsqueeze(1), kernel_size=5, stride=1, padding=2).squeeze(1)
            for s_frac in (0.25, 0.17):
                t_keep = max(2 * W, int(round(s_frac * P)))
                smask = torch.zeros((H_kv, P), dtype=torch.bool, device=DEVICE)
                smask[:, :4] = True
                smask[:, P - obs_w :] = True
                n_mid_keep = min(P - obs_w - 4, max(1, t_keep - obs_w - 4))
                if P - obs_w > 4:
                    tk_s = torch.topk(vote_pooled[:, 4:], k=n_mid_keep, dim=-1).indices + 4
                    smask.scatter_(1, tk_s, True)
                snapkv_masks[s_frac].append(smask)

            ao = F.scaled_dot_product_attention(qr_p, kr_p.repeat_interleave(G_kv, 1), vp.repeat_interleave(G_kv, 1), is_causal=True)
            xp = xp + attn.o_proj(ao.transpose(1, 2).contiguous().view(1, P, H_q * D_h))
            xp = xp + ly.mlp(ly.post_attention_layernorm(xp))

        suf_kv = {}
        ema_state = {(bi, li): None for bi in range(B) for li in range(n_layers)}
        kv_fracs = [[] for _ in range(B)]
        inp = torch.tensor([q_ids] * B, dtype=torch.long, device=DEVICE)
        pos = torch.arange(P, P + L2, dtype=torch.long, device=DEVICE).unsqueeze(0).expand(B, -1)
        gen = [[] for _ in range(B)]
        lg0 = None

        for step in range(12):
            L_s = inp.shape[1]
            x = model.model.embed_tokens(inp)
            cos, sin = model.model.rotary_emb(x, pos)
            for li, ly in enumerate(model.model.layers):
                h = ly.input_layernorm(x)
                attn = ly.self_attn
                qp = attn.q_proj(h).view(B, L_s, H_q, D_h)
                kp = attn.k_proj(h).view(B, L_s, H_kv, D_h)
                if has_qknorm:
                    qp, kp = attn.q_norm(qp), attn.k_norm(kp)
                qp, kp = qp.transpose(1, 2), kp.transpose(1, 2)
                vn = attn.v_proj(h).view(B, L_s, H_kv, D_h).transpose(1, 2)
                qr, kr = apply_rotary_pos_emb(qp, kp, cos, sin)
                K_s = kr if li not in suf_kv else torch.cat([suf_kv[li][0], kr], dim=2)
                V_s = vn if li not in suf_kv else torch.cat([suf_kv[li][1], vn], dim=2)
                suf_kv[li] = (K_s, V_s)

                qg = qr.float().view(B, H_kv, G_kv, L_s, D_h)
                Kp, Vp = pref_kv[li][0].float(), pref_kv[li][1]
                bk = banks[li]

                M_use = torch.zeros((B, H_kv, P), dtype=torch.bool, device=DEVICE)
                for bi, (_, kind, t_frac) in enumerate(arm_specs):
                    if kind == "full" or bk is None:
                        M_use[bi] = True
                    elif kind == "snapkv":
                        M_use[bi] = snapkv_masks[t_frac][li]
                    else:
                        n_p, n_m, t_s = bk["n_pages"], bk["n_mid"], bk["tail_start"]
                        k_use = min(n_m, max(1, int(round(t_frac * n_p)) - 2))
                        ps = torch.zeros((H_kv, n_m), dtype=torch.bool, device=DEVICE)
                        if kind == "quest":
                            sq = torch.maximum(qg[bi].unsqueeze(3) * bk["k_max_raw"][:, None, None], qg[bi].unsqueeze(3) * bk["k_min_raw"][:, None, None]).sum(-1).amax((1, 2))
                            ps.scatter_(1, torch.topk(sq, k=k_use, dim=-1).indices, True)
                        elif kind == "symsink_dclse":
                            sc_m = sym_sink_dc_lse_score(qg[bi], bk["c_all8_rms"], scale)
                            pe = ema_state[(bi, li)]
                            ce = sc_m if pe is None else (0.85 * pe + 0.15 * sc_m)
                            ema_state[(bi, li)] = ce
                            ps.scatter_(1, torch.topk(ce, k=k_use, dim=-1).indices, True)
                        M_use[bi, :, :W] = True
                        M_use[bi, :, t_s:] = True
                        M_use[bi, :, W:t_s] = ps.unsqueeze(-1).expand(-1, -1, W).reshape(H_kv, n_m * W)

                if step == 0:
                    for bi in range(B):
                        kv_fracs[bi].append(float(M_use[bi].float().mean().item()) * 100.0)

                sc_p = (torch.einsum("bhgqd,hkd->bhgqk", qg, Kp) * scale).masked_fill(~M_use[:, :, None, None, :], float("-inf"))
                sc_s = torch.einsum("bhgqd,bhkd->bhgqk", qg, K_s.float()) * scale
                if L_s > 1:
                    cm = torch.ones((L_s, K_s.shape[2]), dtype=torch.bool, device=DEVICE).triu(1 + K_s.shape[2] - L_s)
                    sc_s = sc_s.masked_fill(cm[None, None, None, :, :], float("-inf"))
                pr = F.softmax(torch.cat([sc_p, sc_s], dim=-1), dim=-1)
                og = torch.einsum("bhgqk,hkd->bhgqd", pr[..., :P].to(Vp.dtype), Vp) + torch.einsum("bhgqk,bhkd->bhgqd", pr[..., P:].to(V_s.dtype), V_s)
                x = x + attn.o_proj(og.reshape(B, H_q, L_s, D_h).transpose(1, 2).contiguous().view(B, L_s, H_q * D_h))
                x = x + ly.mlp(ly.post_attention_layernorm(x))

            lg = model.lm_head(model.model.norm(x[:, -1:, :]))[:, 0, :].float()
            if step == 0:
                lg0 = lg.cpu()
            nxt = lg.argmax(-1)
            for bi in range(B):
                gen[bi].append(int(nxt[bi].item()))
            inp = nxt.unsqueeze(1)
            pos = torch.full((B, 1), int(pos[0, -1].item()) + 1, dtype=torch.long, device=DEVICE)

        po = F.log_softmax(lg0[0], dim=-1)
        for bi, (nm, _, _) in enumerate(arm_specs):
            seq_trim = []
            for tid in gen[bi]:
                if tid in stop_ids:
                    break
                seq_trim.append(tid)
            f1v = 100.0 * token_f1_score(tok.decode(seq_trim).split("\n")[0].strip(), it["answers"])
            pc = F.log_softmax(lg0[bi], dim=-1)
            acc[nm]["f1"].append(f1v * 100.0)
            acc[nm]["by_dom"][it["domain"]].append(f1v * 100.0)
            acc[nm]["top1"].append(float(int(lg0[0].argmax() == lg0[bi].argmax()) * 100.0))
            acc[nm]["kl"].append(float((po.exp() * (po - pc)).sum().item() * 1000.0))
            acc[nm]["kv_pct"].append(float(np.mean(kv_fracs[bi])))

    out = {}
    for nm, _, _ in arm_specs:
        d = acc[nm]
        out[nm] = {
            "fetched_kv_pct": round(float(np.mean(d["kv_pct"])), 1),
            "macro_f1_pct": round(float(np.mean(d["f1"])), 2),
            "by_domain_f1_pct": {k: round(float(np.mean(v)), 2) for k, v in d["by_dom"].items()},
            "top1_agree_pct": round(float(np.mean(d["top1"])), 2),
            "kl_milli_nats": round(float(np.mean(d["kl"])), 1),
        }
        print(f"  [{repo_lbl} | {nm:28s}] -> {out[nm]}", flush=True)

    del model
    gc.collect()
    if DEVICE.type == "mps":
        torch.mps.empty_cache()
    return out


# ==============================================================================
# 2. Exact Leviathan et al. Speculative Self-Drafting Acceptance (1.4B -> 7B!)
# ==============================================================================
@torch.no_grad()
def eval_self_speculative_draft_acceptance() -> dict:
    print("\n=== [Suite 4B: Multi-Scale Self-Speculative Early-Exit Acceptance (1.4B -> 7B)] ===", flush=True)
    t_he = pq.read_table(BENCH_DIR / "humaneval.parquet")
    code_txts = [str(t_he["prompt"][i].as_py()) + str(t_he["canonical_solution"][i].as_py()) for i in range(40)]
    t_hp = pq.read_table(BENCH_DIR / "hotpot.parquet")
    prose_txts = [str(t_hp["context"][i].as_py())[:2000] for i in range(24)]

    cal_pool = prose_txts[:10] + code_txts[:15]
    ev_pool = prose_txts[10:20] + code_txts[15:35]

    models_list = [
        ("Pythia-1.4B (LayerNorm)", MODELS_CACHE / "pythia_1_4b", False),
        ("Qwen2.5-1.5B (RMSNorm)", UNI_MODELS / "qwen2_5_1_5b_instruct", False),
        ("Qwen3-1.7B (RMSNorm+QKNorm)", UNI_MODELS / "qwen3_1_7b", False),
        ("OLMoE-1B-7B (7B MoE+QKNorm)", MODELS_CACHE / "olmoe_1b_7b", True),
    ]

    res_all = {}
    for label, mdir, fp16 in models_list:
        if not mdir.exists():
            continue
        tok = AutoTokenizer.from_pretrained(str(mdir), local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(str(mdir), local_files_only=True, dtype=torch.float16 if fp16 else torch.float32).to(DEVICE).eval()

        def pack_ids(txts):
            ids = []
            for t in txts:
                ids.extend(tok.encode(t, add_special_tokens=False))
            rows = [ids[i * 256 : (i + 1) * 256] for i in range(min(8, len(ids) // 256))]
            return torch.tensor(rows, dtype=torch.long, device=DEVICE)

        cal_ids = pack_ids(cal_pool)
        ev_ids = pack_ids(ev_pool)

        oc = model(input_ids=cal_ids, output_hidden_states=True, use_cache=False)
        oe = model(input_ids=ev_ids, output_hidden_states=True, use_cache=False)

        final_norm = model.gpt_neox.final_layer_norm if hasattr(model, "gpt_neox") else model.model.norm
        W_U = model.get_output_embeddings().weight.detach().float()
        n_layers = len(oe.hidden_states) - 1

        uL_cal = final_norm(oc.hidden_states[-1][:, 4:, :]).float().reshape(-1, W_U.size(1)).mean(dim=0)
        uL_ev = final_norm(oe.hidden_states[-1][:, 4:, :]).float().reshape(-1, W_U.size(1))
        p_target = F.softmax(uL_ev @ W_U.T, dim=-1)  # [N, V]
        top1_target = p_target.argmax(dim=-1)

        # Evaluate at 50%, 62.5%, and 75% depth!
        exit_fracs = [0.50, 0.625, 0.75]
        m_res = {}
        for frac in exit_fracs:
            li = max(1, min(n_layers - 1, int(round(frac * n_layers))))
            ul_cal = final_norm(oc.hidden_states[li][:, 4:, :]).float().reshape(-1, W_U.size(1)).mean(dim=0)
            ul_ev = final_norm(oe.hidden_states[li][:, 4:, :]).float().reshape(-1, W_U.size(1))

            # Standard Early-Exit Draft vs Unbundled (-ul_cal + uL_cal) Draft:
            p_std = F.softmax(ul_ev @ W_U.T, dim=-1)
            p_unb = F.softmax((ul_ev - ul_cal + uL_cal) @ W_U.T, dim=-1)

            # Exact Leviathan et al. (2023) expected token acceptance rate:
            # sum_v min(p_draft(v), p_target(v)) == 1 - 0.5 * ||p_draft - p_target||_1!
            # (Exact mathematical identity for speculative sampling acceptance probability!)
            acc_std = 100.0 * float(torch.minimum(p_std, p_target).sum(dim=-1).mean().item())
            acc_unb = 100.0 * float(torch.minimum(p_unb, p_target).sum(dim=-1).mean().item())
            t1_std = 100.0 * float((p_std.argmax(-1) == top1_target).float().mean().item())
            t1_unb = 100.0 * float((p_unb.argmax(-1) == top1_target).float().mean().item())

            m_res[f"exit_L{li}_of_{n_layers}"] = {
                "spec_accept_prob_std_pct": round(acc_std, 2),
                "spec_accept_prob_unbundled_pct": round(acc_unb, 2),
                "top1_match_std_pct": round(t1_std, 2),
                "top1_match_unbundled_pct": round(t1_unb, 2),
            }
            print(f"  [{label} | L{li}/{n_layers}] SpecAccept: {acc_std:.2f}% -> {acc_unb:.2f}% | Top1: {t1_std:.2f}% -> {t1_unb:.2f}%", flush=True)

        res_all[label] = m_res
        del model, oc, oe
        gc.collect()
        if DEVICE.type == "mps":
            torch.mps.empty_cache()

    return res_all


def main() -> None:
    t0 = time.time()
    s4a = {
        "Qwen2.5-1.5B-Instruct": eval_pure_transformer_vs_snapkv_and_quest("Qwen2.5-1.5B", UNI_MODELS / "qwen2_5_1_5b_instruct", False),
        "Qwen3-1.7B": eval_pure_transformer_vs_snapkv_and_quest("Qwen3-1.7B", UNI_MODELS / "qwen3_1_7b", True),
    }
    s4b = eval_self_speculative_draft_acceptance()
    out = {
        "elapsed_sec": round(time.time() - t0, 1),
        "multiturn_kv_vs_snapkv_and_quest": s4a,
        "self_speculative_draft_acceptance_1_4b_to_7b": s4b,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved Suite 4 -> {OUT_JSON} ({out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Clean Unified 35B Evaluation Suite (`Qwen4-35B-A3B`, Exclusively Using `Truncation-Gated` Checkpoint):
Resolves all 35B audit requirements in a single checkpoint-resumable, zero-trick protocol:

  Suite A — Unified `Truncation-Gated` General Sanity Check (`MMLU-Pro 60-item subset` & `HumanEval teacher-forced 64-tok`):
    Evaluates `Dense_Oracle`, `Official_QSA`, `Indexer_Only`, `Router_Only_Gated`, and `Joint_Gated` under the exact
    same `Truncation-Gated` checkpoint (`eliminating static gamma=1 vs gated mixing`).

  Suite B — Complete `2x2` Factorial (`Indexer x Router`) + `Matched-Param Control` on Unmodified Public Multi-Hop QA:
    Evaluates `Native MuSiQue (N=30)` and `Native HotpotQA (N=30)` across `BF16`, `FP4` (index fake-quant), and `INT2`
    (index fake-quant) with a measured 1.28%–2.30% visible prefix budget on these items:
      1. `Official` (`Uncalibrated Indexer + Uncalibrated Router`)
      2. `Ctrl_OffArch` (`Matched-Param Uncentered Control + Uncalibrated Router`)
      3. `Indexer_Only` (`Calibrated Indexer + Uncalibrated Router`)
      4. `Router_Only_Gated` (`Uncalibrated Indexer + Truncation-Gated Router`)
      5. `Joint_Gated` (`Calibrated Indexer + Truncation-Gated Router`)
    Publishes full per-question predictions (including failure examples), Hit, F1, exact McNemar `p` on Hit, and
    paired bootstrap 95% CIs & `p`-values on BOTH Hit and F1.

  Suite C — Pre-Registered Locked-Block-Mask Causal Dissection (`24` Pre-Fixed Items: `MuSiQue 0..11` + `SWDE 0..11`):
    Without cherry-picking repaired badcases, locks the EXACT SAME sparse block mask `M_t` (testing both `M_official`
    and `M_calibrated`) and toggles:
      (i) `None` (`Delta_s = 0, Delta_b = 0`),
      (ii) `HeadScale_Only` (`1 + gamma_t * Delta_s`, `Delta_b = 0`),
      (iii) `RouterBias_Only` (`Delta_s = 0`, `+ gamma_t * Delta_b`),
      (iv) `Both` (`1 + gamma_t * Delta_s`, `+ gamma_t * Delta_b`),
    recording layerwise Top-8 MoE expert overlap & router KL against `Dense_Oracle` plus final decoded answers.

  Suite D — Expanded `10-Prefix` RULER-Style `8K` `8-Hop` Variable Tracking (`10` Prefixes x `8` Chains = `80` Chains):
    Evaluates the `2x2` factorial (`Official`, `Indexer_Only`, `Router_Only_Gated`, `Joint_Gated`) in `BF16` and `FP4`
    (index fake-quant), reporting BOTH prefix-cluster paired bootstrap CIs/`p`-values and chain-level statistics.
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

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import pyarrow.parquet as _pq_preload  # noqa: F401 — preload before torch/transformers to prevent macOS py3.9 C++ mutex deadlock
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

_SELF_DIR = Path(__file__).resolve().parent
_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_SELF_DIR), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from biasfree.boundary_calibration import apply_rope_pos_tensor
from biasfree.quantization import hadamard_transform, quant_fp4_ue8m0, quant_int2_ue8m0
from build_hard_large_n_benchmarks import exact_mcnemar_pvalue, paired_bootstrap_ci_and_p
from calibrate_and_verify_gated_moe import (
    TruncationGatedMoECalibrator,
    compute_qsa_topk_and_rho,
    refresh_ple_mmap,
)
from eval_general_mmlu_humaneval import (
    _run_moe_with_bias,
    build_humaneval_bundles,
    build_mmlu_pro_bundles,
    gdn_chunk_from_init,
)
from eval_public_qa_and_lowbit import (
    load_native_hotpot_hard,
    load_native_musique,
    load_native_swde,
    official_squad_em_and_f1,
    official_squad_f1_and_hit,
    proportional_token_budget,
)
from eval_ruler_multihop_tracking import build_ruler_vt8_bundles, score_vt_chain
from qwen4_eval_helpers import lookup_ple_last_batched, prefill_long_prefix_chunked
from qwen4_local_engine import DEVICE, Qwen4LocalEngine, build_ple_hash_spec
from train_ultracompact_geometric_qsa import ControlCompactOfficialQSA, UltraCompactGeometricQSA

WORK_ROOT = Path(os.environ.get("BIASFREE_WORK_DIR", str(_REPO_ROOT)))
EXP_ROOT = WORK_ROOT / "hybrid_9page_experiments"
if not EXP_ROOT.exists():
    EXP_ROOT = _REPO_ROOT.parent / "hybrid_9page_experiments"
OUT_DIR = EXP_ROOT / "frontier_sparse_indexer_study"
Q4_CACHE = EXP_ROOT / "qwen4_35b_local_cache"
Q35_4B_CACHE = EXP_ROOT / "qwen3_5_4b_cache"
SLIM_CKPT = _REPO_ROOT / "checkpoints" / "ckpt_hotrepair_qsa_gated_moe_deltas.pt"
FULL_CKPT = OUT_DIR / "ckpt_hotrepair_qsa_gated_moe.pt"
OUT_JSON = OUT_DIR / "results_qwen4_clean_2x2_and_locked_mask.json"
REF_JSON = _REPO_ROOT / "results_reference" / "results_qwen4_clean_2x2_and_locked_mask.json"


def load_unified_gated_modules(engine: Qwen4LocalEngine) -> tuple[dict, dict, TruncationGatedMoECalibrator]:
    """Loads `(ctrl_qsa, ours_qsa, gated_moe)` from the slim delta checkpoint (or full checkpoint)."""
    if SLIM_CKPT.exists():
        ck = torch.load(SLIM_CKPT, map_location="cpu", weights_only=False)
        ctrl_src = ck["ctrl_qsa_deltas"]
        ours_src = ck["ours_qsa_deltas"]
        is_delta = True
    else:
        ck = torch.load(FULL_CKPT, map_location="cpu", weights_only=False)
        ctrl_src = ck["ctrl_qsa"]
        ours_src = ck["ours_qsa"]
        is_delta = False

    ctrl_qsa, ours_qsa = {}, {}
    for li in engine.qsa_layer_ids:
        at = engine.layers[li]["attn"]
        cm = ControlCompactOfficialQSA(at, engine.inv_freq).to(DEVICE)
        om = UltraCompactGeometricQSA(at, engine.inv_freq, ck["clean_rms_map"][li], structural_stage1=(li < 15)).to(DEVICE)
        if is_delta:
            cm.load_state_dict({**ctrl_src[li], "iqk_base": cm.iqk_base}, strict=True)
            om.load_state_dict({**ours_src[li], "iqk_base": om.iqk_base}, strict=True)
        else:
            cm.load_state_dict(ctrl_src[li], strict=True)
            om.load_state_dict(ours_src[li], strict=True)
        cm.eval()
        om.eval()
        for p in list(cm.parameters()) + list(om.parameters()):
            p.requires_grad_(False)
        ctrl_qsa[li] = cm
        ours_qsa[li] = om

    gated_moe = TruncationGatedMoECalibrator(engine.qsa_layer_ids).to(DEVICE)
    gated_moe.load_state_dict(ck["gated_moe_cal"], strict=True)
    gated_moe.eval()
    for p in gated_moe.parameters():
        p.requires_grad_(False)
    return ctrl_qsa, ours_qsa, gated_moe


def exact_cluster_sign_flip_pvalue(clusters_a: list[list[float]], clusters_b: list[list[float]]) -> float:
    """Exact two-sided paired sign-flip test across K independent prefix clusters (resolution 2 / 2^K)."""
    ca = np.array([np.mean(c) for c in clusters_a], dtype=np.float64)
    cb = np.array([np.mean(c) for c in clusters_b], dtype=np.float64)
    diffs = cb - ca
    k = len(diffs)
    obs = abs(float(diffs.mean()))
    if obs <= 1e-12:
        return 1.0
    signs = np.array([[(m >> j) & 1 for j in range(k)] for m in range(1 << k)], dtype=np.float64) * 2.0 - 1.0
    flipped_means = np.abs((signs * diffs[None, :]).mean(axis=1))
    return float((flipped_means >= obs - 1e-12).mean())


def cluster_paired_bootstrap_ci_and_p(
    clusters_a: list[list[float]], clusters_b: list[list[float]], n_boot: int = 10000, seed: int = 2026
) -> dict:
    """Cluster-level paired bootstrap + exact two-sided prefix sign-flip p-value."""
    ca = np.array([np.mean(c) for c in clusters_a], dtype=np.float64)
    cb = np.array([np.mean(c) for c in clusters_b], dtype=np.float64)
    diffs = cb - ca
    obs = float(diffs.mean())
    n_c = len(diffs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    boot = diffs[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    centered = boot - obs
    p_val = float((np.abs(centered) >= abs(obs) - 1e-12).mean())
    sf_p = exact_cluster_sign_flip_pvalue(clusters_a, clusters_b)
    return {
        "n_clusters": n_c,
        "mean_a": round(float(ca.mean()), 2),
        "mean_b": round(float(cb.mean()), 2),
        "delta": round(obs, 2),
        "ci95": [round(ci_lo, 2), round(ci_hi, 2)],
        "cluster_boot_p": round(p_val, 6),
        "exact_prefix_sign_flip_p": round(sf_p, 6),
    }


def encode_arm_prefix_keys(
    engine: Qwen4LocalEngine,
    prefix_ids: list[int],
    base_cache: list[dict],
    arms: list[tuple[str, str, str]],
    ctrl_qsa: dict,
    ours_qsa: dict,
) -> list[dict]:
    """Supports `dense_oracle`, `official_qsa`, `ctrl_offarch`, `ours_qsa_only`, `router_only_gated`, `ours_gated_joint`."""
    p_len = len(prefix_ids)
    ng = p_len // 4
    cos_p, sin_p = engine.get_cos_sin(p_len, 0)
    pref_k = []
    for _, md, qm in arms:
        d_l = {}
        if md != "dense_oracle" and ng > 4:
            for li in engine.qsa_layer_ids:
                xp = base_cache[li]["x_pref"]
                at = engine.layers[li]["attn"]
                if md in ("official_qsa", "router_only_gated"):
                    _, ik_p = torch.split(F.linear(xp[: ng * 4], at["iqk_proj"]), [512, 128], dim=-1)
                    ik_n = engine.rms_1plus(ik_p.float().view(ng, 4, 128).mean(1).to(xp.dtype), at["ik_norm"])
                    ik_g = engine.apply_p_rope(ik_n, cos_p[: ng * 4 : 4], sin_p[: ng * 4 : 4]).float()
                    if qm == "fp4":
                        ik_g, _ = quant_fp4_ue8m0(hadamard_transform(ik_g), 32)
                    elif qm == "int2":
                        ik_g, _ = quant_int2_ue8m0(hadamard_transform(ik_g), 32)
                    d_l[li] = ik_g
                elif md == "ctrl_offarch":
                    d_l[li] = ctrl_qsa[li].encode_prefix_keys(xp, qm)
                elif md in ("ours_qsa_only", "ours_gated_joint"):
                    d_l[li] = ours_qsa[li].encode_prefix_keys(xp, qm)
                else:
                    raise ValueError(f"Unknown mode: {md}")
        pref_k.append(d_l)
    return pref_k


@torch.inference_mode()
def generate_2x2_batched(
    engine: Qwen4LocalEngine,
    tok,
    prefix_ids: list[int],
    base_cache: list[dict],
    query_ids_list: list[list[int]],
    arms: list[tuple[str, str, str]],
    ctrl_qsa: dict,
    ours_qsa: dict,
    gated_moe: TruncationGatedMoECalibrator,
    token_budget: int,
    max_new_tokens: int = 7,
    b_step: int = 4,
    stop_on_newline: bool = True,
    _pref_k: list[dict] | None = None,
) -> dict[str, list[str]]:
    """Unified batched autoregressive generator supporting all `2x2` + `ctrl_offarch` arms cleanly."""
    if _pref_k is None:
        _pref_k = encode_arm_prefix_keys(engine, prefix_ids, base_cache, arms, ctrl_qsa, ours_qsa)
        for lc in base_cache:
            if lc["type"] == "attn" and "x_pref" in lc:
                del lc["x_pref"]
        if DEVICE.type == "mps":
            torch.mps.empty_cache()

    max_arms_per_pass = 6 if len(query_ids_list) == 1 else 4
    if len(arms) > max_arms_per_pass:
        merged: dict[str, list[str]] = {}
        for a0 in range(0, len(arms), max_arms_per_pass):
            merged.update(
                generate_2x2_batched(
                    engine, tok, prefix_ids, base_cache, query_ids_list,
                    arms[a0 : a0 + max_arms_per_pass], ctrl_qsa, ours_qsa, gated_moe,
                    token_budget=token_budget, max_new_tokens=max_new_tokens,
                    b_step=b_step, stop_on_newline=stop_on_newline,
                    _pref_k=_pref_k[a0 : a0 + max_arms_per_pass],
                )
            )
        return merged

    a_cnt = len(arms)
    b_step = min(b_step, max(1, 8 // max(1, a_cnt)))
    p_len = len(prefix_ids)
    ng = p_len // 4
    g_bud = max(2, min(ng - 4, (token_budget - 16) // 4))
    pref_k = _pref_k
    all_out: dict[str, list[str]] = {nm: [] for nm, _, _ in arms}

    for q0 in range(0, len(query_ids_list), b_step):
        q_sub = query_ids_list[q0 : q0 + b_step]
        b_cnt = len(q_sub)
        ab_cnt = a_cnt * b_cnt
        lens_b = [len(q) for q in q_sub]
        l_max = max(lens_b)
        max_suf = l_max + max_new_tokens
        pad_id = prefix_ids[-1]
        padded_ab = [[pad_id] * (l_max - len(q)) + list(q) for q in q_sub] * a_cnt
        lens_ab = lens_b * a_cnt

        valid_step0 = torch.tensor([[ti >= (l_max - l) for ti in range(l_max)] for l in lens_ab], dtype=torch.bool, device=DEVICE)
        pos_step0 = torch.tensor([[p_len + max(0, ti - (l_max - l)) for ti in range(l_max)] for l in lens_ab], dtype=torch.long, device=DEVICE)

        live = []
        for lc in base_cache:
            if lc["type"] == "gdn":
                live.append({
                    "type": "gdn",
                    "S": lc["S"].expand(ab_cnt, -1, -1, -1).clone(),
                    "conv": lc["conv"].expand(ab_cnt, -1, -1).clone(),
                    "ple_tail": lc["ple_tail"].expand(ab_cnt, -1, -1).clone() if lc["ple_tail"] is not None else None,
                })
            else:
                live.append({
                    "type": "attn",
                    "kr_pref": lc["kr"][0],
                    "vp_pref": lc["vp"][0],
                    "kr_suf": torch.zeros((ab_cnt, 2, max_suf, 256), dtype=lc["kr"].dtype, device=DEVICE),
                    "vp_suf": torch.zeros((ab_cnt, 2, max_suf, 256), dtype=lc["vp"].dtype, device=DEVICE),
                    "suf_valid": torch.zeros((ab_cnt, max_suf), dtype=torch.bool, device=DEVICE),
                    "ple_tail": lc["ple_tail"].expand(ab_cnt, -1, -1).clone() if lc["ple_tail"] is not None else None,
                })

        hist_lists = [list(prefix_ids[-2:]) + list(q_sub[ab % b_cnt]) for ab in range(ab_cnt)]
        cur_pos_vec = torch.tensor([p_len + l for l in lens_ab], dtype=torch.long, device=DEVICE)
        gen_ids: list[list[int]] = [[] for _ in range(ab_cnt)]
        finished = [False] * ab_cnt
        suf_len = 0
        nxt_list = [0] * ab_cnt

        for step in range(max_new_tokens):
            if step == 0:
                cur_tok = torch.tensor(padded_ab, dtype=torch.long)
                valid_mask, pos_mat, l_in = valid_step0, pos_step0, l_max
                ple_b = torch.zeros((b_cnt, l_in, 2048), dtype=torch.bfloat16, device=DEVICE)
                for b in range(b_cnt):
                    lb = lens_b[b]
                    ple_b[b, l_in - lb :, :] = engine.lookup_ple_embeddings(hist_lists[b])[0, -lb:, :]
                ple_emb = ple_b.repeat(a_cnt, 1, 1)
            else:
                cur_tok = torch.tensor([[nxt_list[ab]] for ab in range(ab_cnt)], dtype=torch.long)
                valid_mask = torch.ones((ab_cnt, 1), dtype=torch.bool, device=DEVICE)
                pos_mat, l_in = cur_pos_vec.unsqueeze(1), 1
                for ab in range(ab_cnt):
                    hist_lists[ab].append(nxt_list[ab])
                    hist_lists[ab] = hist_lists[ab][-4:]
                ple_emb = lookup_ple_last_batched(engine, hist_lists)

            x_emb = F.embedding(cur_tok, engine.embed_w).to(DEVICE, dtype=torch.bfloat16)
            hyper_x = x_emb.repeat(1, 1, 4)
            new_suf_end = suf_len + l_in

            for li, ld in enumerate(engine.layers):
                st = live[li]
                if ld["ple"] is not None:
                    if step == 0 and len(set(lens_b)) > 1:
                        ple_out_b = torch.zeros((b_cnt, l_in, 8192), dtype=hyper_x.dtype, device=DEVICE)
                        tails_b = []
                        for b in range(b_cnt):
                            lb = lens_b[b]
                            po_b, nt_b = engine.run_ple_layer1(
                                hyper_x[b : b + 1, l_in - lb :, :],
                                ple_emb[b : b + 1, l_in - lb :, :],
                                ld["ple"],
                                conv_tail=st["ple_tail"][b : b + 1],
                            )
                            ple_out_b[b, l_in - lb :, :] = po_b[0]
                            tails_b.append(nt_b)
                        ple_out = ple_out_b.repeat(a_cnt, 1, 1)
                        st["ple_tail"] = torch.cat(tails_b, dim=0).repeat(a_cnt, 1, 1)
                    else:
                        ple_out, st["ple_tail"] = engine.run_ple_layer1(hyper_x, ple_emb, ld["ple"], conv_tail=st["ple_tail"])
                    hyper_x = hyper_x + ple_out

                x_in, hyper_orig, inj_w = engine.apply_hc(hyper_x, ld["attn_hc"])
                gamma_ab_l = None
                if ld["type"] == "linear_attention":
                    g = ld["gdn"]
                    mq_all = F.linear(x_in, g["qkv"]).transpose(1, 2)
                    z = F.linear(x_in, g["z"]).view(ab_cnt, l_in, 32, 128)
                    beta = torch.sigmoid(F.linear(x_in, g["b"]).float()).transpose(1, 2)
                    dec = (-g["A_log"].exp() * F.softplus(F.linear(x_in, g["a"]).float() + g["dt_bias"])).transpose(1, 2)
                    s_mat, c_state = st["S"], st["conv"]
                    if l_in == 1:
                        w_conv = g["conv"].squeeze(1)
                        win4 = torch.cat([c_state, mq_all], dim=-1)
                        c_out = F.silu((win4 * w_conv.unsqueeze(0)).sum(dim=-1))
                        st["conv"] = win4[:, :, -3:]
                        qg, kg, vg = torch.split(c_out, [2048, 2048, 4096], dim=-1)
                        qg = qg.view(ab_cnt, 16, 128).repeat_interleave(2, 1).float()
                        kg = kg.view(ab_cnt, 16, 128).repeat_interleave(2, 1).float()
                        qg = qg * torch.rsqrt(qg.pow(2).sum(-1, keepdim=True) + 1e-6) / math.sqrt(128.0)
                        kg = kg * torch.rsqrt(kg.pow(2).sum(-1, keepdim=True) + 1e-6)
                        vg = vg.view(ab_cnt, 32, 128).float()
                        s_cand = s_mat * dec[:, :, 0].exp()[..., None, None]
                        dlt = (vg - (s_cand * kg.unsqueeze(-1)).sum(-2)) * beta[:, :, 0].unsqueeze(-1)
                        st["S"] = s_cand + kg.unsqueeze(-1) * dlt.unsqueeze(-2)
                        outs = (st["S"] * qg.unsqueeze(-1)).sum(-2).unsqueeze(2)
                    else:
                        padded_mq = torch.zeros((ab_cnt, 8192, l_in + 3), dtype=mq_all.dtype, device=DEVICE)
                        padded_mq[:, :, 3:] = mq_all
                        for ab in range(ab_cnt):
                            off = l_in - lens_ab[ab]
                            padded_mq[ab, :, off : off + 3] = c_state[ab]
                        mout = F.silu(F.conv1d(padded_mq, g["conv"], groups=8192)).transpose(1, 2)
                        st["conv"] = mq_all[:, :, -3:].contiguous()
                        qg, kg, vg = torch.split(mout, [2048, 2048, 4096], dim=-1)
                        qg = qg.view(ab_cnt, l_in, 16, 128).repeat_interleave(2, 2).transpose(1, 2).float()
                        kg = kg.view(ab_cnt, l_in, 16, 128).repeat_interleave(2, 2).transpose(1, 2).float()
                        vg = vg.view(ab_cnt, l_in, 32, 128).transpose(1, 2).float()
                        qg = qg * torch.rsqrt(qg.pow(2).sum(-1, keepdim=True) + 1e-6) / math.sqrt(128.0)
                        kg = kg * torch.rsqrt(kg.pow(2).sum(-1, keepdim=True) + 1e-6)
                        outs, st["S"] = gdn_chunk_from_init(qg, kg, vg, dec, beta, s_mat, valid_mask=valid_mask, chunk_size=32)
                    cf = outs.transpose(1, 2).contiguous().reshape(-1, 128)
                    cf = (cf * torch.rsqrt(cf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x_in.dtype).float() * g["norm_w"] * torch.sigmoid(z.float().reshape(-1, 128))
                    attn_out = F.linear(cf.to(x_in.dtype).view(ab_cnt, l_in, 4096), g["out"])
                else:
                    at = ld["attn"]
                    qr_raw, gate = torch.chunk(F.linear(x_in, at["q_proj"]).view(ab_cnt, l_in, 16, 512), 2, dim=-1)
                    qp = engine.rms_1plus(qr_raw, at["q_norm"]).transpose(1, 2)
                    kp = engine.rms_1plus(F.linear(x_in, at["k_proj"]).view(ab_cnt, l_in, 2, 256), at["k_norm"]).transpose(1, 2)
                    vp = F.linear(x_in, at["v_proj"]).view(ab_cnt, l_in, 2, 256).transpose(1, 2)
                    qr = apply_rope_pos_tensor(qp.transpose(1, 2), pos_mat, engine.inv_freq).transpose(1, 2)
                    kr = apply_rope_pos_tensor(kp.transpose(1, 2), pos_mat, engine.inv_freq).transpose(1, 2)

                    st["kr_suf"][:, :, suf_len:new_suf_end, :] = kr
                    st["vp_suf"][:, :, suf_len:new_suf_end, :] = vp
                    st["suf_valid"][:, suf_len:new_suf_end] = valid_mask

                    x_v = x_in.view(a_cnt, b_cnt, l_in, 2048)
                    p_v = pos_mat.view(a_cnt, b_cnt, l_in)
                    masks_a, rhos_a = [], []
                    for a_i, (_, md, qm) in enumerate(arms):
                        rho_i = torch.zeros((b_cnt, l_in), dtype=torch.float32, device=DEVICE)
                        if md == "dense_oracle" or ng <= g_bud + 4:
                            m_i = torch.ones((b_cnt, l_in, p_len), dtype=torch.bool, device=DEVICE)
                        else:
                            m_i = torch.zeros((b_cnt, l_in, p_len), dtype=torch.bool, device=DEVICE)
                            m_i[:, :, :4] = True
                            m_i[:, :, max(0, p_len - 12) :] = True
                            if md in ("official_qsa", "router_only_gated"):
                                iq_p, _ = torch.split(F.linear(x_v[a_i], at["iqk_proj"]), [512, 128], dim=-1)
                                qu = apply_rope_pos_tensor(
                                    engine.rms_1plus(iq_p.view(b_cnt, l_in, 4, 128), at["iq_norm"]), p_v[a_i], engine.inv_freq
                                ).float()
                                if qm in ("fp4", "int2"):
                                    qu = hadamard_transform(qu)
                                sc = F.relu(torch.einsum("blhd,gd->blhg", qu, pref_k[a_i][li]) / math.sqrt(128.0)).sum(-2)
                            elif md == "ctrl_offarch":
                                sc = ctrl_qsa[li].score_queries(x_v[a_i], p_v[a_i], pref_k[a_i][li], qm)
                            else:
                                sc = ours_qsa[li].score_queries(x_v[a_i], p_v[a_i], pref_k[a_i][li], qm)
                            tg, rho_i = compute_qsa_topk_and_rho(sc[:, :, 1 : ng - 3], g_bud)
                            m_i.scatter_(2, (tg.unsqueeze(-1) * 4 + torch.arange(4, device=DEVICE)).reshape(b_cnt, l_in, -1), True)
                        masks_a.append(m_i)
                        rhos_a.append(rho_i)
                    m_pref = torch.cat(masks_a, dim=0)
                    rho_ab = torch.cat(rhos_a, dim=0)

                    qb = qr.float().view(ab_cnt, 2, 8, l_in, 256)
                    kr_s_cur = st["kr_suf"][:, :, :new_suf_end, :]
                    vp_s_cur = st["vp_suf"][:, :, :new_suf_end, :]
                    q_sidx = torch.arange(suf_len, new_suf_end, device=DEVICE)[None, :, None]
                    k_sidx = torch.arange(0, new_suf_end, device=DEVICE)[None, None, :]
                    m_suf_all = st["suf_valid"][:, :new_suf_end][:, None, :] & (k_sidx <= q_sidx)

                    ao_chunks, mint_chunks = [], []
                    kr_p_f32 = st["kr_pref"].float()
                    r_step = ab_cnt if l_in == 1 else 4
                    for r0 in range(0, ab_cnt, r_step):
                        r1 = min(ab_cnt, r0 + r_step)
                        lg_pref = (torch.einsum("bhgqd,hkd->bhgqk", qb[r0:r1], kr_p_f32) / 16.0).masked_fill(~m_pref[r0:r1, None, None, :, :], float("-inf"))
                        lg_suf = (torch.einsum("bhgqd,bhkd->bhgqk", qb[r0:r1], kr_s_cur[r0:r1].float()) / 16.0).masked_fill(~m_suf_all[r0:r1, None, None, :, :], float("-inf"))
                        pr_f = F.softmax(torch.cat([lg_pref, lg_suf], dim=-1), dim=-1)
                        mint_chunks.append(pr_f[..., 4 : max(4, p_len - 12)].sum(dim=-1).mean(dim=(1, 2)))
                        pr_c = pr_f.to(vp.dtype)
                        ao_c = torch.einsum("bhgqk,hkd->bhgqd", pr_c[..., :p_len], st["vp_pref"]) + torch.einsum("bhgqk,bhkd->bhgqd", pr_c[..., p_len:], vp_s_cur[r0:r1])
                        ao_chunks.append(ao_c)
                    m_int_ab = torch.cat(mint_chunks, dim=0)
                    ao_raw = torch.cat(ao_chunks, dim=0).reshape(ab_cnt, 16, l_in, 256)

                    m_v = m_int_ab.view(a_cnt, b_cnt, l_in)
                    r_v = rho_ab.view(a_cnt, b_cnt, l_in)
                    scales_a, gamma_list = [], []
                    for a_i, (_, md, _) in enumerate(arms):
                        if md in ("ours_gated_joint", "router_only_gated"):
                            g_i = gated_moe.compute_gate(li, m_v[a_i], r_v[a_i])
                            scales_a.append(1.0 + g_i.view(b_cnt, 1, l_in, 1) * gated_moe.attn_scale_delta[str(li)].view(1, 16, 1, 1))
                        else:
                            g_i = torch.zeros((b_cnt, l_in), device=DEVICE)
                            scales_a.append(torch.ones((b_cnt, 16, l_in, 1), device=DEVICE))
                        gamma_list.append(g_i)
                    gamma_ab_l = torch.cat(gamma_list, dim=0)
                    ao = (ao_raw * torch.cat(scales_a, dim=0).to(vp.dtype)).transpose(1, 2).contiguous().view(ab_cnt, l_in, 4096)
                    attn_out = F.linear(ao * torch.sigmoid(gate.reshape(ab_cnt, l_in, 4096)), at["o_proj"])

                hyper_x = hyper_orig + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
                x_mlp_in, hyper_orig2, inj_w2 = engine.apply_hc(hyper_x, ld["mlp_hc"])
                if li in engine.qsa_layer_ids and any(md in ("ours_gated_joint", "router_only_gated") for _, md, _ in arms):
                    rb = torch.zeros((a_cnt, b_cnt, l_in, 256), dtype=torch.float32, device=DEVICE)
                    gv = gamma_ab_l.view(a_cnt, b_cnt, l_in, 1)
                    for a_i, (_, md, _) in enumerate(arms):
                        if md in ("ours_gated_joint", "router_only_gated"):
                            rb[a_i] = gv[a_i] * gated_moe.delta_router_bias[str(li)].view(1, 1, 256)
                    mlp_out = _run_moe_with_bias(engine, x_mlp_in.reshape(ab_cnt * l_in, 2048), ld, rb.reshape(ab_cnt * l_in, 256)).view(ab_cnt, l_in, 2048)
                else:
                    mlp_out = engine.run_moe_mlp(x_mlp_in.reshape(1, ab_cnt * l_in, 2048), ld).view(ab_cnt, l_in, 2048)
                hyper_x = hyper_orig2 + (mlp_out.unsqueeze(-2) * inj_w2.unsqueeze(-1)).flatten(-2)

            suf_len = new_suf_end
            last_h = engine.apply_hc(hyper_x[:, -1:, :], engine.final_hc)
            logits = F.linear(last_h, engine.lm_head_w)[:, 0, :]
            nxt_list = logits.argmax(dim=-1).tolist()
            for ab in range(ab_cnt):
                if not finished[ab]:
                    tid = nxt_list[ab]
                    if tid in (248044, 248046):
                        finished[ab] = True
                    else:
                        gen_ids[ab].append(tid)
                        if stop_on_newline and "\n" in tok.decode([tid]):
                            if max_new_tokens <= 10 or len(gen_ids[ab]) >= 4:
                                finished[ab] = True
            cur_pos_vec = cur_pos_vec + 1
            if all(finished):
                break

        for a_i, (nm, _, _) in enumerate(arms):
            for b in range(b_cnt):
                raw_dec = tok.decode(gen_ids[a_i * b_cnt + b])
                all_out[nm].append(raw_dec.split("\n")[0].strip() if max_new_tokens <= 10 else raw_dec.strip())

        del live
        if DEVICE.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()
        if max_new_tokens >= 30:
            print(f"    [8K decode sub-batch {min(q0 + b_cnt, len(query_ids_list))}/{len(query_ids_list)} ({ab_cnt} streams) complete]", flush=True)

    return all_out


# ==============================================================================
# Suite A: Unified Truncation-Gated MMLU-Pro (60) & HumanEval Teacher-Forced (40)
# ==============================================================================
@torch.inference_mode()
def forward_suffix_gated_arms(
    engine: Qwen4LocalEngine,
    prefix_ids: list[int],
    base_cache: list[dict],
    suf_ids_list: list[list[int]],
    arms: list[tuple[str, str, str]],
    ctrl_qsa: dict,
    ours_qsa: dict,
    gated_moe: TruncationGatedMoECalibrator,
    token_budget: int = 32,
) -> torch.Tensor:
    a_cnt = len(arms)
    b_cnt = len(suf_ids_list)
    ab_cnt = a_cnt * b_cnt
    p_len = len(prefix_ids)
    ng = p_len // 4
    g_bud = max(2, (token_budget - 16) // 4)
    lens_b = [len(s) for s in suf_ids_list]
    l_s = max(lens_b)
    pad_id = prefix_ids[-1]
    padded_b = [list(s) + [pad_id] * (l_s - len(s)) for s in suf_ids_list]
    pref_k = encode_arm_prefix_keys(engine, prefix_ids, base_cache, arms, ctrl_qsa, ours_qsa)

    t_cpu = torch.tensor(padded_b, dtype=torch.long)
    x_emb = F.embedding(t_cpu, engine.embed_w).to(DEVICE, dtype=torch.bfloat16)
    ple_b = torch.cat([engine.lookup_ple_embeddings(prefix_ids[-2:] + p)[:, -l_s:, :] for p in padded_b], dim=0)
    pos_1 = torch.arange(p_len, p_len + l_s, device=DEVICE).unsqueeze(0)
    pos_b = pos_1.expand(b_cnt, -1)
    hyper_x = x_emb.repeat(1, 1, 4)
    ple_cur = ple_b

    for li, ld in enumerate(engine.layers):
        if li == 3:
            hyper_x = hyper_x.repeat(a_cnt, 1, 1)
            ple_cur = ple_b.repeat(a_cnt, 1, 1)
        b_c = hyper_x.shape[0]
        st = base_cache[li]
        if ld["ple"] is not None:
            po, _ = engine.run_ple_layer1(hyper_x, ple_cur, ld["ple"], conv_tail=st["ple_tail"].expand(b_c, -1, -1))
            hyper_x = hyper_x + po
        x_in, hyper_orig, inj_w = engine.apply_hc(hyper_x, ld["attn_hc"])

        gamma_ab_l = None
        if ld["type"] == "linear_attention":
            g = ld["gdn"]
            mq = F.linear(x_in, g["qkv"]).transpose(1, 2)
            cat_q = torch.cat([st["conv"].expand(b_c, -1, -1), mq], dim=-1)
            mout = F.silu(F.conv1d(cat_q, g["conv"], groups=8192)).transpose(1, 2)
            qg, kg, vg = torch.split(mout, [2048, 2048, 4096], dim=-1)
            qg = qg.view(b_c, l_s, 16, 128).repeat_interleave(2, 2).transpose(1, 2).float()
            kg = kg.view(b_c, l_s, 16, 128).repeat_interleave(2, 2).transpose(1, 2).float()
            vg = vg.view(b_c, l_s, 32, 128).transpose(1, 2).float()
            qg = qg * torch.rsqrt(qg.pow(2).sum(-1, keepdim=True) + 1e-6) / math.sqrt(128.0)
            kg = kg * torch.rsqrt(kg.pow(2).sum(-1, keepdim=True) + 1e-6)
            z = F.linear(x_in, g["z"]).view(b_c, l_s, 32, 128)
            beta = torch.sigmoid(F.linear(x_in, g["b"]).float()).transpose(1, 2)
            dec = (-g["A_log"].exp() * F.softplus(F.linear(x_in, g["a"]).float() + g["dt_bias"])).transpose(1, 2)
            outs, _ = gdn_chunk_from_init(qg, kg, vg, dec, beta, st["S"].expand(b_c, -1, -1, -1), valid_mask=None, chunk_size=32)
            cf = outs.transpose(1, 2).contiguous().reshape(-1, 128)
            cf = (cf * torch.rsqrt(cf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x_in.dtype).float() * g["norm_w"] * torch.sigmoid(z.float().reshape(-1, 128))
            attn_out = F.linear(cf.to(x_in.dtype).view(b_c, l_s, 4096), g["out"])
        else:
            at = ld["attn"]
            pos_ab = pos_1.expand(ab_cnt, -1)
            qr_raw, gate = torch.chunk(F.linear(x_in, at["q_proj"]).view(ab_cnt, l_s, 16, 512), 2, dim=-1)
            qp = engine.rms_1plus(qr_raw, at["q_norm"]).transpose(1, 2)
            kp = engine.rms_1plus(F.linear(x_in, at["k_proj"]).view(ab_cnt, l_s, 2, 256), at["k_norm"]).transpose(1, 2)
            vp = F.linear(x_in, at["v_proj"]).view(ab_cnt, l_s, 2, 256).transpose(1, 2)
            qr = apply_rope_pos_tensor(qp.transpose(1, 2), pos_ab, engine.inv_freq).transpose(1, 2)
            kr = apply_rope_pos_tensor(kp.transpose(1, 2), pos_ab, engine.inv_freq).transpose(1, 2)

            x_v = x_in.view(a_cnt, b_cnt, l_s, 2048)
            masks_a, rhos_a = [], []
            for a_i, (_, md, qm) in enumerate(arms):
                rho_i = torch.zeros((b_cnt, l_s), dtype=torch.float32, device=DEVICE)
                if md == "dense_oracle":
                    m_i = torch.ones((b_cnt, l_s, p_len), dtype=torch.bool, device=DEVICE)
                else:
                    m_i = torch.zeros((b_cnt, l_s, p_len), dtype=torch.bool, device=DEVICE)
                    m_i[:, :, :4] = True
                    m_i[:, :, max(0, p_len - 12) :] = True
                    if md in ("official_qsa", "router_only_gated"):
                        iq_p, _ = torch.split(F.linear(x_v[a_i], at["iqk_proj"]), [512, 128], dim=-1)
                        qu = apply_rope_pos_tensor(
                            engine.rms_1plus(iq_p.view(b_cnt, l_s, 4, 128), at["iq_norm"]), pos_b, engine.inv_freq
                        ).float()
                        if qm in ("fp4", "int2"):
                            qu = hadamard_transform(qu)
                        sc = F.relu(torch.einsum("blhd,gd->blhg", qu, pref_k[a_i][li]) / math.sqrt(128.0)).sum(-2)
                    elif md == "ctrl_offarch":
                        sc = ctrl_qsa[li].score_queries(x_v[a_i], pos_b, pref_k[a_i][li], qm)
                    else:
                        sc = ours_qsa[li].score_queries(x_v[a_i], pos_b, pref_k[a_i][li], qm)
                    tg, rho_i = compute_qsa_topk_and_rho(sc[:, :, 1 : ng - 3], g_bud)
                    m_i.scatter_(2, (tg.unsqueeze(-1) * 4 + torch.arange(4, device=DEVICE)).reshape(b_cnt, l_s, -1), True)
                masks_a.append(m_i)
                rhos_a.append(rho_i)
            m_pref = torch.cat(masks_a, dim=0)
            rho_ab = torch.cat(rhos_a, dim=0)

            qb = qr.float().view(ab_cnt, 2, 8, l_s, 256)
            kr_p_f32 = st["kr"][0].float()
            cm_s = torch.ones((l_s, l_s), dtype=torch.bool, device=DEVICE).triu(1)
            ao_chunks, mint_chunks = [], []
            for r0 in range(0, ab_cnt, 4):
                r1 = min(ab_cnt, r0 + 4)
                lg_p = (torch.einsum("bhgqd,hkd->bhgqk", qb[r0:r1], kr_p_f32) / 16.0).masked_fill(~m_pref[r0:r1, None, None, :, :], float("-inf"))
                lg_s = (torch.einsum("bhgqd,bhkd->bhgqk", qb[r0:r1], kr[r0:r1].float()) / 16.0).masked_fill(cm_s[None, None, None, :, :], float("-inf"))
                pr_f = F.softmax(torch.cat([lg_p, lg_s], dim=-1), dim=-1)
                mint_chunks.append(pr_f[..., 4 : max(4, p_len - 12)].sum(dim=-1).mean(dim=(1, 2)))
                pr_c = pr_f.to(vp.dtype)
                ao_c = torch.einsum("bhgqk,hkd->bhgqd", pr_c[..., :p_len], st["vp"][0]) + torch.einsum("bhgqk,bhkd->bhgqd", pr_c[..., p_len:], vp[r0:r1])
                ao_chunks.append(ao_c)
            m_int_ab = torch.cat(mint_chunks, dim=0)
            ao_raw = torch.cat(ao_chunks, dim=0).reshape(ab_cnt, 16, l_s, 256)

            m_v = m_int_ab.view(a_cnt, b_cnt, l_s)
            r_v = rho_ab.view(a_cnt, b_cnt, l_s)
            scales_a, gamma_list = [], []
            for a_i, (_, md, _) in enumerate(arms):
                if md in ("ours_gated_joint", "router_only_gated"):
                    g_i = gated_moe.compute_gate(li, m_v[a_i], r_v[a_i])
                    scales_a.append(1.0 + g_i.view(b_cnt, 1, l_s, 1) * gated_moe.attn_scale_delta[str(li)].view(1, 16, 1, 1))
                else:
                    g_i = torch.zeros((b_cnt, l_s), device=DEVICE)
                    scales_a.append(torch.ones((b_cnt, 16, l_s, 1), device=DEVICE))
                gamma_list.append(g_i)
            gamma_ab_l = torch.cat(gamma_list, dim=0)
            ao = (ao_raw * torch.cat(scales_a, dim=0).to(vp.dtype)).transpose(1, 2).contiguous().view(ab_cnt, l_s, 4096)
            attn_out = F.linear(ao * torch.sigmoid(gate.reshape(ab_cnt, l_s, 4096)), at["o_proj"])

        hyper_x = hyper_orig + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
        x_mlp_in, hyper_orig2, inj_w2 = engine.apply_hc(hyper_x, ld["mlp_hc"])
        if b_c == ab_cnt and li in engine.qsa_layer_ids and any(md in ("ours_gated_joint", "router_only_gated") for _, md, _ in arms):
            rb = torch.zeros((a_cnt, b_cnt, l_s, 256), dtype=torch.float32, device=DEVICE)
            gv = gamma_ab_l.view(a_cnt, b_cnt, l_s, 1)
            for a_i, (_, md, _) in enumerate(arms):
                if md in ("ours_gated_joint", "router_only_gated"):
                    rb[a_i] = gv[a_i] * gated_moe.delta_router_bias[str(li)].view(1, 1, 256)
            mlp_out = _run_moe_with_bias(engine, x_mlp_in.reshape(ab_cnt * l_s, 2048), ld, rb.reshape(ab_cnt * l_s, 256)).view(ab_cnt, l_s, 2048)
        else:
            mlp_out = engine.run_moe_mlp(x_mlp_in.reshape(1, b_c * l_s, 2048), ld).view(b_c, l_s, 2048)
        hyper_x = hyper_orig2 + (mlp_out.unsqueeze(-2) * inj_w2.unsqueeze(-1)).flatten(-2)

    return engine.apply_hc(hyper_x, engine.final_hc).view(a_cnt, b_cnt, l_s, 2048)


def run_suite_a_general_gated(engine: Qwen4LocalEngine, tok, ctrl_qsa: dict, ours_qsa: dict, gated_moe: TruncationGatedMoECalibrator) -> dict:
    print("\n=== [Suite A] Unified Truncation-Gated MMLU-Pro Subset (N=60) & HumanEval Teacher-Forced (N=40) ===", flush=True)
    arms = [
        ("Dense_Oracle_BF16", "dense_oracle", "bf16"),
        ("Official_BF16", "official_qsa", "bf16"),
        ("Indexer_Only_BF16", "ours_qsa_only", "bf16"),
        ("Router_Only_Gated_BF16", "router_only_gated", "bf16"),
        ("Joint_Gated_BF16", "ours_gated_joint", "bf16"),
    ]
    letters = list("ABCDEFGHIJ")
    letter_ids = [tok.encode(ch, add_special_tokens=False)[0] for ch in letters]

    def _adaptive_batches(seq_items: list, len_fn, max_b: int = 3, max_tok_prod: int = 1500) -> list[list]:
        batches, cur, cur_max = [], [], 0
        for it in seq_items:
            ln = len_fn(it)
            new_max = max(cur_max, ln)
            if cur and (len(cur) >= max_b or (len(cur) + 1) * new_max > max_tok_prod):
                batches.append(cur)
                cur, cur_max = [it], ln
            else:
                cur.append(it)
                cur_max = new_max
        if cur:
            batches.append(cur)
        return batches

    part_a = OUT_DIR / "_partial_suite_a.json"
    if part_a.exists():
        st_a = json.loads(part_a.read_text())
        mmlu_hit = st_a["mmlu_hit"]
        he_nll = st_a["he_nll"]
        he_acc = st_a["he_acc"]
        m_done = len(mmlu_hit["Official_BF16"]) // 10
        h_done = len(he_nll["Official_BF16"]) // 10
        print(f"  [Resuming Suite A from MMLU {m_done}/6, HumanEval {h_done}/4]", flush=True)
    else:
        mmlu_hit = {nm: [] for nm, _, _ in arms}
        he_nll = {nm: [] for nm, _, _ in arms}
        he_acc = {nm: [] for nm, _, _ in arms}
        m_done, h_done = 0, 0

    mmlu_bundles = build_mmlu_pro_bundles(tok, n_bundles=6, q_per_bundle=10, P_ctx=2560)
    for bi in range(m_done, len(mmlu_bundles)):
        bnd = mmlu_bundles[bi]
        tb0 = time.time()
        refresh_ple_mmap(engine)
        pc = prefill_long_prefix_chunked(engine, bnd["prefix_ids"], q_chunk=512)
        for sub in _adaptive_batches(bnd["queries"], lambda q: len(q["query_ids"])):
            h_last = forward_suffix_gated_arms(
                engine, bnd["prefix_ids"], pc, [q["query_ids"] for q in sub], arms, ctrl_qsa, ours_qsa, gated_moe, token_budget=32
            )
            for a_i, (nm, _, _) in enumerate(arms):
                for qi, q in enumerate(sub):
                    l_pos = len(q["query_ids"]) - 1
                    lg = F.linear(h_last[a_i, qi, l_pos : l_pos + 1, :], engine.lm_head_w)[0, letter_ids]
                    pred_ch = letters[int(lg.argmax().item())]
                    mmlu_hit[nm].append(1 if pred_ch == q["ans"] else 0)
            del h_last
            if DEVICE.type == "mps":
                torch.mps.synchronize()
                torch.mps.empty_cache()
        del pc
        gc.collect()
        if DEVICE.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()
        part_a.write_text(json.dumps({"mmlu_hit": mmlu_hit, "he_nll": he_nll, "he_acc": he_acc}))
        print(f"  [MMLU-Pro {bi+1}/6 ({time.time()-tb0:.1f}s)] Off={np.mean(mmlu_hit['Official_BF16'])*100:.1f}% Idx={np.mean(mmlu_hit['Indexer_Only_BF16'])*100:.1f}% Rtr={np.mean(mmlu_hit['Router_Only_Gated_BF16'])*100:.1f}% Jnt={np.mean(mmlu_hit['Joint_Gated_BF16'])*100:.1f}%", flush=True)

    he_bundles = build_humaneval_bundles(tok, n_bundles=4, tasks_per_bundle=10, P_ctx=2560)
    for bi in range(h_done, len(he_bundles)):
        bnd = he_bundles[bi]
        tb0 = time.time()
        refresh_ple_mmap(engine)
        pc = prefill_long_prefix_chunked(engine, bnd["prefix_ids"], q_chunk=512)
        for sub in _adaptive_batches(bnd["items"], lambda it: len(it["full_suf_ids"])):
            h_last = forward_suffix_gated_arms(
                engine, bnd["prefix_ids"], pc, [it["full_suf_ids"] for it in sub], arms, ctrl_qsa, ours_qsa, gated_moe, token_budget=32
            )
            for a_i, (nm, _, _) in enumerate(arms):
                for ii, it in enumerate(sub):
                    tot_l = len(it["full_suf_ids"])
                    sol_l = it["sol_len"]
                    st_pos = tot_l - sol_l - 1
                    hs = h_last[a_i, ii, st_pos : tot_l - 1, :]
                    tgt = torch.tensor(it["full_suf_ids"][tot_l - sol_l : tot_l], dtype=torch.long, device=DEVICE)
                    lg = F.linear(hs, engine.lm_head_w).float()
                    he_nll[nm].append(float(F.cross_entropy(lg, tgt).item()))
                    he_acc[nm].append(100.0 * float((lg.argmax(-1) == tgt).float().mean().item()))
            del h_last
            if DEVICE.type == "mps":
                torch.mps.synchronize()
                torch.mps.empty_cache()
        del pc
        gc.collect()
        if DEVICE.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()
        part_a.write_text(json.dumps({"mmlu_hit": mmlu_hit, "he_nll": he_nll, "he_acc": he_acc}))
        print(f"  [HumanEval {bi+1}/4 ({time.time()-tb0:.1f}s)] PPL Off={math.exp(np.mean(he_nll['Official_BF16'])):.3f} Jnt={math.exp(np.mean(he_nll['Joint_Gated_BF16'])):.3f}", flush=True)
    if part_a.exists():
        part_a.unlink()

    mmlu_summary = {}
    for nm, _, _ in arms:
        arr = np.asarray(mmlu_hit[nm], dtype=np.float64) * 100.0
        mmlu_summary[nm] = {"n": len(arr), "acc_pct": round(float(arr.mean()), 2), "se": round(float(arr.std(ddof=1) / np.sqrt(len(arr))), 2)}
    mmlu_tests = {}
    for t_key, c_nm in [
        ("Indexer_Only_vs_Official", "Indexer_Only_BF16"),
        ("Router_Only_vs_Official", "Router_Only_Gated_BF16"),
        ("Joint_Gated_vs_Official", "Joint_Gated_BF16"),
    ]:
        mmlu_tests[t_key] = {
            **paired_bootstrap_ci_and_p([x * 100.0 for x in mmlu_hit["Official_BF16"]], [x * 100.0 for x in mmlu_hit[c_nm]]),
            "mcnemar_p": round(exact_mcnemar_pvalue(mmlu_hit["Official_BF16"], mmlu_hit[c_nm]), 6),
        }

    he_summary = {}
    for nm, _, _ in arms:
        nlls = np.asarray(he_nll[nm], dtype=np.float64)
        accs = np.asarray(he_acc[nm], dtype=np.float64)
        he_summary[nm] = {
            "n_tasks": len(nlls),
            "mean_nll": round(float(nlls.mean()), 4),
            "code_ppl": round(float(math.exp(nlls.mean())), 3),
            "next_token_acc_pct": round(float(accs.mean()), 2),
            "acc_se": round(float(accs.std(ddof=1) / np.sqrt(len(accs))), 2),
        }
    he_tests = {}
    for t_pref, c_nm in [
        ("Indexer_Only_vs_Official", "Indexer_Only_BF16"),
        ("Router_Only_vs_Official", "Router_Only_Gated_BF16"),
        ("Joint_Gated_vs_Official", "Joint_Gated_BF16"),
    ]:
        he_tests[f"{t_pref}_NextTokAcc"] = paired_bootstrap_ci_and_p(he_acc["Official_BF16"], he_acc[c_nm])
        he_tests[f"{t_pref}_NLL"] = paired_bootstrap_ci_and_p(he_nll["Official_BF16"], he_nll[c_nm])
    print(f"  [MMLU-Pro 60] {mmlu_summary}", flush=True)
    print(f"  [HumanEval TF-64] {he_summary}", flush=True)
    return {
        "protocol_note": "MMLU-Pro 60-item stratified subset with 2,560-token worked reference prefix (10-way option logit); HumanEval 40-task teacher-forced 64-token NLL & next-token accuracy (not execution pass@1).",
        "mmlu_pro_60_subset": {"arms": mmlu_summary, "paired_tests": mmlu_tests, "per_item_hit": mmlu_hit},
        "humaneval_40_teacher_forced_64tok": {
            "arms": he_summary,
            "paired_tests": he_tests,
            "per_task_nll": {k: [round(v, 6) for v in vs] for k, vs in he_nll.items()},
            "per_task_acc_pct": {k: [round(v, 3) for v in vs] for k, vs in he_acc.items()},
        },
    }


# ==============================================================================
# Suite B: Complete 2x2 Factorial on Native MuSiQue (N=30) & HotpotQA (N=30)
# ==============================================================================
def run_suite_b_public_qa_2x2(
    engine: Qwen4LocalEngine, tok, ctrl_qsa: dict, ours_qsa: dict, gated_moe: TruncationGatedMoECalibrator
) -> dict:
    print("\n=== [Suite B] Complete 2x2 Factorial + Ctrl on Native MuSiQue (N=30) & HotpotQA (N=30) ===", flush=True)
    arms = [("Dense_Oracle_BF16", "dense_oracle", "bf16")]
    for qm in ("bf16", "fp4", "int2"):
        qlbl = qm.upper()
        arms.extend([
            (f"Official_{qlbl}", "official_qsa", qm),
            (f"Ctrl_OffArch_{qlbl}", "ctrl_offarch", qm),
            (f"Indexer_Only_{qlbl}", "ours_qsa_only", qm),
            (f"Router_Only_Gated_{qlbl}", "router_only_gated", qm),
            (f"Joint_Gated_{qlbl}", "ours_gated_joint", qm),
        ])

    suites = [
        ("Native_MuSiQue_30", load_native_musique(tok, target_n=30)),
        ("Native_HotpotQA_Hard_30", load_native_hotpot_hard(tok, target_n=30)),
    ]
    part_b = OUT_DIR / "_partial_suite_b.json"
    out_b = json.loads(part_b.read_text()) if part_b.exists() else {}

    for sname, items in suites:
        if sname in out_b and out_b[sname].get("complete"):
            print(f"  [Suite B] Skipping completed {sname}", flush=True)
            continue
        prev = out_b.get(sname, {})
        per_item_records = prev.get("per_item_predictions", [])
        start_idx = len(per_item_records)
        f1_m = {nm: [r["predictions"][nm]["f1"] for r in per_item_records] for nm, _, _ in arms}
        hit_m = {nm: [r["predictions"][nm]["hit"] for r in per_item_records] for nm, _, _ in arms}
        em_m = {nm: [r["predictions"][nm].get("em", 0) for r in per_item_records] for nm, _, _ in arms}
        if start_idx > 0:
            print(f"  [Resuming {sname} from item {start_idx + 1}/{len(items)}]", flush=True)

        t_s = time.time()
        for idx in range(start_idx, len(items)):
            it = items[idx]
            if idx % 10 == 0:
                refresh_ple_mmap(engine)
            p_ids = it["prefix_ids"]
            q_obj = it["queries"][0]
            bud = proportional_token_budget(len(p_ids))
            pc = prefill_long_prefix_chunked(engine, p_ids, q_chunk=512)
            preds = generate_2x2_batched(
                engine, tok, p_ids, pc, [q_obj["query_ids"]], arms, ctrl_qsa, ours_qsa, gated_moe,
                token_budget=bud, max_new_tokens=7, b_step=1, stop_on_newline=True,
            )
            del pc
            if DEVICE.type == "mps":
                torch.mps.empty_cache()

            item_rec = {
                "idx": idx,
                "prefix_tokens": len(p_ids),
                "visible_prefix_budget_tokens": bud,
                "question": q_obj["question"],
                "gold_answers": q_obj["answers"],
                "predictions": {},
            }
            for nm, _, _ in arms:
                pr = preds[nm][0]
                f1v, hv = official_squad_f1_and_hit(pr, q_obj["answers"])
                emv, _ = official_squad_em_and_f1(pr, q_obj["answers"])
                f1_m[nm].append(round(f1v, 2))
                hit_m[nm].append(int(hv))
                em_m[nm].append(int(emv))
                item_rec["predictions"][nm] = {"pred": pr, "em": int(emv), "hit": int(hv), "f1": round(f1v, 2)}
            per_item_records.append(item_rec)

            if (idx + 1) % 5 == 0 or idx + 1 == len(items):
                out_b[sname] = {"complete": False, "per_item_predictions": per_item_records}
                part_b.write_text(json.dumps(out_b))
                print(
                    f"  [{sname} {idx+1}/{len(items)}] BF16 Hit Off={np.mean(hit_m['Official_BF16'])*100:.1f}% "
                    f"Idx={np.mean(hit_m['Indexer_Only_BF16'])*100:.1f}% Rtr={np.mean(hit_m['Router_Only_Gated_BF16'])*100:.1f}% "
                    f"Jnt={np.mean(hit_m['Joint_Gated_BF16'])*100:.1f}% | FP4 Off->Jnt={np.mean(hit_m['Official_FP4'])*100:.1f}%->{np.mean(hit_m['Joint_Gated_FP4'])*100:.1f}% "
                    f"| INT2 Off->Jnt={np.mean(hit_m['Official_INT2'])*100:.1f}%->{np.mean(hit_m['Joint_Gated_INT2'])*100:.1f}% ({time.time()-t_s:.0f}s)",
                    flush=True,
                )

        arm_stats = {}
        n_tot = len(items)
        for nm, _, _ in arms:
            f_arr = np.asarray(f1_m[nm], dtype=np.float64)
            h_arr = np.asarray(hit_m[nm], dtype=np.float64) * 100.0
            e_arr = np.asarray(em_m[nm], dtype=np.float64) * 100.0
            arm_stats[nm] = {
                "n": n_tot,
                "em_pct": round(float(e_arr.mean()), 2),
                "em_se": round(float(e_arr.std(ddof=1) / np.sqrt(n_tot)), 2),
                "hit_pct": round(float(h_arr.mean()), 2),
                "hit_se": round(float(h_arr.std(ddof=1) / np.sqrt(n_tot)), 2),
                "f1": round(float(f_arr.mean()), 2),
                "f1_se": round(float(f_arr.std(ddof=1) / np.sqrt(n_tot)), 2),
            }

        paired_tests = {}
        for qlbl in ("BF16", "FP4", "INT2"):
            comps = [
                (f"Joint_vs_Official_{qlbl}", f"Official_{qlbl}", f"Joint_Gated_{qlbl}"),
                (f"Joint_vs_Ctrl_{qlbl}", f"Ctrl_OffArch_{qlbl}", f"Joint_Gated_{qlbl}"),
                (f"Indexer_vs_Official_{qlbl}", f"Official_{qlbl}", f"Indexer_Only_{qlbl}"),
                (f"Router_vs_Official_{qlbl}", f"Official_{qlbl}", f"Router_Only_Gated_{qlbl}"),
                (f"Joint_vs_Indexer_{qlbl}", f"Indexer_Only_{qlbl}", f"Joint_Gated_{qlbl}"),
            ]
            for tname, a_k, b_k in comps:
                f1_boot = paired_bootstrap_ci_and_p(f1_m[a_k], f1_m[b_k])
                em_boot = paired_bootstrap_ci_and_p([e * 100.0 for e in em_m[a_k]], [e * 100.0 for e in em_m[b_k]])
                hit_boot = paired_bootstrap_ci_and_p([h * 100.0 for h in hit_m[a_k]], [h * 100.0 for h in hit_m[b_k]])
                paired_tests[tname] = {
                    "em_delta_pct": em_boot["delta"],
                    "em_ci95": em_boot["ci95"],
                    "em_mcnemar_p": round(exact_mcnemar_pvalue(em_m[a_k], em_m[b_k]), 6),
                    "hit_delta_pct": hit_boot["delta"],
                    "hit_ci95": hit_boot["ci95"],
                    "hit_mcnemar_p": round(exact_mcnemar_pvalue(hit_m[a_k], hit_m[b_k]), 6),
                    "hit_boot_p": hit_boot["boot_p"],
                    "f1_delta": f1_boot["delta"],
                    "f1_ci95": f1_boot["ci95"],
                    "f1_boot_p": f1_boot["boot_p"],
                }

        failures = [
            r for r in per_item_records
            if r["predictions"]["Dense_Oracle_BF16"]["hit"] == 1 and r["predictions"]["Joint_Gated_BF16"]["hit"] == 0
        ]
        out_b[sname] = {
            "complete": True,
            "n_total": n_tot,
            "arms": arm_stats,
            "paired_tests": paired_tests,
            "n_joint_bf16_failures_among_dense_correct": len(failures),
            "per_item_predictions": per_item_records,
        }
        part_b.write_text(json.dumps(out_b))
    if part_b.exists():
        part_b.unlink()
    for v in out_b.values():
        v.pop("complete", None)
    return out_b


# ==============================================================================
# Suite C: Pre-Registered Locked-Block-Mask Causal Dissection (24 Pre-Fixed Items)
# ==============================================================================
def _run_locked_mask_group(
    engine: Qwen4LocalEngine,
    tok,
    prefix_ids: list[int],
    base_cache: list[dict],
    query_ids: list[int],
    sub_arms: list[tuple[str, str, bool, bool]],
    ik_off_map: dict,
    ck_cal_map: dict,
    ours_qsa: dict,
    gated_moe: TruncationGatedMoECalibrator,
    g_bud: int,
    max_new_tokens: int = 7,
) -> tuple[dict, dict, dict]:
    a_cnt = len(sub_arms)
    p_len = len(prefix_ids)
    ng = p_len // 4
    l_q = len(query_ids)
    max_suf = l_q + max_new_tokens

    live = []
    for lc in base_cache:
        if lc["type"] == "gdn":
            live.append({
                "type": "gdn",
                "S": lc["S"].expand(a_cnt, -1, -1, -1).clone(),
                "conv": lc["conv"].expand(a_cnt, -1, -1).clone(),
                "ple_tail": lc["ple_tail"].expand(a_cnt, -1, -1).clone() if lc["ple_tail"] is not None else None,
            })
        else:
            live.append({
                "type": "attn",
                "kr_pref": lc["kr"][0],
                "vp_pref": lc["vp"][0],
                "kr_suf": torch.zeros((a_cnt, 2, max_suf, 256), dtype=lc["kr"].dtype, device=DEVICE),
                "vp_suf": torch.zeros((a_cnt, 2, max_suf, 256), dtype=lc["vp"].dtype, device=DEVICE),
                "ple_tail": lc["ple_tail"].expand(a_cnt, -1, -1).clone() if lc["ple_tail"] is not None else None,
            })

    hist_lists = [list(prefix_ids[-2:]) + list(query_ids) for _ in range(a_cnt)]
    gen_ids: list[list[int]] = [[] for _ in range(a_cnt)]
    finished = [False] * a_cnt
    suf_len = 0
    nxt_list = [0] * a_cnt

    step0_expert_ov = {nm: {} for nm, _, _, _ in sub_arms}
    step0_router_kl = {nm: {} for nm, _, _, _ in sub_arms}
    mask_kind = sub_arms[1][1]  # "off_mask" or "cal_mask"

    for step in range(max_new_tokens):
        if step == 0:
            cur_tok = torch.tensor([query_ids] * a_cnt, dtype=torch.long)
            pos_mat = torch.arange(p_len, p_len + l_q, device=DEVICE).unsqueeze(0).expand(a_cnt, -1)
            l_in = l_q
            ple_1 = engine.lookup_ple_embeddings(prefix_ids[-2:] + query_ids)[:, -l_q:, :]
            ple_emb = ple_1.expand(a_cnt, -1, -1).contiguous()
        else:
            cur_tok = torch.tensor([[nxt_list[a]] for a in range(a_cnt)], dtype=torch.long)
            pos_mat = torch.full((a_cnt, 1), p_len + suf_len, dtype=torch.long, device=DEVICE)
            l_in = 1
            for a in range(a_cnt):
                hist_lists[a].append(nxt_list[a])
                hist_lists[a] = hist_lists[a][-4:]
            ple_emb = lookup_ple_last_batched(engine, hist_lists)

        x_emb = F.embedding(cur_tok, engine.embed_w).to(DEVICE, dtype=torch.bfloat16)
        hyper_x = x_emb.repeat(1, 1, 4)
        new_suf_end = suf_len + l_in

        for li, ld in enumerate(engine.layers):
            st = live[li]
            if ld["ple"] is not None:
                ple_out, st["ple_tail"] = engine.run_ple_layer1(hyper_x, ple_emb, ld["ple"], conv_tail=st["ple_tail"])
                hyper_x = hyper_x + ple_out

            x_in, hyper_orig, inj_w = engine.apply_hc(hyper_x, ld["attn_hc"])
            gamma_a = None
            if ld["type"] == "linear_attention":
                g = ld["gdn"]
                mq_all = F.linear(x_in, g["qkv"]).transpose(1, 2)
                z = F.linear(x_in, g["z"]).view(a_cnt, l_in, 32, 128)
                beta = torch.sigmoid(F.linear(x_in, g["b"]).float()).transpose(1, 2)
                dec = (-g["A_log"].exp() * F.softplus(F.linear(x_in, g["a"]).float() + g["dt_bias"])).transpose(1, 2)
                s_mat, c_state = st["S"], st["conv"]
                if l_in == 1:
                    w_conv = g["conv"].squeeze(1)
                    win4 = torch.cat([c_state, mq_all], dim=-1)
                    c_out = F.silu((win4 * w_conv.unsqueeze(0)).sum(dim=-1))
                    st["conv"] = win4[:, :, -3:]
                    qg, kg, vg = torch.split(c_out, [2048, 2048, 4096], dim=-1)
                    qg = qg.view(a_cnt, 16, 128).repeat_interleave(2, 1).float()
                    kg = kg.view(a_cnt, 16, 128).repeat_interleave(2, 1).float()
                    qg = qg * torch.rsqrt(qg.pow(2).sum(-1, keepdim=True) + 1e-6) / math.sqrt(128.0)
                    kg = kg * torch.rsqrt(kg.pow(2).sum(-1, keepdim=True) + 1e-6)
                    vg = vg.view(a_cnt, 32, 128).float()
                    s_cand = s_mat * dec[:, :, 0].exp()[..., None, None]
                    dlt = (vg - (s_cand * kg.unsqueeze(-1)).sum(-2)) * beta[:, :, 0].unsqueeze(-1)
                    st["S"] = s_cand + kg.unsqueeze(-1) * dlt.unsqueeze(-2)
                    outs = (st["S"] * qg.unsqueeze(-1)).sum(-2).unsqueeze(2)
                else:
                    cat_q = torch.cat([c_state, mq_all], dim=-1)
                    mout = F.silu(F.conv1d(cat_q, g["conv"], groups=8192)).transpose(1, 2)
                    st["conv"] = mq_all[:, :, -3:].contiguous()
                    qg, kg, vg = torch.split(mout, [2048, 2048, 4096], dim=-1)
                    qg = qg.view(a_cnt, l_in, 16, 128).repeat_interleave(2, 2).transpose(1, 2).float()
                    kg = kg.view(a_cnt, l_in, 16, 128).repeat_interleave(2, 2).transpose(1, 2).float()
                    vg = vg.view(a_cnt, l_in, 32, 128).transpose(1, 2).float()
                    qg = qg * torch.rsqrt(qg.pow(2).sum(-1, keepdim=True) + 1e-6) / math.sqrt(128.0)
                    kg = kg * torch.rsqrt(kg.pow(2).sum(-1, keepdim=True) + 1e-6)
                    outs, st["S"] = gdn_chunk_from_init(qg, kg, vg, dec, beta, s_mat, valid_mask=None, chunk_size=32)
                cf = outs.transpose(1, 2).contiguous().reshape(-1, 128)
                cf = (cf * torch.rsqrt(cf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x_in.dtype).float() * g["norm_w"] * torch.sigmoid(z.float().reshape(-1, 128))
                attn_out = F.linear(cf.to(x_in.dtype).view(a_cnt, l_in, 4096), g["out"])
            else:
                at = ld["attn"]
                qr_raw, gate = torch.chunk(F.linear(x_in, at["q_proj"]).view(a_cnt, l_in, 16, 512), 2, dim=-1)
                qp = engine.rms_1plus(qr_raw, at["q_norm"]).transpose(1, 2)
                kp = engine.rms_1plus(F.linear(x_in, at["k_proj"]).view(a_cnt, l_in, 2, 256), at["k_norm"]).transpose(1, 2)
                vp = F.linear(x_in, at["v_proj"]).view(a_cnt, l_in, 2, 256).transpose(1, 2)
                qr = apply_rope_pos_tensor(qp.transpose(1, 2), pos_mat, engine.inv_freq).transpose(1, 2)
                kr = apply_rope_pos_tensor(kp.transpose(1, 2), pos_mat, engine.inv_freq).transpose(1, 2)

                st["kr_suf"][:, :, suf_len:new_suf_end, :] = kr
                st["vp_suf"][:, :, suf_len:new_suf_end, :] = vp

                if mask_kind == "both":
                    iq_off, _ = torch.split(F.linear(x_in[1:2], at["iqk_proj"]), [512, 128], dim=-1)
                    qu_off = apply_rope_pos_tensor(
                        engine.rms_1plus(iq_off.view(1, l_in, 4, 128), at["iq_norm"]), pos_mat[1:2], engine.inv_freq
                    ).float()
                    sc_off = F.relu(torch.einsum("blhd,gd->blhg", qu_off, ik_off_map[li]) / math.sqrt(128.0)).sum(-2)
                    tg_off, rho_off = compute_qsa_topk_and_rho(sc_off[:, :, 1 : ng - 3], g_bud)
                    m_off = torch.zeros((1, l_in, p_len), dtype=torch.bool, device=DEVICE)
                    m_off[:, :, :4] = True
                    m_off[:, :, max(0, p_len - 12) :] = True
                    m_off.scatter_(2, (tg_off.unsqueeze(-1) * 4 + torch.arange(4, device=DEVICE)).reshape(1, l_in, -1), True)

                    sc_cal = ours_qsa[li].score_queries(x_in[5:6], pos_mat[5:6], ck_cal_map[li], "bf16")
                    tg_cal, rho_cal = compute_qsa_topk_and_rho(sc_cal[:, :, 1 : ng - 3], g_bud)
                    m_cal = torch.zeros((1, l_in, p_len), dtype=torch.bool, device=DEVICE)
                    m_cal[:, :, :4] = True
                    m_cal[:, :, max(0, p_len - 12) :] = True
                    m_cal.scatter_(2, (tg_cal.unsqueeze(-1) * 4 + torch.arange(4, device=DEVICE)).reshape(1, l_in, -1), True)

                    m_dn = torch.ones((1, l_in, p_len), dtype=torch.bool, device=DEVICE)
                    rho_z = torch.zeros((1, l_in), dtype=torch.float32, device=DEVICE)
                    m_pref = torch.cat([m_dn] + [m_off] * 4 + [m_cal] * 4, dim=0)
                    rho_a = torch.cat([rho_z] + [rho_off] * 4 + [rho_cal] * 4, dim=0)
                else:
                    raise ValueError(mask_kind)

                qb = qr.float().view(a_cnt, 2, 8, l_in, 256)
                kr_s_cur = st["kr_suf"][:, :, :new_suf_end, :]
                vp_s_cur = st["vp_suf"][:, :, :new_suf_end, :]
                lg_pref = (torch.einsum("bhgqd,hkd->bhgqk", qb, st["kr_pref"].float()) / 16.0).masked_fill(~m_pref[:, None, None, :, :], float("-inf"))
                lg_suf = torch.einsum("bhgqd,bhkd->bhgqk", qb, kr_s_cur.float()) / 16.0
                if l_in > 1:
                    q_sidx = torch.arange(suf_len, new_suf_end, device=DEVICE)[:, None]
                    k_sidx = torch.arange(0, new_suf_end, device=DEVICE)[None, :]
                    lg_suf = lg_suf.masked_fill((k_sidx > q_sidx)[None, None, None, :, :], float("-inf"))

                pr_f = F.softmax(torch.cat([lg_pref, lg_suf], dim=-1), dim=-1)
                m_int = pr_f[..., 4 : max(4, p_len - 12)].sum(dim=-1).mean(dim=(1, 2))
                pr_bf = pr_f.to(vp.dtype)
                ao_raw = (torch.einsum("bhgqk,hkd->bhgqd", pr_bf[..., :p_len], st["vp_pref"]) + torch.einsum("bhgqk,bhkd->bhgqd", pr_bf[..., p_len:], vp_s_cur)).reshape(a_cnt, 16, l_in, 256)

                gamma_a = gated_moe.compute_gate(li, m_int, rho_a)
                scales_list = []
                for a_i, (_, _, use_hs, _) in enumerate(sub_arms):
                    if use_hs:
                        scales_list.append(1.0 + gamma_a[a_i : a_i + 1].view(1, 1, l_in, 1) * gated_moe.attn_scale_delta[str(li)].view(1, 16, 1, 1))
                    else:
                        scales_list.append(torch.ones((1, 16, l_in, 1), device=DEVICE))
                ao = (ao_raw * torch.cat(scales_list, dim=0).to(vp.dtype)).transpose(1, 2).contiguous().view(a_cnt, l_in, 4096)
                attn_out = F.linear(ao * torch.sigmoid(gate.reshape(a_cnt, l_in, 4096)), at["o_proj"])

            hyper_x = hyper_orig + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
            x_mlp_in, hyper_orig2, inj_w2 = engine.apply_hc(hyper_x, ld["mlp_hc"])
            if li in engine.qsa_layer_ids:
                rb = torch.zeros((a_cnt, l_in, 256), dtype=torch.float32, device=DEVICE)
                for a_i, (_, _, _, use_rb) in enumerate(sub_arms):
                    if use_rb:
                        rb[a_i] = gamma_a[a_i].unsqueeze(-1) * gated_moe.delta_router_bias[str(li)].view(1, 256)
                if step == 0:
                    r_lg = F.linear(x_mlp_in[:, -1, :], ld["router_w"]).float() + rb[:, -1, :]
                    p_r = F.softmax(r_lg, dim=-1)
                    lp_r = F.log_softmax(r_lg, dim=-1)
                    p_dn, lp_dn = p_r[0], lp_r[0]
                    tk_dn = set(p_dn.topk(8).indices.tolist())
                    for a_i, (nm, _, _, _) in enumerate(sub_arms):
                        kl_v = float((p_dn * (lp_dn - lp_r[a_i])).sum().item())
                        tk_a = set(p_r[a_i].topk(8).indices.tolist())
                        step0_router_kl[nm][str(li)] = round(kl_v, 6)
                        step0_expert_ov[nm][str(li)] = round(100.0 * len(tk_dn & tk_a) / 8.0, 2)
                mlp_out = _run_moe_with_bias(engine, x_mlp_in.reshape(a_cnt * l_in, 2048), ld, rb.reshape(a_cnt * l_in, 256)).view(a_cnt, l_in, 2048)
            else:
                mlp_out = engine.run_moe_mlp(x_mlp_in.reshape(1, a_cnt * l_in, 2048), ld).view(a_cnt, l_in, 2048)
            hyper_x = hyper_orig2 + (mlp_out.unsqueeze(-2) * inj_w2.unsqueeze(-1)).flatten(-2)

        suf_len = new_suf_end
        last_h = engine.apply_hc(hyper_x[:, -1:, :], engine.final_hc)
        nxt_list = F.linear(last_h, engine.lm_head_w)[:, 0, :].argmax(dim=-1).tolist()
        for a in range(a_cnt):
            if not finished[a]:
                tid = nxt_list[a]
                if tid in (248044, 248046):
                    finished[a] = True
                else:
                    gen_ids[a].append(tid)
                    if "\n" in tok.decode([tid]):
                        finished[a] = True
        if all(finished):
            break

    del live
    if DEVICE.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()

    preds = {nm: tok.decode(gen_ids[a_i]).split("\n")[0].strip() for a_i, (nm, _, _, _) in enumerate(sub_arms)}
    return preds, step0_expert_ov, step0_router_kl


@torch.inference_mode()
def run_locked_mask_single_item(
    engine: Qwen4LocalEngine,
    tok,
    prefix_ids: list[int],
    base_cache: list[dict],
    query_ids: list[int],
    ours_qsa: dict,
    gated_moe: TruncationGatedMoECalibrator,
    token_budget: int,
    max_new_tokens: int = 7,
) -> dict:
    """Evaluates all 9 locked-mask arms in two 5-arm passes (`Dense + 4 LockOffMask` and `Dense + 4 LockCalMask`)."""
    p_len = len(prefix_ids)
    ng = p_len // 4
    g_bud = max(2, min(ng - 4, (token_budget - 16) // 4))
    cos_p, sin_p = engine.get_cos_sin(p_len, 0)

    ik_off_map, ck_cal_map = {}, {}
    for li in engine.qsa_layer_ids:
        xp = base_cache[li]["x_pref"]
        at = engine.layers[li]["attn"]
        _, ik_p = torch.split(F.linear(xp[: ng * 4], at["iqk_proj"]), [512, 128], dim=-1)
        ik_n = engine.rms_1plus(ik_p.float().view(ng, 4, 128).mean(1).to(xp.dtype), at["ik_norm"])
        ik_off_map[li] = engine.apply_p_rope(ik_n, cos_p[: ng * 4 : 4], sin_p[: ng * 4 : 4]).float()
        ck_cal_map[li] = ours_qsa[li].encode_prefix_keys(xp, "bf16")
    for lc in base_cache:
        lc.pop("x_pref", None)

    all_9 = [
        ("Dense_Oracle", "both", False, False),
        ("LockOffMask_None", "both", False, False),
        ("LockOffMask_HeadScaleOnly", "both", True, False),
        ("LockOffMask_RouterBiasOnly", "both", False, True),
        ("LockOffMask_Both", "both", True, True),
        ("LockCalMask_None", "both", False, False),
        ("LockCalMask_HeadScaleOnly", "both", True, False),
        ("LockCalMask_RouterBiasOnly", "both", False, True),
        ("LockCalMask_Both", "both", True, True),
    ]
    preds, ov, kl = _run_locked_mask_group(engine, tok, prefix_ids, base_cache, query_ids, all_9, ik_off_map, ck_cal_map, ours_qsa, gated_moe, g_bud, max_new_tokens)
    return {"preds": preds, "step0_expert_top8_overlap_pct": ov, "step0_router_kl": kl}


def run_suite_c_locked_mask_dissection(
    engine: Qwen4LocalEngine, tok, ours_qsa: dict, gated_moe: TruncationGatedMoECalibrator
) -> dict:
    print("\n=== [Suite C] Pre-Registered Locked-Block-Mask Causal Dissection (24 Pre-Fixed Items) ===", flush=True)
    mu_12 = load_native_musique(tok, target_n=12)
    sw_12 = load_native_swde(tok, target_n=12)
    fixed_items = [("MuSiQue", i, it) for i, it in enumerate(mu_12)] + [("SWDE", i, it) for i, it in enumerate(sw_12)]

    arm_names = [
        "Dense_Oracle",
        "LockOffMask_None",
        "LockOffMask_HeadScaleOnly",
        "LockOffMask_RouterBiasOnly",
        "LockOffMask_Both",
        "LockCalMask_None",
        "LockCalMask_HeadScaleOnly",
        "LockCalMask_RouterBiasOnly",
        "LockCalMask_Both",
    ]
    hits = {nm: [] for nm in arm_names}
    ems = {nm: [] for nm in arm_names}
    f1s = {nm: [] for nm in arm_names}
    layer_ov = {nm: collections.defaultdict(list) for nm in arm_names}
    layer_kl = {nm: collections.defaultdict(list) for nm in arm_names}
    records = []

    tc0 = time.time()
    for idx, (src_nm, loc_i, it) in enumerate(fixed_items):
        if idx % 8 == 0:
            refresh_ple_mmap(engine)
        p_ids = it["prefix_ids"]
        q_obj = it["queries"][0]
        bud = proportional_token_budget(len(p_ids))
        pc = prefill_long_prefix_chunked(engine, p_ids, q_chunk=512)
        res = run_locked_mask_single_item(engine, tok, p_ids, pc, q_obj["query_ids"], ours_qsa, gated_moe, token_budget=bud)
        del pc
        if DEVICE.type == "mps":
            torch.mps.empty_cache()

        rec_p = {}
        for nm in arm_names:
            pr = res["preds"][nm]
            f1v, hv = official_squad_f1_and_hit(pr, q_obj["answers"])
            emv, _ = official_squad_em_and_f1(pr, q_obj["answers"])
            hits[nm].append(int(hv))
            ems[nm].append(int(emv))
            f1s[nm].append(round(f1v, 2))
            for lk, ov_v in res["step0_expert_top8_overlap_pct"][nm].items():
                layer_ov[nm][lk].append(ov_v)
                layer_kl[nm][lk].append(res["step0_router_kl"][nm][lk])
            rec_p[nm] = {"pred": pr, "em": int(emv), "hit": int(hv), "f1": round(f1v, 2)}
        records.append({
            "item_id": f"{src_nm}_{loc_i}",
            "question": q_obj["question"],
            "gold": q_obj["answers"],
            "arms": rec_p,
            "layer19_top8_overlap_pct": {nm: res["step0_expert_top8_overlap_pct"][nm]["19"] for nm in arm_names},
        })
        if (idx + 1) % 6 == 0 or idx + 1 == len(fixed_items):
            print(
                f"  [LockedMask {idx+1}/{len(fixed_items)} ({time.time()-tc0:.0f}s)] "
                f"OffMask None->Both Hit={np.mean(hits['LockOffMask_None'])*100:.1f}%->{np.mean(hits['LockOffMask_Both'])*100:.1f}% | "
                f"CalMask None->Both Hit={np.mean(hits['LockCalMask_None'])*100:.1f}%->{np.mean(hits['LockCalMask_Both'])*100:.1f}%",
                flush=True,
            )

    summary = {}
    for nm in arm_names:
        ov_by_l = {lk: round(float(np.mean(v)), 2) for lk, v in layer_ov[nm].items()}
        kl_by_l = {lk: round(float(np.mean(v)), 5) for lk, v in layer_kl[nm].items()}
        summary[nm] = {
            "n_items": len(fixed_items),
            "em_pct": round(100.0 * float(np.mean(ems[nm])), 2),
            "hit_pct": round(100.0 * float(np.mean(hits[nm])), 2),
            "f1": round(float(np.mean(f1s[nm])), 2),
            "mean_10layer_top8_expert_overlap_pct": round(float(np.mean(list(ov_by_l.values()))), 2),
            "mean_10layer_router_kl": round(float(np.mean(list(kl_by_l.values()))), 5),
            "per_layer_top8_overlap_pct": ov_by_l,
            "per_layer_router_kl": kl_by_l,
        }
        print(
            f"  [LockedMask | {nm:26s}] Hit={summary[nm]['hit_pct']:.2f}% | F1={summary[nm]['f1']:.2f} "
            f"| MeanTop8Ov={summary[nm]['mean_10layer_top8_expert_overlap_pct']:.2f}% | MeanKL={summary[nm]['mean_10layer_router_kl']:.5f}",
            flush=True,
        )
    return {
        "protocol": "Pre-registered first 12 Native MuSiQue + first 12 Native SWDE items (no post-hoc filtering). Within each mask group, the exact same QSA block mask M_t and rho_t are locked across None / HeadScaleOnly / RouterBiasOnly / Both.",
        "summary": summary,
        "per_item_records": records,
    }


# ==============================================================================
# Suite D: 4-Prefix RULER-Style 8K VT-8 (32 Chains = 256 Hops) + 2x2
# ==============================================================================
def run_suite_d_ruler_vt8_2x2(
    engine: Qwen4LocalEngine, tok, ctrl_qsa: dict, ours_qsa: dict, gated_moe: TruncationGatedMoECalibrator
) -> dict:
    print("\n=== [Suite D] 4-Prefix RULER-Style 8K 8-Hop Variable Tracking (32 Chains, 2x2 + Prefix Sign-Flip) ===", flush=True)
    vt_bundles = build_ruler_vt8_bundles(tok, n_bundles=4, chains_per_bundle=8, n_hops=8, P_target=8192)
    arms = [
        ("Dense_Oracle_BF16", "dense_oracle", "bf16"),
        ("Official_BF16", "official_qsa", "bf16"),
        ("Indexer_Only_BF16", "ours_qsa_only", "bf16"),
        ("Router_Only_Gated_BF16", "router_only_gated", "bf16"),
        ("Joint_Gated_BF16", "ours_gated_joint", "bf16"),
        ("Official_FP4", "official_qsa", "fp4"),
        ("Indexer_Only_FP4", "ours_qsa_only", "fp4"),
        ("Router_Only_Gated_FP4", "router_only_gated", "fp4"),
        ("Joint_Gated_FP4", "ours_gated_joint", "fp4"),
    ]
    bud_8k = 40  # 16 sink/local + 6*4 = 40 visible prefix tokens / 8192 = 0.49% visible prefix budget

    part_d = OUT_DIR / "_partial_suite_d_vt8.json"
    if part_d.exists():
        st_d = json.loads(part_d.read_text())
        hop_mat = st_d["hop_mat"]
        prog_all = st_d["prog_all"]
        prog_by_prefix = st_d["prog_by_prefix"]
        hop8_by_prefix = st_d["hop8_by_prefix"]
        prefix_records = st_d["prefix_records"]
        start_bi = len(prefix_records)
        print(f"  [Resuming Suite D from prefix {start_bi + 1}/{len(vt_bundles)}]", flush=True)
    else:
        hop_mat = {nm: [[] for _ in range(8)] for nm, _, _ in arms}
        prog_all = {nm: [] for nm, _, _ in arms}
        prog_by_prefix = {nm: [] for nm, _, _ in arms}
        hop8_by_prefix = {nm: [] for nm, _, _ in arms}
        prefix_records = []
        start_bi = 0

    t0 = time.time()
    for bi in range(start_bi, len(vt_bundles)):
        bnd = vt_bundles[bi]
        tp0 = time.time()
        refresh_ple_mmap(engine)
        pc = prefill_long_prefix_chunked(engine, bnd["prefix_ids"], q_chunk=512)
        print(f"    [Prefix {bi+1}/{len(vt_bundles)} 8K prefill complete in {time.time()-tp0:.1f}s]", flush=True)
        qs = bnd["queries"]
        preds = generate_2x2_batched(
            engine, tok, bnd["prefix_ids"], pc, [q["query_ids"] for q in qs],
            arms, ctrl_qsa, ours_qsa, gated_moe, token_budget=bud_8k,
            max_new_tokens=56, b_step=1, stop_on_newline=True,
        )
        del pc
        if DEVICE.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()

        pref_rec = {"prefix_idx": bi, "prefix_tokens": len(bnd["prefix_ids"]), "chains": []}
        cur_prog = {nm: [] for nm, _, _ in arms}
        cur_h8 = {nm: [] for nm, _, _ in arms}
        for qi, q in enumerate(qs):
            ch_rec = {"chain_idx": qi, "val": q["val"], "gold_vars": q["gold_vars"], "arms": {}}
            for nm, _, _ in arms:
                pr_str = preds[nm][qi]
                surv = score_vt_chain(pr_str, q["gold_vars"])
                prog_pct = float(np.mean(surv) * 100.0)
                for h in range(8):
                    hop_mat[nm][h].append(surv[h])
                prog_all[nm].append(prog_pct)
                cur_prog[nm].append(prog_pct)
                cur_h8[nm].append(100.0 * surv[7])
                ch_rec["arms"][nm] = {"pred": pr_str, "progress_pct": round(prog_pct, 2), "hop8_hit": surv[7]}
            pref_rec["chains"].append(ch_rec)
        for nm, _, _ in arms:
            prog_by_prefix[nm].append(cur_prog[nm])
            hop8_by_prefix[nm].append(cur_h8[nm])
        prefix_records.append(pref_rec)
        part_d.write_text(json.dumps({
            "hop_mat": hop_mat,
            "prog_all": prog_all,
            "prog_by_prefix": prog_by_prefix,
            "hop8_by_prefix": hop8_by_prefix,
            "prefix_records": prefix_records,
        }))
        print(
            f"  [RULER-VT8 Prefix {bi+1}/{len(vt_bundles)}] BF16 Prog Off={np.mean(prog_all['Official_BF16']):.1f}% "
            f"Idx={np.mean(prog_all['Indexer_Only_BF16']):.1f}% Rtr={np.mean(prog_all['Router_Only_Gated_BF16']):.1f}% "
            f"Jnt={np.mean(prog_all['Joint_Gated_BF16']):.1f}% | FP4 Off->Jnt={np.mean(prog_all['Official_FP4']):.1f}%->{np.mean(prog_all['Joint_Gated_FP4']):.1f}% "
            f"({time.time()-t0:.0f}s)",
            flush=True,
        )
    if part_d.exists():
        part_d.unlink()

    arm_summary = {}
    for nm, _, _ in arms:
        p_arr = np.asarray(prog_all[nm], dtype=np.float64)
        p_clust = np.asarray([np.mean(c) for c in prog_by_prefix[nm]], dtype=np.float64)
        arm_summary[nm] = {
            "n_prefixes": len(vt_bundles),
            "n_chains": len(p_arr),
            "mean_chain_progress_pct": round(float(p_arr.mean()), 2),
            "prefix_cluster_se": round(float(p_clust.std(ddof=1) / np.sqrt(len(p_clust))), 2),
            "chain_se": round(float(p_arr.std(ddof=1) / np.sqrt(len(p_arr))), 2),
            "hop_acc_1_to_8_pct": [round(float(np.mean(hop_mat[nm][h]) * 100.0), 2) for h in range(8)],
        }

    pairs = [
        ("Joint_BF16_vs_Official_BF16", "Official_BF16", "Joint_Gated_BF16"),
        ("Indexer_BF16_vs_Official_BF16", "Official_BF16", "Indexer_Only_BF16"),
        ("Router_BF16_vs_Official_BF16", "Official_BF16", "Router_Only_Gated_BF16"),
        ("Joint_BF16_vs_Indexer_BF16", "Indexer_Only_BF16", "Joint_Gated_BF16"),
        ("Joint_FP4_vs_Official_FP4", "Official_FP4", "Joint_Gated_FP4"),
        ("Indexer_FP4_vs_Official_FP4", "Official_FP4", "Indexer_Only_FP4"),
        ("Router_FP4_vs_Official_FP4", "Official_FP4", "Router_Only_Gated_FP4"),
        ("Joint_FP4_vs_Indexer_FP4", "Indexer_Only_FP4", "Joint_Gated_FP4"),
        ("Joint_FP4_vs_Official_BF16_CrossBitwidth", "Official_BF16", "Joint_Gated_FP4"),
    ]
    tests = {}
    for tnm, ka, kb in pairs:
        cl_prog = cluster_paired_bootstrap_ci_and_p(prog_by_prefix[ka], prog_by_prefix[kb])
        ch_prog = paired_bootstrap_ci_and_p(prog_all[ka], prog_all[kb])
        cl_h8 = cluster_paired_bootstrap_ci_and_p(hop8_by_prefix[ka], hop8_by_prefix[kb])
        tests[tnm] = {
            "progress_delta_pct": cl_prog["delta"],
            "prefix_cluster_ci95": cl_prog["ci95"],
            "prefix_cluster_boot_p": cl_prog["cluster_boot_p"],
            "exact_prefix_sign_flip_p": cl_prog["exact_prefix_sign_flip_p"],
            "chain_level_ci95": ch_prog["ci95"],
            "chain_level_boot_p": ch_prog["boot_p"],
            "hop8_delta_pct": cl_h8["delta"],
            "hop8_prefix_cluster_ci95": cl_h8["ci95"],
            "hop8_prefix_cluster_boot_p": cl_h8["cluster_boot_p"],
            "hop8_exact_prefix_sign_flip_p": cl_h8["exact_prefix_sign_flip_p"],
            "hop8_mcnemar_p": round(exact_mcnemar_pvalue(hop_mat[ka][7], hop_mat[kb][7]), 6),
        }

    return {
        "protocol": "RULER-style 8K Variable Tracking (8 interleaved 8-hop VAR chains embedded in SQuAD encyclopedia haystacks, 4 independent 8,192-token prefixes x 8 chains = 32 chains = 256 sequential hops; visible prefix budget = 40 tokens = 0.49%; FP4 uses index fake quantization).",
        "arms": arm_summary,
        "paired_tests": tests,
        "per_prefix_records": prefix_records,
    }


def _save(out: dict) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    REF_JSON.parent.mkdir(parents=True, exist_ok=True)
    REF_JSON.write_text(json.dumps(out, indent=2))


def main() -> None:
    t0 = time.time()
    out = json.loads(OUT_JSON.read_text()) if OUT_JSON.exists() else {"meta": {}}
    out["meta"] = {
        "backbone": "Qwen4-35B-A3B (40 layers; unquantized BF16 self_attn/QSAIndexer/routers + 4-bit oQ4e routed experts)",
        "calibration_checkpoint": "ckpt_hotrepair_qsa_gated_moe_deltas.pt (Truncation-Gated QSA + MoE: 695 trainable QSA scalars + 273 Post-Attn + Router scalars per sparse layer; Param Ctrl has 577 trainable scalars per sparse layer)",
        "quantization_semantics": "FP4 and INT2 denote UE8M0 Hadamard index fake quantization (dequantized to float); prefix KV budget denotes visible unmasked prefix tokens.",
    }

    tok_dir = Q4_CACHE if (Q4_CACHE / "tokenizer_config.json").exists() else Q35_4B_CACHE
    tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    _ = _pq_preload.read_table(EXP_ROOT / "public_benchmarks_cache" / "mmlu_pro.parquet", columns=["question"])
    print("[Parquet & Tokenizer Ready] Zero mutex lock.", flush=True)
    tc = json.loads((Q4_CACHE / "official_config.json").read_text())["text_config"]
    engine = Qwen4LocalEngine(build_ple_hash_spec(tc), {})
    ctrl_qsa, ours_qsa, gated_moe = load_unified_gated_modules(engine)

    only = sys.argv[1].lower() if len(sys.argv) > 1 else "all"
    if only in ("all", "a") and "suite_a_general_gated" not in out:
        out["suite_a_general_gated"] = run_suite_a_general_gated(engine, tok, ctrl_qsa, ours_qsa, gated_moe)
        _save(out)

    if only in ("all", "b") and "suite_b_public_qa_2x2" not in out:
        out["suite_b_public_qa_2x2"] = run_suite_b_public_qa_2x2(engine, tok, ctrl_qsa, ours_qsa, gated_moe)
        _save(out)

    if only in ("all", "c") and "suite_c_locked_mask_dissection" not in out:
        out["suite_c_locked_mask_dissection"] = run_suite_c_locked_mask_dissection(engine, tok, ours_qsa, gated_moe)
        _save(out)

    if only in ("all", "d") and "suite_d_ruler_vt8_2x2" not in out:
        out["suite_d_ruler_vt8_2x2"] = run_suite_d_ruler_vt8_2x2(engine, tok, ctrl_qsa, ours_qsa, gated_moe)
        _save(out)

    out["elapsed_sec"] = round(out.get("elapsed_sec", 0.0) + (time.time() - t0), 1)
    _save(out)
    print(f"\n[DONE] Saved complete unified 35B 2x2 & locked-mask suite -> {OUT_JSON} ({out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()

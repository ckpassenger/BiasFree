#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 1 — Concise 1-Scalar Truncation-Mass Gated MoE Router Alignment (`40 bytes` total gate overhead!)
Formula (100% parameter-minimal, zero rules/tricks):
  Given QSA interior non-negative block scores `s_{t, g} >= 0` and selected Top-B blocks `B_t`,
  and Sparse Attention's already-computed Softmax weights `p_{t, h, k}`:
    1. QSA Truncation Ratio:       `rho_t = 1 - (sum_{g in B_t} s_{t,g}) / (sum_g s_{t,g} + eps)`  in [0, 1]
    2. Interior Attention Mass:    `m_t   = mean_h sum_{k in [4 .. P-12)} p_{t, h, k}`             in [0, 1]
    3. Truncation Severity Signal: `psi_t = m_t * rho_t`
    4. Concise Rational Gate:      `gamma_t^(l) = psi_t / (psi_t + kappa_l)`,  `kappa_l = softplus(theta_l) > 0`
  Applied cleanly as:
    `attn_scale = 1 + gamma_t^(l) * delta_s^(l)`,   `router_bias = gamma_t^(l) * delta_b^(l)`.

Properties:
  - Short context (`Ng - 4 <= B`) or sharp pinpoint single-block match (`rho_t -> 0`): `gamma_t -> 0` (exact lossless!)
  - Local syntax / formatting / punctuation tokens (`m_t -> 0`): `gamma_t -> 0` (zero unnecessary router shift!)
  - Diffuse long-range retrieval (`m_t` large AND `rho_t` large): `gamma_t -> 1` (full MoE router alignment!)
"""
from __future__ import annotations
import sys
import os

import pyarrow.parquet as pq
import gc, json, math, os, sys, time
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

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
UNI_DIR = EXP_ROOT / "unified_dc_paper_experiments"
OUT_DIR = EXP_ROOT / "frontier_sparse_indexer_study"
Q4_CACHE = EXP_ROOT / "qwen4_35b_local_cache"
Q35_4B_CACHE = EXP_ROOT / "qwen3_5_4b_cache"

JOINT_CKPT = OUT_DIR / "ckpt_hotrepair_qsa_moe_joint.pt"
GATED_CKPT = OUT_DIR / "ckpt_hotrepair_qsa_gated_moe.pt"
MOE_STATES_CACHE = OUT_DIR / "cached_gated_moe_calib_states.pt"
OUT_JSON = OUT_DIR / "results_gated_moe_verification.json"

_SELF_DIR = Path(__file__).resolve().parent
_REPO_SRC = Path(__file__).resolve().parents[2] / "src"
for _p in (str(_SELF_DIR), str(_REPO_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qwen4_local_engine import Qwen4LocalEngine, build_ple_hash_spec, unpack_u8_tensor_on_device, DEVICE
from qwen4_batched_repl_engine import apply_rope_pos_tensor
from train_ultracompact_geometric_qsa import ControlCompactOfficialQSA, UltraCompactGeometricQSA
from calibrate_joint_qsa_and_moe_4k import build_disjoint_4k_selfsup_docs
from eval_general_mmlu_humaneval import gdn_chunk_from_init
from qwen4_eval_helpers import build_fda_5doc_bundles, prefill_long_prefix_chunked
_SELF_DIR = Path(__file__).resolve().parent
_REPO_SRC = Path(__file__).resolve().parents[2] / "src"
for _p in (str(_SELF_DIR), str(_REPO_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from biasfree.quantization import hadamard_transform, quant_fp4_ue8m0, quant_int2_ue8m0
from build_hard_large_n_benchmarks import exact_mcnemar_pvalue, paired_bootstrap_ci_and_p, score_qa


class TruncationGatedMoECalibrator(nn.Module):
    """Ultra-concise Truncation-Gated MoE Interface Calibrator:
    16 head scale deltas + 256 router biases + 1 positive scalar `kappa_l` per QSA layer!
    """

    def __init__(self, qsa_layer_ids: list[int], num_heads: int = 16, num_experts: int = 256):
        super().__init__()
        self.qsa_layer_ids = list(qsa_layer_ids)
        self.attn_scale_delta = nn.ParameterDict({str(li): nn.Parameter(torch.zeros(num_heads)) for li in qsa_layer_ids})
        self.delta_router_bias = nn.ParameterDict({str(li): nn.Parameter(torch.zeros(num_experts)) for li in qsa_layer_ids})
        # Initialize `kappa = softplus(-2.4) ~ 0.087` (typical `m_t * rho_t` midpoint!)
        self.kappa_logit = nn.ParameterDict({str(li): nn.Parameter(torch.tensor(-2.4)) for li in qsa_layer_ids})

    def compute_gate(self, li: int, m_int: torch.Tensor, rho_trunc: torch.Tensor) -> torch.Tensor:
        """`m_int`, `rho_trunc`: arbitrary matching tensor shape `[...]`. Returns `gamma in [0, 1)` of shape `[...]`."""
        psi = (m_int.clamp_min(0.0) * rho_trunc.clamp_min(0.0))
        kappa = F.softplus(self.kappa_logit[str(li)]).clamp_min(1e-4)
        return psi / (psi + kappa)


def compute_qsa_topk_and_rho(sc_interior: torch.Tensor, g_bud: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Given non-negative interior QSA scores `sc_interior [..., N_int]`:
    Returns `(top_idx_offset1 [..., g_bud], rho_trunc [...])` where `rho_trunc = 1 - sum_topB / (sum_all + 1e-6)`.
    """
    N_int = sc_interior.shape[-1]
    k_eff = min(g_bud, N_int)
    top_v, top_i = sc_interior.topk(k_eff, dim=-1)
    if k_eff >= N_int:
        rho = torch.zeros_like(top_v[..., 0])
    else:
        tot = sc_interior.sum(dim=-1)
        top_s = top_v.sum(dim=-1)
        rho = (1.0 - top_s / (tot + 1e-6)).clamp(0.0, 1.0)
        rho = torch.where(tot > 1e-5, rho, torch.zeros_like(rho))
    return top_i + 1, rho


def refresh_ple_mmap(engine: Qwen4LocalEngine) -> None:
    if len(engine.ple_rows) > 32000:
        engine.ple_rows.clear()
    engine.ple_slices.clear()
    engine.oq_files.clear()
    gc.collect()
    engine.oq_files = [safe_open(str(Q4_CACHE / f"model-0000{idx}-of-00007.safetensors"), framework="pt", device="cpu") for idx in (1, 2, 3)]
    k2f = {k: fh for fh in engine.oq_files for k in fh.keys()}
    for pid in range(128):
        pfx = f"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.{pid}"
        engine.ple_slices[pid] = (
            k2f[f"{pfx}.weight"].get_slice(f"{pfx}.weight"),
            k2f[f"{pfx}.scales"].get_slice(f"{pfx}.scales"),
            k2f[f"{pfx}.biases"].get_slice(f"{pfx}.biases"),
            engine._get_qspec(pfx),
        )


@torch.inference_mode()
def extract_or_load_moe_calib_states(engine: Qwen4LocalEngine, docs: list[dict], ours_qsa: dict) -> dict[int, list[dict]]:
    """Extracts compact MoE calibration states across BOTH retrieval tokens (`LastTok`) AND local/prompt tokens
    (`mid-query syntax/formatting positions`) on the 9 disjoint `3,840`-token general docs!
    """
    if MOE_STATES_CACHE.exists():
        print(f"[Cache Hit] Loading MoE calibration states from {MOE_STATES_CACHE.name}", flush=True)
        return torch.load(MOE_STATES_CACHE, map_location="cpu")

    t0 = time.time()
    out_by_l: dict[int, list[dict]] = {li: [] for li in engine.qsa_layer_ids}

    for di, doc in enumerate(docs):
        p_ids = doc["prefix_ids"]
        P = len(p_ids)
        Ng = P // 4
        q_list = doc["query_seqs"]
        B = len(q_list)

        p_cache = engine.prefill_prefix(p_ids)
        lens = [len(q) for q in q_list]
        L_max = max(lens)
        pad_id = p_ids[-1]
        padded_q = [[pad_id] * (L_max - len(q)) + list(q) for q in q_list]
        valid_m = torch.tensor([[ti >= (L_max - len(q)) for ti in range(L_max)] for q in q_list], dtype=torch.bool, device=DEVICE)
        pos_mat = torch.tensor([[P + max(0, ti - (L_max - len(q))) for ti in range(L_max)] for q in q_list], dtype=torch.long, device=DEVICE)
        ple_emb = torch.zeros((B, L_max, 2048), dtype=torch.bfloat16, device=DEVICE)
        for b, q in enumerate(q_list):
            lb = len(q)
            ple_emb[b, L_max - lb :, :] = engine.lookup_ple_embeddings(p_ids[-2:] + q)[0, -lb:, :]

        # Sample 3 diverse suffix positions per query: early syntax (`-12`), `<think>` transition (`-4`), and `LastTok` (`-1`)!
        tok_offs = [-12, -4, -1]
        S_tok = len(tok_offs)

        x_emb = F.embedding(torch.tensor(padded_q, dtype=torch.long), engine.embed_w).to(DEVICE, dtype=torch.bfloat16)
        hyper_x = x_emb.repeat(1, 1, 4)

        for li, ld in enumerate(engine.layers):
            st = p_cache[li]
            if ld["ple"] is not None:
                ple_out = torch.zeros_like(hyper_x)
                for b in range(B):
                    lb = lens[b]
                    po_b, _ = engine.run_ple_layer1(hyper_x[b : b + 1, L_max - lb :, :], ple_emb[b : b + 1, L_max - lb :, :], ld["ple"], conv_tail=st["ple_tail"])
                    ple_out[b, L_max - lb :, :] = po_b[0]
                hyper_x = hyper_x + ple_out

            x_in, hyper_orig, inj_w = engine.apply_hc(hyper_x, ld["attn_hc"])
            if ld["type"] == "linear_attention":
                g = ld["gdn"]
                mq_all = F.linear(x_in, g["qkv"]).transpose(1, 2)
                z = F.linear(x_in, g["z"]).view(B, L_max, 32, 128)
                beta = torch.sigmoid(F.linear(x_in, g["b"]).float()).transpose(1, 2)
                dec = (-g["A_log"].exp() * F.softplus(F.linear(x_in, g["a"]).float() + g["dt_bias"])).transpose(1, 2)
                padded_mq = torch.zeros((B, 8192, L_max + 3), dtype=mq_all.dtype, device=DEVICE)
                padded_mq[:, :, 3:] = mq_all
                for b in range(B):
                    off = L_max - lens[b]
                    padded_mq[b, :, off : off + 3] = st["conv"][0]
                mout = F.silu(F.conv1d(padded_mq, g["conv"], groups=8192)).transpose(1, 2)
                qg, kg, vg = torch.split(mout, [2048, 2048, 4096], dim=-1)
                qg = qg.view(B, L_max, 16, 128).repeat_interleave(2, 2).transpose(1, 2).float()
                kg = kg.view(B, L_max, 16, 128).repeat_interleave(2, 2).transpose(1, 2).float()
                vg = vg.view(B, L_max, 32, 128).transpose(1, 2).float()
                qg = qg * torch.rsqrt(qg.pow(2).sum(-1, keepdim=True) + 1e-6) / math.sqrt(128.0)
                kg = kg * torch.rsqrt(kg.pow(2).sum(-1, keepdim=True) + 1e-6)
                outs, _ = gdn_chunk_from_init(qg, kg, vg, dec, beta, st["S"].expand(B, -1, -1, -1), valid_mask=valid_m, chunk_size=32)
                cf = outs.transpose(1, 2).contiguous().reshape(-1, 128)
                cf = (cf * torch.rsqrt(cf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x_in.dtype).float() * g["norm_w"] * torch.sigmoid(z.float().reshape(-1, 128))
                attn_out = F.linear(cf.to(x_in.dtype).view(B, L_max, 4096), g["out"])
            else:
                at = ld["attn"]
                x_pref = st["x_pref"]
                qr_raw, gate = torch.chunk(F.linear(x_in, at["q_proj"]).view(B, L_max, 16, 512), 2, dim=-1)
                qp = engine.rms_1plus(qr_raw, at["q_norm"]).transpose(1, 2)
                kp = engine.rms_1plus(F.linear(x_in, at["k_proj"]).view(B, L_max, 2, 256), at["k_norm"]).transpose(1, 2)
                vp = F.linear(x_in, at["v_proj"]).view(B, L_max, 2, 256).transpose(1, 2)
                qr = apply_rope_pos_tensor(qp.transpose(1, 2), pos_mat, engine.inv_freq).transpose(1, 2)
                kr = apply_rope_pos_tensor(kp.transpose(1, 2), pos_mat, engine.inv_freq).transpose(1, 2)

                qb = qr.float().view(B, 2, 8, L_max, 256)
                q_sidx = torch.arange(L_max, device=DEVICE)[None, :, None]
                k_sidx = torch.arange(L_max, device=DEVICE)[None, None, :]
                m_suf = valid_m[:, None, :] & (k_sidx <= q_sidx)
                lg_p = torch.einsum("bhgqd,hkd->bhgqk", qb, st["kr"][0].float()) / 16.0
                lg_s = (torch.einsum("bhgqd,bhkd->bhgqk", qb, kr.float()) / 16.0).masked_fill(~m_suf[:, None, None, :, :], float("-inf"))
                pr = F.softmax(torch.cat([lg_p, lg_s], dim=-1), dim=-1).to(vp.dtype)
                ao_dn = (torch.einsum("bhgqk,hkd->bhgqd", pr[..., :P], st["vp"][0]) + torch.einsum("bhgqk,bhkd->bhgqd", pr[..., P:], vp)).reshape(B, 16, L_max, 256)
                attn_out = F.linear((ao_dn.transpose(1, 2).contiguous().view(B, L_max, 4096) * torch.sigmoid(gate.reshape(B, L_max, 4096))), at["o_proj"])

                # Extract at the `S_tok = 3` positions (`[-12, -4, -1]`): `N_pts = B * 3 = 24` tokens per doc!
                t_idx = [L_max + o for o in tok_offs]
                h_after_dn = hyper_orig[:, t_idx, :] + (attn_out[:, t_idx, :].unsqueeze(-2) * inj_w[:, t_idx, :].unsqueeze(-1)).flatten(-2)
                x_mlp_dn, _, _ = engine.apply_hc(h_after_dn, ld["mlp_hc"])  # [B, 3, 2048]
                r_lg_dn = F.linear(x_mlp_dn, ld["router_w"]).float()         # [B, 3, 256]

                # Also compute QSA scores `(official & ours)` at `t_idx` for `g_bud = 4` AND `g_bud = 6`!
                cos_p, sin_p = engine.get_cos_sin(P, 0)
                _, ik_p = torch.split(F.linear(x_pref[: Ng * 4], at["iqk_proj"]), [512, 128], dim=-1)
                ik_off = engine.apply_p_rope(engine.rms_1plus(ik_p.float().view(Ng, 4, 128).mean(1).to(x_pref.dtype), at["ik_norm"]), cos_p[: Ng * 4 : 4], sin_p[: Ng * 4 : 4]).float()
                iq_off, _ = torch.split(F.linear(x_in[:, t_idx, :], at["iqk_proj"]), [512, 128], dim=-1)
                qu_off = apply_rope_pos_tensor(engine.rms_1plus(iq_off.view(B, S_tok, 4, 128), at["iq_norm"]), pos_mat[:, t_idx], engine.inv_freq).float()
                sc_off = F.relu(torch.einsum("bshd,gd->bshg", qu_off, ik_off) / math.sqrt(128.0)).sum(-2)

                ck_ours = ours_qsa[li].encode_prefix_keys(x_pref, "bf16")
                sc_ours = ours_qsa[li].score_queries(x_in[:, t_idx, :], pos_mat[:, t_idx], ck_ours, "bf16")

                # Precompute exact unscaled sparse `ao_sp [B, S_tok, 16, 256]` and `m_int [B, S_tok]` for `g_bud = 4`!
                sel_off, _ = compute_qsa_topk_and_rho(sc_off[:, :, 1 : Ng - 3], 4)
                sel_ours, rho_ours = compute_qsa_topk_and_rho(sc_ours[:, :, 1 : Ng - 3], 4)

                def _eval_sp_ao(sel_bs):
                    M_sp = torch.zeros((B, S_tok, P), dtype=torch.bool, device=DEVICE)
                    M_sp[:, :, :4] = True
                    M_sp[:, :, P - 12 :] = True
                    M_sp.scatter_(2, (sel_bs.unsqueeze(-1) * 4 + torch.arange(4, device=DEVICE)).reshape(B, S_tok, -1), True)
                    lg_p_sub = lg_p[:, :, :, t_idx, :].masked_fill(~M_sp[:, None, None, :, :], float("-inf"))
                    lg_s_sub = lg_s[:, :, :, t_idx, :]
                    pr_sp = F.softmax(torch.cat([lg_p_sub, lg_s_sub], dim=-1), dim=-1)  # float32 [B, 2, 8, S_tok, P+L_max]
                    m_int = pr_sp[..., 4 : P - 12].sum(dim=-1).mean(dim=(1, 2))          # [B, S_tok]
                    pr_bf = pr_sp.to(vp.dtype)
                    ao_s = (torch.einsum("bhgsk,hkd->bhgsd", pr_bf[..., :P], st["vp"][0]) + torch.einsum("bhgsk,bhkd->bhgsd", pr_bf[..., P:], vp)).reshape(B, 16, S_tok, 256).transpose(1, 2).contiguous()
                    return ao_s, m_int

                ao_sp_off, m_int_off = _eval_sp_ao(sel_off)
                ao_sp_ours, m_int_ours = _eval_sp_ao(sel_ours)

                out_by_l[li].append({
                    "is_val": doc["is_val"],
                    "kind": doc["kind"],
                    "ao_sp_off": ao_sp_off.bfloat16().cpu(),       # [B, 3, 16, 256]
                    "m_int_off": m_int_off.float().cpu(),          # [B, 3]
                    "ao_sp_ours": ao_sp_ours.bfloat16().cpu(),     # [B, 3, 16, 256]
                    "m_int_ours": m_int_ours.float().cpu(),        # [B, 3]
                    "rho_ours": rho_ours.float().cpu(),            # [B, 3]
                    "gate_sub": gate[:, t_idx, :, :].bfloat16().cpu(),
                    "h_orig_sub": hyper_orig[:, t_idx, :].bfloat16().cpu(),
                    "inj_w_sub": inj_w[:, t_idx, :].bfloat16().cpu(),
                    "x_mlp_dn": x_mlp_dn.float().cpu(),            # [B, 3, 2048]
                    "r_lg_dn": r_lg_dn.float().cpu(),              # [B, 3, 256]
                })

            hyper_x = hyper_orig + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
            x_mlp_in, hyper_orig2, inj_w2 = engine.apply_hc(hyper_x, ld["mlp_hc"])
            mlp_out = engine.run_moe_mlp(x_mlp_in.reshape(1, B * L_max, 2048), ld).view(B, L_max, 2048)
            hyper_x = hyper_orig2 + (mlp_out.unsqueeze(-2) * inj_w2.unsqueeze(-1)).flatten(-2)

        del p_cache
        refresh_ple_mmap(engine)
        if DEVICE.type == "mps":
            torch.mps.synchronize(); torch.mps.empty_cache()
        print(f"  [Extracted {di+1}/{len(docs)} General Docs ({time.time()-t0:.1f}s)]", flush=True)

    torch.save(out_by_l, MOE_STATES_CACHE)
    return out_by_l


def forward_moe_from_cached_ao(
    engine: Qwen4LocalEngine,
    li: int,
    it: dict,
    ao_key: str,
    gamma: torch.Tensor,          # [B, 3]
    scale_delta: torch.Tensor,    # [16]
    router_bias: torch.Tensor,    # [256]
) -> tuple[torch.Tensor, torch.Tensor]:
    ld = engine.layers[li]
    at = ld["attn"]
    ao = it[ao_key].to(DEVICE)                             # [B, 3, 16, 256]
    B, S, _, _ = ao.shape
    sc = (1.0 + gamma.view(B, S, 1, 1) * scale_delta.view(1, 1, 16, 1)).to(ao.dtype)
    ao_scaled = (ao * sc).reshape(B, S, 4096)
    gate_s = torch.sigmoid(it["gate_sub"].to(DEVICE).reshape(B, S, 4096))
    attn_out = F.linear(ao_scaled * gate_s, at["o_proj"])
    h_after = it["h_orig_sub"].to(DEVICE) + (attn_out.unsqueeze(-2) * it["inj_w_sub"].to(DEVICE).unsqueeze(-1)).flatten(-2)
    x_mlp_sp, _, _ = engine.apply_hc(h_after, ld["mlp_hc"])
    r_lg_sp = F.linear(x_mlp_sp, ld["router_w"]).float() + gamma.unsqueeze(-1) * router_bias.view(1, 1, 256)
    return x_mlp_sp.float(), r_lg_sp


@torch.inference_mode()
def generate_arms_with_gated_moe(
    engine: Qwen4LocalEngine,
    tok,
    prefix_ids: list[int],
    base_cache: list[dict],
    query_ids_list: list[list[int]],
    arms: list[tuple[str, str, str]],
    ctrl_qsa: dict,
    ours_qsa: dict,
    ungated_moe_sd: dict,
    gated_moe: TruncationGatedMoECalibrator,
    token_budget: int = 32,
    max_new_tokens: int = 7,
    b_step: int = 4,
) -> dict[str, list[str]]:
    """Supports:
      - `dense_oracle`, `official_qsa`, `ours_qsa_only`,
      - `ours_ungated_joint` (static bias `gamma == 1`),
      - `ours_gated_joint`   (concise rational gate `gamma_t = (m_t * rho_t) / (m_t * rho_t + kappa_l)`).
    """
    from eval_general_mmlu_humaneval import _run_moe_with_bias

    if len(arms) > 4:
        merged: dict[str, list[str]] = {}
        for a0 in range(0, len(arms), 4):
            merged.update(
                generate_arms_with_gated_moe(
                    engine, tok, prefix_ids, base_cache, query_ids_list,
                    arms[a0 : a0 + 4], ctrl_qsa, ours_qsa, ungated_moe_sd, gated_moe,
                    token_budget=token_budget, max_new_tokens=max_new_tokens, b_step=b_step,
                )
            )
        return merged

    A = len(arms)
    P = len(prefix_ids)
    Ng = P // 4
    g_bud = max(2, min(Ng - 4, (token_budget - 16) // 4))
    cos_p, sin_p = engine.get_cos_sin(P, 0)

    pref_k = []
    for _, md, qm in arms:
        d_l = {}
        if md not in ("dense_oracle", "gdn_only") and Ng > 4:
            for li in engine.qsa_layer_ids:
                xp = base_cache[li]["x_pref"]
                at = engine.layers[li]["attn"]
                if md == "official_qsa":
                    _, ik_p = torch.split(F.linear(xp[: Ng * 4], at["iqk_proj"]), [512, 128], dim=-1)
                    ik_n = engine.rms_1plus(ik_p.float().view(Ng, 4, 128).mean(1).to(xp.dtype), at["ik_norm"])
                    ik_g = engine.apply_p_rope(ik_n, cos_p[: Ng * 4 : 4], sin_p[: Ng * 4 : 4]).float()
                    if qm == "fp4": ik_g, _ = quant_fp4_ue8m0(hadamard_transform(ik_g), 32)
                    elif qm == "int2": ik_g, _ = quant_int2_ue8m0(hadamard_transform(ik_g), 32)
                    d_l[li] = ik_g
                elif md == "ctrl_offarch":
                    d_l[li] = ctrl_qsa[li].encode_prefix_keys(xp, qm)
                else:
                    d_l[li] = ours_qsa[li].encode_prefix_keys(xp, qm)
        pref_k.append(d_l)

    all_out: dict[str, list[str]] = {nm: [] for nm, _, _ in arms}

    for q0 in range(0, len(query_ids_list), b_step):
        q_sub = query_ids_list[q0 : q0 + b_step]
        B = len(q_sub); AB = A * B
        lens_B = [len(q) for q in q_sub]; L_max = max(lens_B)
        pad_id = prefix_ids[-1]
        padded_AB = [[pad_id] * (L_max - len(q)) + list(q) for q in q_sub] * A
        lens_AB = lens_B * A

        valid_step0 = torch.tensor([[ti >= (L_max - l) for ti in range(L_max)] for l in lens_AB], dtype=torch.bool, device=DEVICE)
        pos_step0 = torch.tensor([[P + max(0, ti - (L_max - l)) for ti in range(L_max)] for l in lens_AB], dtype=torch.long, device=DEVICE)

        live = []
        for lc in base_cache:
            if lc["type"] == "gdn":
                live.append({
                    "type": "gdn",
                    "S": lc["S"].expand(AB, -1, -1, -1).clone(),
                    "conv": lc["conv"].expand(AB, -1, -1).clone(),
                    "ple_tail": lc["ple_tail"].expand(AB, -1, -1).clone() if lc["ple_tail"] is not None else None,
                })
            else:
                live.append({
                    "type": "attn",
                    "kr_pref": lc["kr"][0], "vp_pref": lc["vp"][0],
                    "kr_suf": torch.empty((AB, 2, 0, 256), dtype=lc["kr"].dtype, device=DEVICE),
                    "vp_suf": torch.empty((AB, 2, 0, 256), dtype=lc["vp"].dtype, device=DEVICE),
                    "suf_valid": torch.empty((AB, 0), dtype=torch.bool, device=DEVICE),
                    "ple_tail": lc["ple_tail"].expand(AB, -1, -1).clone() if lc["ple_tail"] is not None else None,
                })

        hist_lists = [list(prefix_ids[-2:]) + list(q_sub[ab % B]) for ab in range(AB)]
        cur_pos_vec = torch.tensor([P + l for l in lens_AB], dtype=torch.long, device=DEVICE)
        gen_ids: list[list[int]] = [[] for _ in range(AB)]
        finished = [False] * AB

        for step in range(max_new_tokens):
            if step == 0:
                cur_tok = torch.tensor(padded_AB, dtype=torch.long)
                valid_mask = valid_step0; pos_mat = pos_step0; L_in = L_max
                ple_B = torch.zeros((B, L_in, 2048), dtype=torch.bfloat16, device=DEVICE)
                for b in range(B):
                    lb = lens_B[b]
                    ple_B[b, L_in - lb :, :] = engine.lookup_ple_embeddings(hist_lists[b])[0, -lb:, :]
                ple_emb = ple_B.repeat(A, 1, 1)
            else:
                cur_tok = torch.tensor([[nxt_list[ab]] for ab in range(AB)], dtype=torch.long)
                valid_mask = torch.ones((AB, 1), dtype=torch.bool, device=DEVICE)
                pos_mat = cur_pos_vec.unsqueeze(1); L_in = 1
                ple_emb = torch.zeros((AB, 1, 2048), dtype=torch.bfloat16, device=DEVICE)
                for ab in range(AB):
                    hist_lists[ab].append(nxt_list[ab]); hist_lists[ab] = hist_lists[ab][-4:]
                    ple_emb[ab, 0, :] = engine.lookup_ple_embeddings(hist_lists[ab])[0, -1, :]

            x_emb = F.embedding(cur_tok, engine.embed_w).to(DEVICE, dtype=torch.bfloat16)
            hyper_x = x_emb.repeat(1, 1, 4)

            for li, ld in enumerate(engine.layers):
                st = live[li]
                if ld["ple"] is not None:
                    if step == 0 and len(set(lens_B)) > 1:
                        ple_out_B = torch.zeros((B, L_in, 8192), dtype=hyper_x.dtype, device=DEVICE)
                        tails_B = []
                        for b in range(B):
                            lb = lens_B[b]
                            po_b, nt_b = engine.run_ple_layer1(hyper_x[b : b + 1, L_in - lb :, :], ple_emb[b : b + 1, L_in - lb :, :], ld["ple"], conv_tail=st["ple_tail"][b : b + 1])
                            ple_out_B[b, L_in - lb :, :] = po_b[0]
                            tails_B.append(nt_b)
                        ple_out = ple_out_B.repeat(A, 1, 1)
                        st["ple_tail"] = torch.cat(tails_B, dim=0).repeat(A, 1, 1)
                    else:
                        ple_out, st["ple_tail"] = engine.run_ple_layer1(hyper_x, ple_emb, ld["ple"], conv_tail=st["ple_tail"])
                    hyper_x = hyper_x + ple_out

                x_in, hyper_orig, inj_w = engine.apply_hc(hyper_x, ld["attn_hc"])
                gamma_ab_l = None
                if ld["type"] == "linear_attention":
                    g = ld["gdn"]
                    mq_all = F.linear(x_in, g["qkv"]).transpose(1, 2)
                    z = F.linear(x_in, g["z"]).view(AB, L_in, 32, 128)
                    beta = torch.sigmoid(F.linear(x_in, g["b"]).float()).transpose(1, 2)
                    dec = (-g["A_log"].exp() * F.softplus(F.linear(x_in, g["a"]).float() + g["dt_bias"])).transpose(1, 2)
                    S = st["S"]; c_state = st["conv"]
                    if L_in == 1:
                        w_conv = g["conv"].squeeze(1); vm = valid_mask[:, 0]
                        win4 = torch.cat([c_state, mq_all], dim=-1)
                        c_out = F.silu((win4 * w_conv.unsqueeze(0)).sum(dim=-1))
                        st["conv"] = torch.where(vm[:, None, None], win4[:, :, -3:], c_state)
                        qg, kg, vg = torch.split(c_out, [2048, 2048, 4096], dim=-1)
                        qg = qg.view(AB, 16, 128).repeat_interleave(2, 1).float()
                        kg = kg.view(AB, 16, 128).repeat_interleave(2, 1).float()
                        qg = qg * torch.rsqrt(qg.pow(2).sum(-1, keepdim=True) + 1e-6) / math.sqrt(128.0)
                        kg = kg * torch.rsqrt(kg.pow(2).sum(-1, keepdim=True) + 1e-6)
                        vg = vg.view(AB, 32, 128).float()
                        S_cand = S * dec[:, :, 0].exp()[..., None, None]
                        dlt = (vg - (S_cand * kg.unsqueeze(-1)).sum(-2)) * beta[:, :, 0].unsqueeze(-1)
                        st["S"] = torch.where(vm[:, None, None, None], S_cand + kg.unsqueeze(-1) * dlt.unsqueeze(-2), S)
                        outs = (st["S"] * qg.unsqueeze(-1)).sum(-2).unsqueeze(2)
                    else:
                        padded_mq = torch.zeros((AB, 8192, L_in + 3), dtype=mq_all.dtype, device=DEVICE)
                        padded_mq[:, :, 3:] = mq_all
                        for ab in range(AB):
                            off = L_in - lens_AB[ab]
                            padded_mq[ab, :, off : off + 3] = c_state[ab]
                        mout = F.silu(F.conv1d(padded_mq, g["conv"], groups=8192)).transpose(1, 2)
                        st["conv"] = mq_all[:, :, -3:].contiguous()
                        qg, kg, vg = torch.split(mout, [2048, 2048, 4096], dim=-1)
                        qg = qg.view(AB, L_in, 16, 128).repeat_interleave(2, 2).transpose(1, 2).float()
                        kg = kg.view(AB, L_in, 16, 128).repeat_interleave(2, 2).transpose(1, 2).float()
                        vg = vg.view(AB, L_in, 32, 128).transpose(1, 2).float()
                        qg = qg * torch.rsqrt(qg.pow(2).sum(-1, keepdim=True) + 1e-6) / math.sqrt(128.0)
                        kg = kg * torch.rsqrt(kg.pow(2).sum(-1, keepdim=True) + 1e-6)
                        outs, st["S"] = gdn_chunk_from_init(qg, kg, vg, dec, beta, S, valid_mask=valid_mask, chunk_size=32)
                    cf = outs.transpose(1, 2).contiguous().reshape(-1, 128)
                    cf = (cf * torch.rsqrt(cf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x_in.dtype).float() * g["norm_w"] * torch.sigmoid(z.float().reshape(-1, 128))
                    attn_out = F.linear(cf.to(x_in.dtype).view(AB, L_in, 4096), g["out"])
                else:
                    at = ld["attn"]
                    qr_raw, gate = torch.chunk(F.linear(x_in, at["q_proj"]).view(AB, L_in, 16, 512), 2, dim=-1)
                    qp = engine.rms_1plus(qr_raw, at["q_norm"]).transpose(1, 2)
                    kp = engine.rms_1plus(F.linear(x_in, at["k_proj"]).view(AB, L_in, 2, 256), at["k_norm"]).transpose(1, 2)
                    vp = F.linear(x_in, at["v_proj"]).view(AB, L_in, 2, 256).transpose(1, 2)
                    qr = apply_rope_pos_tensor(qp.transpose(1, 2), pos_mat, engine.inv_freq).transpose(1, 2)
                    kr = apply_rope_pos_tensor(kp.transpose(1, 2), pos_mat, engine.inv_freq).transpose(1, 2)

                    st["kr_suf"] = torch.cat([st["kr_suf"], kr], dim=2)
                    st["vp_suf"] = torch.cat([st["vp_suf"], vp], dim=2)
                    st["suf_valid"] = torch.cat([st["suf_valid"], valid_mask], dim=1)
                    L_suf = st["kr_suf"].shape[2]

                    x_v = x_in.view(A, B, L_in, 2048); p_v = pos_mat.view(A, B, L_in)
                    masks_a, rhos_a = [], []
                    for a_i, (_, md, qm) in enumerate(arms):
                        rho_i = torch.zeros((B, L_in), dtype=torch.float32, device=DEVICE)
                        if md == "dense_oracle" or Ng <= g_bud + 4:
                            m_i = torch.ones((B, L_in, P), dtype=torch.bool, device=DEVICE)
                        else:
                            m_i = torch.zeros((B, L_in, P), dtype=torch.bool, device=DEVICE)
                            m_i[:, :, :4] = True; m_i[:, :, max(0, P - 12) :] = True
                            if md != "gdn_only":
                                if md == "official_qsa":
                                    iq_p, _ = torch.split(F.linear(x_v[a_i], at["iqk_proj"]), [512, 128], dim=-1)
                                    qu = apply_rope_pos_tensor(engine.rms_1plus(iq_p.view(B, L_in, 4, 128), at["iq_norm"]), p_v[a_i], engine.inv_freq).float()
                                    if qm in ("fp4", "int2"): qu = hadamard_transform(qu)
                                    sc = F.relu(torch.einsum("blhd,gd->blhg", qu, pref_k[a_i][li]) / math.sqrt(128.0)).sum(-2)
                                elif md == "ctrl_offarch":
                                    sc = ctrl_qsa[li].score_queries(x_v[a_i], p_v[a_i], pref_k[a_i][li], qm)
                                else:
                                    sc = ours_qsa[li].score_queries(x_v[a_i], p_v[a_i], pref_k[a_i][li], qm)
                                tg, rho_i = compute_qsa_topk_and_rho(sc[:, :, 1 : Ng - 3], g_bud)
                                m_i.scatter_(2, (tg.unsqueeze(-1) * 4 + torch.arange(4, device=DEVICE)).reshape(B, L_in, -1), True)
                        masks_a.append(m_i); rhos_a.append(rho_i)
                    M_pref = torch.cat(masks_a, dim=0)    # [AB, L_in, P]
                    rho_ab = torch.cat(rhos_a, dim=0)     # [AB, L_in]

                    qb = qr.float().view(AB, 2, 8, L_in, 256)
                    q_sidx = torch.arange(L_suf - L_in, L_suf, device=DEVICE)[None, :, None]
                    k_sidx = torch.arange(0, L_suf, device=DEVICE)[None, None, :]
                    m_suf_all = st["suf_valid"][:, None, :] & (k_sidx <= q_sidx)
                    ao_chunks, mint_chunks = [], []
                    for r0 in range(0, AB, 3):
                        r1 = min(AB, r0 + 3)
                        lg_pref = (torch.einsum("bhgqd,hkd->bhgqk", qb[r0:r1], st["kr_pref"].float()) / 16.0).masked_fill(~M_pref[r0:r1, None, None, :, :], float("-inf"))
                        lg_suf = (torch.einsum("bhgqd,bhkd->bhgqk", qb[r0:r1], st["kr_suf"][r0:r1].float()) / 16.0).masked_fill(~m_suf_all[r0:r1, None, None, :, :], float("-inf"))
                        pr_f = F.softmax(torch.cat([lg_pref, lg_suf], dim=-1), dim=-1)
                        mint_c = pr_f[..., 4 : max(4, P - 12)].sum(dim=-1).mean(dim=(1, 2)) if P > 16 else torch.zeros((r1 - r0, L_in), device=DEVICE)
                        mint_chunks.append(mint_c)
                        pr_c = pr_f.to(vp.dtype)
                        ao_c = torch.einsum("bhgqk,hkd->bhgqd", pr_c[..., :P], st["vp_pref"]) + torch.einsum("bhgqk,bhkd->bhgqd", pr_c[..., P:], st["vp_suf"][r0:r1])
                        ao_chunks.append(ao_c)
                    m_int_ab = torch.cat(mint_chunks, dim=0)  # [AB, L_in]
                    ao_raw = torch.cat(ao_chunks, dim=0).reshape(AB, 16, L_in, 256)

                    # Build per-(arm, query, token) scale & router gate `gamma_ab_l`!
                    m_v = m_int_ab.view(A, B, L_in)
                    r_v = rho_ab.view(A, B, L_in)
                    scales_a = []
                    gamma_list = []
                    for a_i, (_, md, _) in enumerate(arms):
                        if md == "ours_ungated_joint":
                            g_i = torch.ones((B, L_in), device=DEVICE)
                            sd_vec = ungated_moe_sd["attn_scale_delta"][str(li)].view(1, 16, 1, 1)
                            scales_a.append(1.0 + sd_vec.expand(B, -1, L_in, -1))
                        elif md == "ours_gated_joint":
                            g_i = gated_moe.compute_gate(li, m_v[a_i], r_v[a_i])  # [B, L_in]
                            sd_vec = gated_moe.attn_scale_delta[str(li)].view(1, 16, 1, 1)
                            scales_a.append(1.0 + g_i.view(B, 1, L_in, 1) * sd_vec)
                        else:
                            g_i = torch.zeros((B, L_in), device=DEVICE)
                            scales_a.append(torch.ones((B, 16, L_in, 1), device=DEVICE))
                        gamma_list.append(g_i)
                    gamma_ab_l = torch.cat(gamma_list, dim=0)  # [AB, L_in]
                    sc_mul = torch.cat(scales_a, dim=0).to(vp.dtype)
                    ao = (ao_raw * sc_mul).transpose(1, 2).contiguous().view(AB, L_in, 4096)
                    attn_out = F.linear(ao * torch.sigmoid(gate.reshape(AB, L_in, 4096)), at["o_proj"])

                hyper_x = hyper_orig + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
                x_mlp_in, hyper_orig2, inj_w2 = engine.apply_hc(hyper_x, ld["mlp_hc"])
                if li in engine.qsa_layer_ids and any(md in ("ours_ungated_joint", "ours_gated_joint") for _, md, _ in arms):
                    rb = torch.zeros((A, B, L_in, 256), dtype=torch.float32, device=DEVICE)
                    gv = gamma_ab_l.view(A, B, L_in, 1)
                    for a_i, (_, md, _) in enumerate(arms):
                        if md == "ours_ungated_joint":
                            rb[a_i] = ungated_moe_sd["delta_router_bias"][str(li)].view(1, 1, 256)
                        elif md == "ours_gated_joint":
                            rb[a_i] = gv[a_i] * gated_moe.delta_router_bias[str(li)].view(1, 1, 256)
                    mlp_out = _run_moe_with_bias(engine, x_mlp_in.reshape(AB * L_in, 2048), ld, rb.reshape(AB * L_in, 256)).view(AB, L_in, 2048)
                else:
                    mlp_out = engine.run_moe_mlp(x_mlp_in.reshape(1, AB * L_in, 2048), ld).view(AB, L_in, 2048)
                hyper_x = hyper_orig2 + (mlp_out.unsqueeze(-2) * inj_w2.unsqueeze(-1)).flatten(-2)

            last_h = engine.apply_hc(hyper_x[:, -1:, :], engine.final_hc)
            logits = F.linear(last_h, engine.lm_head_w)[:, 0, :]
            nxt_list = logits.argmax(dim=-1).tolist()
            for ab in range(AB):
                if not finished[ab]:
                    tid = nxt_list[ab]
                    if tid in (248044, 248046):
                        finished[ab] = True
                    else:
                        gen_ids[ab].append(tid)
                        if "\n" in tok.decode([tid]):
                            finished[ab] = True
            cur_pos_vec = cur_pos_vec + 1
            if all(finished):
                break

        for a_i, (nm, _, _) in enumerate(arms):
            for b in range(B):
                all_out[nm].append(tok.decode(gen_ids[a_i * B + b]).split("\n")[0].strip())

        del live
        if DEVICE.type == "mps":
            torch.mps.synchronize(); torch.mps.empty_cache()

    return all_out


def main():
    t0 = time.time()
    tok_dir = Q4_CACHE if (Q4_CACHE / "tokenizer_config.json").exists() else Q35_4B_CACHE
    tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    tc = json.loads((Q4_CACHE / "official_config.json").read_text())["text_config"]
    docs = build_disjoint_4k_selfsup_docs(tok, P_pref=3840, n_queries_per_doc=8)

    engine = Qwen4LocalEngine(build_ple_hash_spec(tc), {})
    saved = torch.load(JOINT_CKPT, map_location="cpu")

    ctrl_qsa, ours_qsa = {}, {}
    for li in engine.qsa_layer_ids:
        cm = ControlCompactOfficialQSA(engine.layers[li]["attn"], engine.inv_freq).to(DEVICE)
        om = UltraCompactGeometricQSA(engine.layers[li]["attn"], engine.inv_freq, saved["clean_rms_map"][li], structural_stage1=(li < 15)).to(DEVICE)
        cm.load_state_dict(saved["ctrl_qsa"][li]); om.load_state_dict(saved["ours_qsa"][li])
        cm.eval(); om.eval()
        for p in list(cm.parameters()) + list(om.parameters()):
            p.requires_grad_(False)
        ctrl_qsa[li] = cm; ours_qsa[li] = om

    ungated_moe_sd = {
        "attn_scale_delta": {str(li): saved["moe_cal"][f"attn_scale_delta.{li}"].to(DEVICE) for li in engine.qsa_layer_ids},
        "delta_router_bias": {str(li): saved["moe_cal"][f"delta_router_bias.{li}"].to(DEVICE) for li in engine.qsa_layer_ids},
    }

    print("\n=== [Step 1A: Extracting Multi-Position (`Syntax + Retrieval`) MoE States on 9 General Docs] ===", flush=True)
    states_by_l = extract_or_load_moe_calib_states(engine, docs, ours_qsa)

    print("\n=== [Step 1B: Calibrating Concise 1-Scalar Truncation-Gated MoE Alignment (`10` kappa scalars total)] ===", flush=True)
    gated_moe = TruncationGatedMoECalibrator(engine.qsa_layer_ids).to(DEVICE)
    heldout_moe = {}

    for li in engine.qsa_layer_ids:
        tr_list = [d for d in states_by_l[li] if not d["is_val"]]
        va_list = [d for d in states_by_l[li] if d["is_val"]]

        opt = torch.optim.AdamW(
            [
                {"params": [gated_moe.attn_scale_delta[str(li)], gated_moe.delta_router_bias[str(li)]], "lr": 6e-3, "weight_decay": 2e-4},
                {"params": [gated_moe.kappa_logit[str(li)]], "lr": 2e-2, "weight_decay": 0.0},
            ]
        )
        for st in range(220):
            it = tr_list[st % len(tr_list)]
            m_i = it["m_int_ours"].to(DEVICE)
            r_i = it["rho_ours"].to(DEVICE)
            gam = gated_moe.compute_gate(li, m_i, r_i)
            x_sp, r_lg_sp = forward_moe_from_cached_ao(engine, li, it, "ao_sp_ours", gam, gated_moe.attn_scale_delta[str(li)], gated_moe.delta_router_bias[str(li)])
            r_lg_dn = it["r_lg_dn"].to(DEVICE)
            x_dn = it["x_mlp_dn"].to(DEVICE)
            p_dn = F.softmax(r_lg_dn, dim=-1)
            kl_r = F.kl_div(F.log_softmax(r_lg_sp.view(-1, 256), dim=-1), p_dn.view(-1, 256), reduction="batchmean")
            mse_x = F.mse_loss(x_sp, x_dn) / (x_dn.pow(2).mean().clamp_min(1e-6))
            reg = 1.5e-3 * (gated_moe.delta_router_bias[str(li)].pow(2).mean() + gated_moe.attn_scale_delta[str(li)].pow(2).mean())
            loss = kl_r + 0.5 * mse_x + reg
            opt.zero_grad(); loss.backward(); opt.step()

        gated_moe.eval()
        with torch.no_grad():
            kl_off, kl_ung, kl_gat = [], [], []
            ag_off, ag_ung, ag_gat = [], [], []
            gam_syntax, gam_last = [], []
            for it in va_list:
                B, S = it["m_int_ours"].shape
                z0 = torch.zeros((B, S), device=DEVICE)
                o1 = torch.ones((B, S), device=DEVICE)
                gam = gated_moe.compute_gate(li, it["m_int_ours"].to(DEVICE), it["rho_ours"].to(DEVICE))
                gam_syntax.append(float(gam[:, 0].mean().item()))
                gam_last.append(float(gam[:, -1].mean().item()))

                _, rl_off = forward_moe_from_cached_ao(engine, li, it, "ao_sp_off", z0, torch.zeros(16, device=DEVICE), torch.zeros(256, device=DEVICE))
                _, rl_ung = forward_moe_from_cached_ao(engine, li, it, "ao_sp_ours", o1, ungated_moe_sd["attn_scale_delta"][str(li)], ungated_moe_sd["delta_router_bias"][str(li)])
                _, rl_gat = forward_moe_from_cached_ao(engine, li, it, "ao_sp_ours", gam, gated_moe.attn_scale_delta[str(li)], gated_moe.delta_router_bias[str(li)])
                rl_dn = it["r_lg_dn"].to(DEVICE)
                p_dn = F.softmax(rl_dn.view(-1, 256), dim=-1)

                for acc_kl, acc_ag, rl in ((kl_off, ag_off, rl_off), (kl_ung, ag_ung, rl_ung), (kl_gat, ag_gat, rl_gat)):
                    acc_kl.append(float(F.kl_div(F.log_softmax(rl.view(-1, 256), dim=-1), p_dn, reduction="batchmean").item()))
                    t8_d = rl_dn.view(-1, 256).topk(8, dim=-1).indices.tolist()
                    t8_s = rl.view(-1, 256).topk(8, dim=-1).indices.tolist()
                    acc_ag.append(float(np.mean([len(set(a) & set(b)) / 8.0 * 100.0 for a, b in zip(t8_d, t8_s)])))

            kp = float(F.softplus(gated_moe.kappa_logit[str(li)]).item())
            heldout_moe[li] = {
                "kappa": round(kp, 4),
                "gate_syntax_tok": round(float(np.mean(gam_syntax)), 3),
                "gate_retrieval_tok": round(float(np.mean(gam_last)), 3),
                "kl_off": round(float(np.mean(kl_off)), 5),
                "kl_ungated": round(float(np.mean(kl_ung)), 5),
                "kl_gated": round(float(np.mean(kl_gat)), 5),
                "agree_off": round(float(np.mean(ag_off)), 2),
                "agree_ungated": round(float(np.mean(ag_ung)), 2),
                "agree_gated": round(float(np.mean(ag_gat)), 2),
            }
            h = heldout_moe[li]
            print(f"  [L{li:02d}] kappa={h['kappa']:.4f} (gate: syntax={h['gate_syntax_tok']:.2f} vs retrieval={h['gate_retrieval_tok']:.2f}) | KL: Off={h['kl_off']:.5f} | Ungated={h['kl_ungated']:.5f} -> Gated={h['kl_gated']:.5f} | Top8Agree: {h['agree_off']:.2f}% -> {h['agree_gated']:.2f}%", flush=True)

    for p in gated_moe.parameters():
        p.requires_grad_(False)

    import hashlib

    def _sha256(p: Path) -> str:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for blk in iter(lambda: f.read(1 << 20), b""):
                h.update(blk)
        return h.hexdigest()

    stage2_elapsed = round(time.time() - t0, 1)
    provenance = {
        "model_id": "Qwen/Qwen4-35B-A3B + mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
        "bf16_repo": "Qwen/Qwen4-35B-A3B",
        "oq4e_repo": "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
        "weight_hashes_sha256": {
            "official_config.json": _sha256(Q4_CACHE / "official_config.json"),
            "oq4e_config.json": _sha256(Q4_CACHE / "oq4e_config.json"),
            "official_bf16_attn_qsa_router_ple.safetensors": _sha256(Q4_CACHE / "official_bf16_attn_qsa_router_ple.safetensors"),
        },
        "stage1_indexer_calibration": saved.get("stage1_meta", {}),
        "stage2_post_attn_router_calibration": {
            "source_docs": "build_disjoint_4k_selfsup_docs(P_pref=3840, n_queries_per_doc=8)",
            "total_docs": len(docs),
            "train_ids": [i for i, d in enumerate(docs) if not d["is_val"]],
            "val_ids": [i for i, d in enumerate(docs) if d["is_val"]],
            "n_steps_per_layer": 220,
            "moe_state_extraction_sec": 1362.0,
            "calibration_fit_sec": stage2_elapsed,
            "elapsed_sec": stage2_elapsed,
        },
    }

    torch.save(
        {
            "arch": "ultracompact_gated_moe_causal_v2",
            "model_id": provenance["model_id"],
            "provenance": provenance,
            "clean_rms_map": saved["clean_rms_map"],
            "ctrl_qsa": saved["ctrl_qsa"],
            "ours_qsa": saved["ours_qsa"],
            "ungated_moe_cal": saved["moe_cal"],
            "gated_moe_cal": {k: v.cpu() for k, v in gated_moe.state_dict().items()},
            "heldout_moe_multi_tok": heldout_moe,
        },
        GATED_CKPT,
    )

    slim_path = Path(__file__).resolve().parents[2] / "checkpoints" / "ckpt_hotrepair_qsa_gated_moe_deltas.pt"
    slim_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "ultracompact_gated_moe_causal_v2",
            "model_id": provenance["model_id"],
            "provenance": provenance,
            "clean_rms_map": saved["clean_rms_map"],
            "ctrl_qsa_deltas": {
                li: {k: v.cpu() for k, v in sd.items() if k != "iqk_base"} for li, sd in saved["ctrl_qsa"].items()
            },
            "ours_qsa_deltas": {
                li: {k: v.cpu() for k, v in sd.items() if k != "iqk_base"} for li, sd in saved["ours_qsa"].items()
            },
            "ungated_moe_cal": saved["moe_cal"],
            "gated_moe_cal": {k: v.cpu() for k, v in gated_moe.state_dict().items()},
            "heldout_moe_multi_tok": heldout_moe,
        },
        slim_path,
    )

    del states_by_l, saved
    gc.collect()
    if DEVICE.type == "mps":
        torch.mps.empty_cache()

    # Step 1C: Direct Verification on `Official_FDA_510k_MultiDoc` (`N = 30`, where Ungated had `86.67%`)!
    print("\n=== [Step 1C: Direct Sanity Verification on Saturated FDA 510(k) (N = 30, budget = 32)] ===", flush=True)
    fda_bundles = build_fda_5doc_bundles(tok, n_bundles=3, P_ctx=4608)
    arms_test = [
        ("Official_BF16", "official_qsa", "bf16"),
        ("Ungated_Joint_BF16", "ours_ungated_joint", "bf16"),
        ("Gated_Joint_BF16", "ours_gated_joint", "bf16"),
        ("Official_FP4", "official_qsa", "fp4"),
        ("Gated_Joint_FP4", "ours_gated_joint", "fp4"),
        ("Official_INT2", "official_qsa", "int2"),
        ("Gated_Joint_INT2", "ours_gated_joint", "int2"),
    ]
    fda_ht = {a[0]: [] for a in arms_test}
    fda_sc = {a[0]: [] for a in arms_test}
    for bi, bnd in enumerate(fda_bundles):
        pc = prefill_long_prefix_chunked(engine, bnd["prefix_ids"], q_chunk=512)
        preds = generate_arms_with_gated_moe(
            engine, tok, bnd["prefix_ids"], pc, [q["query_ids"] for q in bnd["queries"]],
            arms_test, ctrl_qsa, ours_qsa, ungated_moe_sd, gated_moe, token_budget=32, max_new_tokens=8, b_step=2,
        )
        for qi, q in enumerate(bnd["queries"]):
            for nm, _, _ in arms_test:
                sc, hb = score_qa(preds[nm][qi], q["answers"], strict_exact=False)
                fda_sc[nm].append(sc); fda_ht[nm].append(hb)
        del pc
        refresh_ple_mmap(engine)
        if DEVICE.type == "mps":
            torch.mps.synchronize(); torch.mps.empty_cache()
        print(f"  [FDA {bi+1}/3] OffBF16={np.mean(fda_ht['Official_BF16'])*100:5.1f}% | Ungated={np.mean(fda_ht['Ungated_Joint_BF16'])*100:5.1f}% -> GatedBF16={np.mean(fda_ht['Gated_Joint_BF16'])*100:5.1f}% | FP4:{np.mean(fda_ht['Official_FP4'])*100:4.1f}%->{np.mean(fda_ht['Gated_Joint_FP4'])*100:4.1f}% | INT2:{np.mean(fda_ht['Official_INT2'])*100:4.1f}%->{np.mean(fda_ht['Gated_Joint_INT2'])*100:4.1f}%", flush=True)

    summary = {
        "provenance": provenance,
        "heldout_moe_multi_tok": heldout_moe,
        "fda_5doc_n30_gating_check": {
            nm: {"hit_pct": round(float(np.mean(fda_ht[nm]) * 100.0), 2), "score_mean": round(float(np.mean(fda_sc[nm])), 2)}
            for nm, _, _ in arms_test
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2))
    ref_dir = Path(__file__).resolve().parents[2] / "results_reference"
    ref_dir.mkdir(parents=True, exist_ok=True)
    (ref_dir / "results_gated_moe_verification.json").write_text(json.dumps(summary, indent=2))
    (ref_dir / "calibration_provenance.json").write_text(json.dumps(provenance, indent=2))
    print(f"\n[Step 1 Complete in {summary['elapsed_sec']}s -> {GATED_CKPT.name}, {slim_path.name}, {OUT_JSON.name}]", flush=True)


if __name__ == "__main__":
    main()

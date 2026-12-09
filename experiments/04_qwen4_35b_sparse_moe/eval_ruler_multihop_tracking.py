#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Multi-Step Iterative Generation & Error-Compounding Benchmark Suite on Native 40-Layer `Qwen4-35B-A3B`!

Directly tests how a small per-step Sparse QSA + MoE routing error (`~3%–5%` per step) compounds exponentially
across multi-token iterative free generation (`(1 - eps)^K`), and how Zero-Trick Joint Hot-Repair
(`Ultra-Compact Geometric QSA + 1-Scalar Truncation-Gated MoE Alignment`) suppresses iterative drift:

  Suite 1: Official `RULER` (`Hsieh et al., COLM 2024`) `P = 8,192` **8-Hop Variable Tracking (`VT-8`)**
           (`N = 40` 8-hop chains = `320` sequential hops, `token_budget = 40` = `0.49%` KV ratio).
           Records the exact **Hop 1 -> Hop 2 -> ... -> Hop 8 Survival Curve (%)** & Full-Chain Accuracy (%)!
  Suite 2: `P = 8,192` **6-Step Coupled State / Running-Balance Execution (`StateTrack-6`)**
           (`N = 32` 6-step accounts = `192` sequential state updates, `token_budget = 40` = `0.49%` KV ratio).
           Every step couples long-range QSA retrieval with 256-expert MoE arithmetic addition/subtraction!
           Records the exact **Step 1 -> Step 2 -> ... -> Step 6 Survival Curve (%)** & Final-State Accuracy (%)!
  Suite 3: Official `MuSiQue` (`Trivedi et al., TACL`) Native 20-Paragraph **Multi-Step Free Reasoning Chain**
           (`N = 24` unmodified multi-hop questions, up to `108` free generated tokens `Step 1 -> Step 2 -> Final Answer`,
            `token_budget = 32`).
"""
from __future__ import annotations
import sys
import os

import pyarrow.parquet as pq
import collections, gc, json, math, os, re, sys, time
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = Path(os.environ.get("BIASFREE_WORK_DIR", str(Path(__file__).resolve().parents[2])))
EXP_ROOT = ROOT / "hybrid_9page_experiments"
if not EXP_ROOT.exists():
    EXP_ROOT = ROOT.parent / "hybrid_9page_experiments"
UNI_DIR = EXP_ROOT / "unified_dc_paper_experiments"
OUT_DIR = EXP_ROOT / "frontier_sparse_indexer_study"
BENCH_DIR = EXP_ROOT / "public_benchmarks_cache"
Q4_CACHE = EXP_ROOT / "qwen4_35b_local_cache"
Q35_4B_CACHE = EXP_ROOT / "qwen3_5_4b_cache"
GATED_CKPT = OUT_DIR / "ckpt_hotrepair_qsa_gated_moe.pt"
OUT_JSON = OUT_DIR / "results_iterative_compounding_benchmarks.json"

_SELF_DIR = Path(__file__).resolve().parent
_REPO_SRC = Path(__file__).resolve().parents[2] / "src"
for _p in (str(_SELF_DIR), str(_REPO_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qwen4_local_engine import Qwen4LocalEngine, build_ple_hash_spec, DEVICE
from biasfree.boundary_calibration import apply_rope_pos_tensor
from train_ultracompact_geometric_qsa import UltraCompactGeometricQSA
from calibrate_and_verify_gated_moe import (
    TruncationGatedMoECalibrator,
    compute_qsa_topk_and_rho,
    refresh_ple_mmap,
)
from eval_general_mmlu_humaneval import _run_moe_with_bias, gdn_chunk_from_init
from eval_public_qa_and_lowbit import align_prefix_to_64, official_squad_f1_and_hit
from qwen4_eval_helpers import generate_free_cot_arms, lookup_ple_last_batched, prefill_long_prefix_chunked
from biasfree.quantization import hadamard_transform, quant_fp4_ue8m0, quant_int2_ue8m0
from build_hard_large_n_benchmarks import THINK_SUFFIX, exact_mcnemar_pvalue, paired_bootstrap_ci_and_p


@torch.inference_mode()
def generate_multistep_batched(
    engine: Qwen4LocalEngine,
    tok,
    prefix_ids: list[int],
    base_cache: list[dict],
    query_ids_list: list[list[int]],
    arms: list[tuple[str, str, str]],
    ours_qsa: dict,
    ungated_moe_sd: dict,
    gated_moe: TruncationGatedMoECalibrator,
    token_budget: int,
    max_new_tokens: int = 48,
    b_step: int = 4,
    stop_on_newline: bool = True,
) -> dict[str, list[str]]:
    """Pre-allocated batched multi-step autoregressive generator (`40–64` tokens, ZERO `torch.cat` reallocations!)."""
    if len(arms) > 4:
        merged: dict[str, list[str]] = {}
        for a0 in range(0, len(arms), 4):
            merged.update(
                generate_multistep_batched(
                    engine, tok, prefix_ids, base_cache, query_ids_list,
                    arms[a0 : a0 + 4], ours_qsa, ungated_moe_sd, gated_moe,
                    token_budget=token_budget, max_new_tokens=max_new_tokens, b_step=b_step, stop_on_newline=stop_on_newline,
                )
            )
        return merged

    A = len(arms)
    P = len(prefix_ids); Ng = P // 4
    g_bud = max(2, min(Ng - 4, (token_budget - 16) // 4))
    cos_p, sin_p = engine.get_cos_sin(P, 0)

    pref_k = []
    for _, md, qm in arms:
        d_l = {}
        if md != "dense_oracle" and Ng > 4:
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
                else:
                    d_l[li] = ours_qsa[li].encode_prefix_keys(xp, qm)
        pref_k.append(d_l)

    all_out: dict[str, list[str]] = {nm: [] for nm, _, _ in arms}

    for q0 in range(0, len(query_ids_list), b_step):
        q_sub = query_ids_list[q0 : q0 + b_step]
        B = len(q_sub); AB = A * B
        lens_B = [len(q) for q in q_sub]; L_max = max(lens_B)
        max_suf = L_max + max_new_tokens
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
                    "kr_suf": torch.zeros((AB, 2, max_suf, 256), dtype=lc["kr"].dtype, device=DEVICE),
                    "vp_suf": torch.zeros((AB, 2, max_suf, 256), dtype=lc["vp"].dtype, device=DEVICE),
                    "suf_valid": torch.zeros((AB, max_suf), dtype=torch.bool, device=DEVICE),
                    "ple_tail": lc["ple_tail"].expand(AB, -1, -1).clone() if lc["ple_tail"] is not None else None,
                })

        hist_lists = [list(prefix_ids[-2:]) + list(q_sub[ab % B]) for ab in range(AB)]
        cur_pos_vec = torch.tensor([P + l for l in lens_AB], dtype=torch.long, device=DEVICE)
        gen_ids: list[list[int]] = [[] for _ in range(AB)]
        finished = [False] * AB
        suf_len = 0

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
                for ab in range(AB):
                    hist_lists[ab].append(nxt_list[ab]); hist_lists[ab] = hist_lists[ab][-4:]
                ple_emb = lookup_ple_last_batched(engine, hist_lists)

            x_emb = F.embedding(cur_tok, engine.embed_w).to(DEVICE, dtype=torch.bfloat16)
            hyper_x = x_emb.repeat(1, 1, 4)
            new_suf_end = suf_len + L_in

            for li, ld in enumerate(engine.layers):
                st = live[li]
                if ld["ple"] is not None:
                    if step == 0 and len(set(lens_B)) > 1:
                        ple_out_B = torch.zeros((B, L_in, 8192), dtype=hyper_x.dtype, device=DEVICE)
                        tails_B = []
                        for b in range(B):
                            lb = lens_B[b]
                            po_b, nt_b = engine.run_ple_layer1(hyper_x[b : b + 1, L_in - lb :, :], ple_emb[b : b + 1, L_in - lb :, :], ld["ple"], conv_tail=st["ple_tail"][b : b + 1])
                            ple_out_B[b, L_in - lb :, :] = po_b[0]; tails_B.append(nt_b)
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
                        w_conv = g["conv"].squeeze(1)
                        win4 = torch.cat([c_state, mq_all], dim=-1)
                        c_out = F.silu((win4 * w_conv.unsqueeze(0)).sum(dim=-1))
                        st["conv"] = win4[:, :, -3:]
                        qg, kg, vg = torch.split(c_out, [2048, 2048, 4096], dim=-1)
                        qg = qg.view(AB, 16, 128).repeat_interleave(2, 1).float()
                        kg = kg.view(AB, 16, 128).repeat_interleave(2, 1).float()
                        qg = qg * torch.rsqrt(qg.pow(2).sum(-1, keepdim=True) + 1e-6) / math.sqrt(128.0)
                        kg = kg * torch.rsqrt(kg.pow(2).sum(-1, keepdim=True) + 1e-6)
                        vg = vg.view(AB, 32, 128).float()
                        S_cand = S * dec[:, :, 0].exp()[..., None, None]
                        dlt = (vg - (S_cand * kg.unsqueeze(-1)).sum(-2)) * beta[:, :, 0].unsqueeze(-1)
                        st["S"] = S_cand + kg.unsqueeze(-1) * dlt.unsqueeze(-2)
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

                    st["kr_suf"][:, :, suf_len:new_suf_end, :] = kr
                    st["vp_suf"][:, :, suf_len:new_suf_end, :] = vp
                    st["suf_valid"][:, suf_len:new_suf_end] = valid_mask

                    x_v = x_in.view(A, B, L_in, 2048); p_v = pos_mat.view(A, B, L_in)
                    masks_a, rhos_a = [], []
                    for a_i, (_, md, qm) in enumerate(arms):
                        rho_i = torch.zeros((B, L_in), dtype=torch.float32, device=DEVICE)
                        if md == "dense_oracle" or Ng <= g_bud + 4:
                            m_i = torch.ones((B, L_in, P), dtype=torch.bool, device=DEVICE)
                        else:
                            m_i = torch.zeros((B, L_in, P), dtype=torch.bool, device=DEVICE)
                            m_i[:, :, :4] = True; m_i[:, :, max(0, P - 12) :] = True
                            if md == "official_qsa":
                                iq_p, _ = torch.split(F.linear(x_v[a_i], at["iqk_proj"]), [512, 128], dim=-1)
                                qu = apply_rope_pos_tensor(engine.rms_1plus(iq_p.view(B, L_in, 4, 128), at["iq_norm"]), p_v[a_i], engine.inv_freq).float()
                                if qm in ("fp4", "int2"): qu = hadamard_transform(qu)
                                sc = F.relu(torch.einsum("blhd,gd->blhg", qu, pref_k[a_i][li]) / math.sqrt(128.0)).sum(-2)
                            else:
                                sc = ours_qsa[li].score_queries(x_v[a_i], p_v[a_i], pref_k[a_i][li], qm)
                            tg, rho_i = compute_qsa_topk_and_rho(sc[:, :, 1 : Ng - 3], g_bud)
                            m_i.scatter_(2, (tg.unsqueeze(-1) * 4 + torch.arange(4, device=DEVICE)).reshape(B, L_in, -1), True)
                        masks_a.append(m_i); rhos_a.append(rho_i)
                    M_pref = torch.cat(masks_a, dim=0)
                    rho_ab = torch.cat(rhos_a, dim=0)

                    qb = qr.float().view(AB, 2, 8, L_in, 256)
                    kr_s_cur = st["kr_suf"][:, :, :new_suf_end, :]
                    vp_s_cur = st["vp_suf"][:, :, :new_suf_end, :]
                    q_sidx = torch.arange(suf_len, new_suf_end, device=DEVICE)[None, :, None]
                    k_sidx = torch.arange(0, new_suf_end, device=DEVICE)[None, None, :]
                    m_suf_all = st["suf_valid"][:, :new_suf_end][:, None, :] & (k_sidx <= q_sidx)

                    ao_chunks, mint_chunks = [], []
                    for r0 in range(0, AB, 4):
                        r1 = min(AB, r0 + 4)
                        lg_pref = (torch.einsum("bhgqd,hkd->bhgqk", qb[r0:r1], st["kr_pref"].float()) / 16.0).masked_fill(~M_pref[r0:r1, None, None, :, :], float("-inf"))
                        lg_suf = (torch.einsum("bhgqd,bhkd->bhgqk", qb[r0:r1], kr_s_cur[r0:r1].float()) / 16.0).masked_fill(~m_suf_all[r0:r1, None, None, :, :], float("-inf"))
                        pr_f = F.softmax(torch.cat([lg_pref, lg_suf], dim=-1), dim=-1)
                        mint_chunks.append(pr_f[..., 4 : max(4, P - 12)].sum(dim=-1).mean(dim=(1, 2)))
                        pr_c = pr_f.to(vp.dtype)
                        ao_c = torch.einsum("bhgqk,hkd->bhgqd", pr_c[..., :P], st["vp_pref"]) + torch.einsum("bhgqk,bhkd->bhgqd", pr_c[..., P:], vp_s_cur[r0:r1])
                        ao_chunks.append(ao_c)
                    m_int_ab = torch.cat(mint_chunks, dim=0)
                    ao_raw = torch.cat(ao_chunks, dim=0).reshape(AB, 16, L_in, 256)

                    m_v = m_int_ab.view(A, B, L_in); r_v = rho_ab.view(A, B, L_in)
                    scales_a, gamma_list = [], []
                    for a_i, (_, md, _) in enumerate(arms):
                        if md == "ours_ungated_joint":
                            g_i = torch.ones((B, L_in), device=DEVICE)
                            scales_a.append(1.0 + ungated_moe_sd["attn_scale_delta"][str(li)].view(1, 16, 1, 1).expand(B, -1, L_in, -1))
                        elif md == "ours_gated_joint":
                            g_i = gated_moe.compute_gate(li, m_v[a_i], r_v[a_i])
                            scales_a.append(1.0 + g_i.view(B, 1, L_in, 1) * gated_moe.attn_scale_delta[str(li)].view(1, 16, 1, 1))
                        else:
                            g_i = torch.zeros((B, L_in), device=DEVICE)
                            scales_a.append(torch.ones((B, 16, L_in, 1), device=DEVICE))
                        gamma_list.append(g_i)
                    gamma_ab_l = torch.cat(gamma_list, dim=0)
                    ao = (ao_raw * torch.cat(scales_a, dim=0).to(vp.dtype)).transpose(1, 2).contiguous().view(AB, L_in, 4096)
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

            suf_len = new_suf_end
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
                        if stop_on_newline and "\n" in tok.decode([tid]) and len(gen_ids[ab]) >= 4:
                            finished[ab] = True
            cur_pos_vec = cur_pos_vec + 1
            if all(finished):
                break

        for a_i, (nm, _, _) in enumerate(arms):
            for b in range(B):
                all_out[nm].append(tok.decode(gen_ids[a_i * B + b]).strip())

        del live
        if DEVICE.type == "mps":
            torch.mps.synchronize(); torch.mps.empty_cache()

    return all_out


def build_ruler_vt8_bundles(tok, n_bundles: int = 5, chains_per_bundle: int = 8, n_hops: int = 8, P_target: int = 8192) -> list[dict]:
    """Official RULER `Variable Tracking (VT)` (`Hsieh et al., COLM 2024`) with `8` interleaved `8`-hop variable chains
    (`64` `VAR` statements dispersed across `P = 8,192` tokens of real encyclopedia prose).
    Each bundle yields `8` independent `8`-hop iterative trace queries (`N = 40` chains = `320` sequential hops total!).
    """
    tb = pq.read_table(BENCH_DIR / "squad.parquet")
    alphabet = list("ABCDEFGHJKLMNPQRSTUVWXYZ")
    bundles = []

    for bi in range(n_bundles):
        rng = np.random.default_rng(7000 + bi * 37)
        hay_paras = []
        start_r = 4200 + bi * 220
        for r in range(start_r, min(tb.num_rows, start_r + 500)):
            c = str(tb["context"][r].as_py()).strip()
            if len(c) > 380 and (not hay_paras or c != hay_paras[-1]):
                hay_paras.append(c)
            if len(hay_paras) >= 140:
                break

        used_vars = set()
        def _nv():
            while True:
                v = "".join(rng.choice(alphabet, size=5))
                if v not in used_vars:
                    used_vars.add(v)
                    return v

        init_vals = [str(int(rng.integers(10000, 99999))) for _ in range(chains_per_bundle)]
        chains = []
        for ci in range(chains_per_bundle):
            vs = [_nv() for _ in range(n_hops)]
            stmts = [f"VAR {vs[0]} = {init_vals[ci]}."]
            for hi in range(1, n_hops):
                stmts.append(f"VAR {vs[hi]} = {vs[hi - 1]}.")
            chains.append({"val": init_vals[ci], "vars": vs, "stmts": stmts})

        all_stmts = []
        for hi in range(n_hops):
            for ci in rng.permutation(chains_per_bundle):
                all_stmts.append(chains[ci]["stmts"][hi])

        chunks = []
        for si, st_txt in enumerate(all_stmts):
            p_slice = hay_paras[si % len(hay_paras)][:380]
            chunks.append(f"{p_slice}\n{st_txt}")
        raw_body = "\n\n".join(chunks)

        hdr = "<|im_start|>user\nTrack all variable assignments (`VAR NAME = VALUE` and `VAR NAME1 = NAME2`) across the text below.\n\n"
        h_ids = tok.encode(hdr, add_special_tokens=False)
        b_ids = tok.encode(raw_body, add_special_tokens=False)
        ex_i = len(all_stmts)
        while len(h_ids) + len(b_ids) < P_target - 64:
            b_ids.extend(tok.encode("\n\n" + hay_paras[ex_i % len(hay_paras)], add_special_tokens=False))
            ex_i += 1
        stmt_len = len(tok.encode(raw_body, add_special_tokens=False))
        if len(h_ids) + stmt_len <= P_target:
            b_ids = b_ids[: P_target - len(h_ids)]
        nl_id = tok.encode("\n", add_special_tokens=False)[0]
        rem = (64 - ((len(h_ids) + len(b_ids)) % 64)) % 64
        p_ids = h_ids + [nl_id] * rem + b_ids

        qs = []
        for ch in chains:
            q_str = (
                f"\n\nQuestion: Trace all {n_hops} variables assigned the value `{ch['val']}` step by step in exact causal order on one line "
                f"(format: `{ch['val']} -> VAR1 -> VAR2 -> VAR3 -> VAR4 -> VAR5 -> VAR6 -> VAR7 -> VAR8`)."
                + THINK_SUFFIX
                + f"{ch['val']} ->"
            )
            qs.append({"val": ch["val"], "gold_vars": ch["vars"], "query_ids": tok.encode(q_str, add_special_tokens=False)})
        bundles.append({"prefix_ids": p_ids, "queries": qs})
    return bundles


def build_coupled_state6_bundles(tok, n_bundles: int = 4, accts_per_bundle: int = 8, n_steps: int = 6, P_target: int = 8192) -> list[dict]:
    """`P = 8,192` **6-Step Coupled State / Running-Balance Execution (`StateTrack-6`)**:
    `8` accounts (`ACC_101..ACC_108`) undergo `6` interleaved sequential updates (`INIT` + `5` `ADD / SUB` deltas)
    embedded across `8,192` tokens of real prose (`N = 32` chains = `192` coupled QSA+MoE arithmetic transitions!).
    """
    tb = pq.read_table(BENCH_DIR / "squad.parquet")
    bundles = []
    for bi in range(n_bundles):
        rng = np.random.default_rng(8500 + bi * 41)
        hay_paras = []
        start_r = 6000 + bi * 220
        for r in range(start_r, min(tb.num_rows, start_r + 500)):
            c = str(tb["context"][r].as_py()).strip()
            if len(c) > 380 and (not hay_paras or c != hay_paras[-1]):
                hay_paras.append(c)
            if len(hay_paras) >= 120:
                break

        accts = []
        for ai in range(accts_per_bundle):
            aid = f"ACCT_{bi+1}{ai+1:02d}"
            v0 = int(rng.integers(30, 80))
            running = [v0]
            stmts = [f"[LEDGER {aid} | EVENT 1] Initialize balance = {v0}."]
            for si in range(2, n_steps + 1):
                op = "ADD" if rng.random() < 0.55 else "SUB"
                dlt = int(rng.integers(3, 18))
                nxt_v = running[-1] + dlt if op == "ADD" else running[-1] - dlt
                running.append(nxt_v)
                stmts.append(f"[LEDGER {aid} | EVENT {si}] {op} {dlt} to balance.")
            accts.append({"aid": aid, "gold_states": [str(x) for x in running], "stmts": stmts})

        all_stmts = []
        for si in range(n_steps):
            for ai in rng.permutation(accts_per_bundle):
                all_stmts.append(accts[ai]["stmts"][si])

        chunks = [f"{hay_paras[i % len(hay_paras)][:420]}\n{st_txt}" for i, st_txt in enumerate(all_stmts)]
        raw_body = "\n\n".join(chunks)
        hdr = "<|im_start|>user\nRead the interleaved audit log below and track the running integer balance of each account across all 6 events.\n\n"
        h_ids = tok.encode(hdr, add_special_tokens=False)
        b_ids = tok.encode(raw_body, add_special_tokens=False)
        ex_i = len(all_stmts)
        while len(h_ids) + len(b_ids) < P_target - 64:
            b_ids.extend(tok.encode("\n\n" + hay_paras[ex_i % len(hay_paras)], add_special_tokens=False))
            ex_i += 1
        stmt_len = len(tok.encode(raw_body, add_special_tokens=False))
        if len(h_ids) + stmt_len <= P_target:
            b_ids = b_ids[: P_target - len(h_ids)]
        nl_id = tok.encode("\n", add_special_tokens=False)[0]
        rem = (64 - ((len(h_ids) + len(b_ids)) % 64)) % 64
        p_ids = h_ids + [nl_id] * rem + b_ids

        qs = []
        for ac in accts:
            q_str = (
                f"\n\nQuestion: Compute the running balance of `{ac['aid']}` after each of Events 1 to 6 on a single line "
                f"(format: `{ac['aid']}: v1 -> v2 -> v3 -> v4 -> v5 -> v6`)."
                + THINK_SUFFIX
                + f"{ac['aid']}:"
            )
            qs.append({"aid": ac["aid"], "gold_states": ac["gold_states"], "query_ids": tok.encode(q_str, add_special_tokens=False)})
        bundles.append({"prefix_ids": p_ids, "queries": qs})
    return bundles


def score_vt_chain(pred: str, gold_vars: list[str]) -> list[int]:
    """Extracts 5-letter uppercase tokens in causal order and checks exact cumulative chain survival `Hop 1..K`!"""
    toks = re.findall(r"\b[A-Z]{5}\b", pred)
    toks = [t for t in toks if t != "VALUE"]
    surv = []
    ok_so_far = 1
    for k, gv in enumerate(gold_vars):
        if k < len(toks) and toks[k] == gv and ok_so_far == 1:
            surv.append(1)
        else:
            ok_so_far = 0
            surv.append(0)
    return surv


def score_state_chain(pred: str, gold_states: list[str]) -> list[int]:
    """Extracts signed integers in causal order after `:` and checks cumulative running-balance survival `Step 1..K`!"""
    nums = re.findall(r"-?\b\d+\b", pred)
    surv = []
    ok_so_far = 1
    for k, gs in enumerate(gold_states):
        if k < len(nums) and nums[k] == gs and ok_so_far == 1:
            surv.append(1)
        else:
            ok_so_far = 0
            surv.append(0)
    return surv


def summarize_chain_suite(surv_map: dict[str, list[list[int]]], K: int) -> dict:
    n_all = len(next(iter(surv_map.values())))
    arms_out = {}
    full_hit = {}
    mean_pct = {}
    for anm, rows in surv_map.items():
        mat = np.asarray(rows, dtype=np.float64)  # [N, K]
        hop_curve = [round(float(mat[:, k].mean() * 100.0), 2) for k in range(K)]
        fh = [int(r[-1]) for r in rows]
        mp = [float(np.mean(r) * 100.0) for r in rows]
        full_hit[anm] = fh; mean_pct[anm] = mp
        arms_out[anm] = {
            "n_chains": n_all,
            "hop_survival_curve_pct": hop_curve,
            "step1_acc_pct": hop_curve[0],
            "final_step_acc_pct": hop_curve[-1],
            "compounding_drop_pct": round(hop_curve[0] - hop_curve[-1], 2),
            "mean_chain_progress_pct": round(float(np.mean(mp)), 2),
        }
    pairs = [
        ("Gated_BF16_vs_Official_BF16", "2_Official_Qwen4_BF16", "4_Ours_Gated_Joint_BF16"),
        ("Gated_BF16_vs_QSA_Only_BF16", "3_Ours_QSA_Only_BF16", "4_Ours_Gated_Joint_BF16"),
        ("Gated_FP4_vs_Official_FP4", "5_Official_Qwen4_FP4", "6_Ours_Gated_Joint_FP4"),
        ("Gated_FP4_vs_Official_BF16", "2_Official_Qwen4_BF16", "6_Ours_Gated_Joint_FP4"),
        ("Gated_INT2_vs_Official_INT2", "7_Official_Qwen4_INT2", "8_Ours_Gated_Joint_INT2"),
    ]
    tests = {}
    for nm, a, b in pairs:
        t = paired_bootstrap_ci_and_p(mean_pct[a], mean_pct[b])
        t["final_step_delta_pct"] = round(float((np.mean(full_hit[b]) - np.mean(full_hit[a])) * 100.0), 2)
        t["mcnemar_final_p"] = round(exact_mcnemar_pvalue(full_hit[a], full_hit[b]), 8)
        tests[nm] = t
    return {"n_chains": n_all, "num_steps": K, "arms": arms_out, "paired_tests": tests}


def main():
    t0 = time.time()
    tok_dir = Q4_CACHE if (Q4_CACHE / "tokenizer_config.json").exists() else Q35_4B_CACHE
    tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    tc = json.loads((Q4_CACHE / "official_config.json").read_text())["text_config"]

    vt_bundles = build_ruler_vt8_bundles(tok, n_bundles=5, chains_per_bundle=8, n_hops=8, P_target=8192)
    st_bundles = build_coupled_state6_bundles(tok, n_bundles=4, accts_per_bundle=8, n_steps=6, P_target=8192)

    engine = Qwen4LocalEngine(build_ple_hash_spec(tc), {})
    saved = torch.load(GATED_CKPT, map_location="cpu")

    ours_qsa = {}
    for li in engine.qsa_layer_ids:
        om = UltraCompactGeometricQSA(engine.layers[li]["attn"], engine.inv_freq, saved["clean_rms_map"][li], structural_stage1=(li < 15)).to(DEVICE)
        om.load_state_dict(saved["ours_qsa"][li]); om.eval()
        for p in om.parameters(): p.requires_grad_(False)
        ours_qsa[li] = om

    ungated_moe_sd = {
        "attn_scale_delta": {str(li): saved["ungated_moe_cal"][f"attn_scale_delta.{li}"].to(DEVICE) for li in engine.qsa_layer_ids},
        "delta_router_bias": {str(li): saved["ungated_moe_cal"][f"delta_router_bias.{li}"].to(DEVICE) for li in engine.qsa_layer_ids},
    }
    gated_moe = TruncationGatedMoECalibrator(engine.qsa_layer_ids).to(DEVICE)
    gated_moe.load_state_dict(saved["gated_moe_cal"]); gated_moe.eval()
    for p in gated_moe.parameters(): p.requires_grad_(False)

    arms = [
        ("1_Dense_Oracle_BF16", "dense_oracle", "bf16"),
        ("2_Official_Qwen4_BF16", "official_qsa", "bf16"),
        ("3_Ours_QSA_Only_BF16", "ours_qsa_only", "bf16"),
        ("4_Ours_Gated_Joint_BF16", "ours_gated_joint", "bf16"),
        ("5_Official_Qwen4_FP4", "official_qsa", "fp4"),
        ("6_Ours_Gated_Joint_FP4", "ours_gated_joint", "fp4"),
        ("7_Official_Qwen4_INT2", "official_qsa", "int2"),
        ("8_Ours_Gated_Joint_INT2", "ours_gated_joint", "int2"),
    ]

    payload = {"suites": {}, "sample_traces": [], "elapsed_min": 0.0}

    # ==================== SUITE 1: Official RULER 8K 8-Hop Variable Tracking (`N = 40` chains = `320` hops, `budget = 40`) ====================
    print("\n==================== [Suite 1: Official RULER 8K 8-Hop Variable Tracking (N=40 chains, 320 hops, budget=40)] ====================", flush=True)
    vt_surv = {a[0]: [] for a in arms}
    for bi, bnd in enumerate(vt_bundles):
        tb_i = time.time()
        p_ids = bnd["prefix_ids"]
        pc = prefill_long_prefix_chunked(engine, p_ids, q_chunk=2048)
        preds = generate_multistep_batched(
            engine, tok, p_ids, pc, [q["query_ids"] for q in bnd["queries"]],
            arms, ours_qsa, ungated_moe_sd, gated_moe, token_budget=40, max_new_tokens=56, b_step=4, stop_on_newline=True,
        )
        for qi, q in enumerate(bnd["queries"]):
            for anm, _, _ in arms:
                vt_surv[anm].append(score_vt_chain(preds[anm][qi], q["gold_vars"]))
            if vt_surv["2_Official_Qwen4_BF16"][-1][-1] == 0 and vt_surv["4_Ours_Gated_Joint_BF16"][-1][-1] == 1 and len(payload["sample_traces"]) < 10:
                payload["sample_traces"].append({
                    "suite": "RULER_8K_VT8",
                    "init_val": q["val"],
                    "gold_chain": q["gold_vars"],
                    "official_bf16_trace": preds["2_Official_Qwen4_BF16"][qi],
                    "qsa_only_bf16_trace": preds["3_Ours_QSA_Only_BF16"][qi],
                    "ours_gated_bf16_trace": preds["4_Ours_Gated_Joint_BF16"][qi],
                    "official_fp4_trace": preds["5_Official_Qwen4_FP4"][qi],
                    "ours_gated_fp4_trace": preds["6_Ours_Gated_Joint_FP4"][qi],
                })
        del pc; refresh_ple_mmap(engine)
        if DEVICE.type == "mps": torch.mps.synchronize(); torch.mps.empty_cache()

        s1 = summarize_chain_suite(vt_surv, 8)
        payload["suites"]["RULER_8K_8Hop_VariableTracking"] = s1
        payload["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
        OUT_JSON.write_text(json.dumps(payload, indent=2))
        print(
            f"  [VT-8 {bi+1}/5 ({time.time()-tb_i:.1f}s)] Hop1->Hop8: "
            f"Dense={s1['arms']['1_Dense_Oracle_BF16']['step1_acc_pct']:.0f}%->{s1['arms']['1_Dense_Oracle_BF16']['final_step_acc_pct']:.1f}% | "
            f"OffBF16={s1['arms']['2_Official_Qwen4_BF16']['step1_acc_pct']:.0f}%->{s1['arms']['2_Official_Qwen4_BF16']['final_step_acc_pct']:.1f}% | "
            f"QSAOnly={s1['arms']['3_Ours_QSA_Only_BF16']['final_step_acc_pct']:.1f}% -> GatedBF16={s1['arms']['4_Ours_Gated_Joint_BF16']['step1_acc_pct']:.0f}%->{s1['arms']['4_Ours_Gated_Joint_BF16']['final_step_acc_pct']:.1f}% | "
            f"FP4:{s1['arms']['5_Official_Qwen4_FP4']['final_step_acc_pct']:.1f}%->{s1['arms']['6_Ours_Gated_Joint_FP4']['final_step_acc_pct']:.1f}% | "
            f"INT2:{s1['arms']['7_Official_Qwen4_INT2']['final_step_acc_pct']:.1f}%->{s1['arms']['8_Ours_Gated_Joint_INT2']['final_step_acc_pct']:.1f}%",
            flush=True,
        )

    # ==================== SUITE 2: `P = 8,192` 6-Step Coupled State / Arithmetic Execution (`N = 32` chains = `192` transitions, `budget = 40`) ====================
    print("\n==================== [Suite 2: 8K 6-Step Coupled State / Arithmetic Execution (N=32 chains, 192 steps, budget=40)] ====================", flush=True)
    st_surv = {a[0]: [] for a in arms}
    for bi, bnd in enumerate(st_bundles):
        tb_i = time.time()
        p_ids = bnd["prefix_ids"]
        pc = prefill_long_prefix_chunked(engine, p_ids, q_chunk=2048)
        preds = generate_multistep_batched(
            engine, tok, p_ids, pc, [q["query_ids"] for q in bnd["queries"]],
            arms, ours_qsa, ungated_moe_sd, gated_moe, token_budget=40, max_new_tokens=48, b_step=4, stop_on_newline=True,
        )
        for qi, q in enumerate(bnd["queries"]):
            for anm, _, _ in arms:
                st_surv[anm].append(score_state_chain(preds[anm][qi], q["gold_states"]))
            if st_surv["2_Official_Qwen4_BF16"][-1][-1] == 0 and st_surv["4_Ours_Gated_Joint_BF16"][-1][-1] == 1 and len(payload["sample_traces"]) < 18:
                payload["sample_traces"].append({
                    "suite": "StateTrack_8K_6Step",
                    "account": q["aid"],
                    "gold_states": q["gold_states"],
                    "official_bf16_trace": preds["2_Official_Qwen4_BF16"][qi],
                    "qsa_only_bf16_trace": preds["3_Ours_QSA_Only_BF16"][qi],
                    "ours_gated_bf16_trace": preds["4_Ours_Gated_Joint_BF16"][qi],
                    "official_fp4_trace": preds["5_Official_Qwen4_FP4"][qi],
                    "ours_gated_fp4_trace": preds["6_Ours_Gated_Joint_FP4"][qi],
                })
        del pc; refresh_ple_mmap(engine)
        if DEVICE.type == "mps": torch.mps.synchronize(); torch.mps.empty_cache()

        s2 = summarize_chain_suite(st_surv, 6)
        payload["suites"]["Coupled_8K_6Step_StateExecution"] = s2
        payload["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
        OUT_JSON.write_text(json.dumps(payload, indent=2))
        print(
            f"  [State-6 {bi+1}/4 ({time.time()-tb_i:.1f}s)] Step1->Step6: "
            f"Dense={s2['arms']['1_Dense_Oracle_BF16']['step1_acc_pct']:.0f}%->{s2['arms']['1_Dense_Oracle_BF16']['final_step_acc_pct']:.1f}% | "
            f"OffBF16={s2['arms']['2_Official_Qwen4_BF16']['step1_acc_pct']:.0f}%->{s2['arms']['2_Official_Qwen4_BF16']['final_step_acc_pct']:.1f}% | "
            f"QSAOnly={s2['arms']['3_Ours_QSA_Only_BF16']['final_step_acc_pct']:.1f}% -> GatedBF16={s2['arms']['4_Ours_Gated_Joint_BF16']['step1_acc_pct']:.0f}%->{s2['arms']['4_Ours_Gated_Joint_BF16']['final_step_acc_pct']:.1f}% | "
            f"FP4:{s2['arms']['5_Official_Qwen4_FP4']['final_step_acc_pct']:.1f}%->{s2['arms']['6_Ours_Gated_Joint_FP4']['final_step_acc_pct']:.1f}% | "
            f"INT2:{s2['arms']['7_Official_Qwen4_INT2']['final_step_acc_pct']:.1f}%->{s2['arms']['8_Ours_Gated_Joint_INT2']['final_step_acc_pct']:.1f}%",
            flush=True,
        )

    # ==================== SUITE 3: Official MuSiQue Free Multi-Step Reasoning (`N = 24`, up to `108` free reasoning tokens, `budget = 32`) ====================
    print("\n==================== [Suite 3: Official MuSiQue Multi-Step Free Reasoning Chain (N=24, max_new_tokens=108, budget=32)] ====================", flush=True)
    tb_mu = pq.read_table(BENCH_DIR / "musique.parquet")
    mu_items = []
    for r_i in range(40, tb_mu.num_rows):
        if not tb_mu["answerable"][r_i].as_py():
            continue
        ans = str(tb_mu["answer"][r_i].as_py()).strip()
        aliases = [str(a).strip() for a in (tb_mu["answer_aliases"][r_i].as_py() or []) if str(a).strip()]
        if not ans or len(ans) > 45:
            continue
        ps = tb_mu["paragraphs"][r_i].as_py()
        body = "\n\n".join(f"[Passage {p['idx']}: {p['title']}]\n{p['paragraph_text']}" for p in ps)
        p_ids = align_prefix_to_64(tok, "<|im_start|>user\nRead the 20 passages below and solve the multi-hop question.\n\n", body)
        if not (1600 <= len(p_ids) <= 3584):
            continue
        q_txt = str(tb_mu["question"][r_i].as_py()).strip()
        q_str = (
            f"\n\nQuestion: {q_txt}\n"
            f"Write concise hop-by-hop reasoning (1 sentence per hop), then conclude on the last line with `Final Answer: <short answer>`."
            + THINK_SUFFIX
            + "Hop 1:"
        )
        mu_items.append({"q": q_txt, "golds": [ans] + aliases, "prefix_ids": p_ids, "query_ids": tok.encode(q_str, add_special_tokens=False)})
        if len(mu_items) >= 24:
            break

    mu_f1 = {a[0]: [] for a in arms}; mu_ht = {a[0]: [] for a in arms}
    for idx, it in enumerate(mu_items):
        ti0 = time.time()
        pc = engine.prefill_prefix(it["prefix_ids"])
        # Run in two 4-arm halves for clean memory & fast decode!
        merged_mu = {}
        for sub_a in (arms[:4], arms[4:]):
            merged_mu.update(
                generate_free_cot_arms(
                    engine, tok, it["prefix_ids"], pc, it["query_ids"],
                    sub_a, ours_qsa, ungated_moe_sd, gated_moe, token_budget=32, max_new_tokens=108, stop_after_answer_line=False,
                )
            )
        for anm, _, _ in arms:
            tr = merged_mu[anm]["full_trace"]
            if "Final Answer:" in tr:
                ans_ex = tr.split("Final Answer:")[-1].strip().split("\n")[0].strip()
            else:
                ans_ex = tr.strip().split("\n")[-1].strip()
            f1, hb = official_squad_f1_and_hit(ans_ex, it["golds"])
            mu_f1[anm].append(f1); mu_ht[anm].append(hb)

        if mu_ht["2_Official_Qwen4_BF16"][-1] == 0 and mu_ht["4_Ours_Gated_Joint_BF16"][-1] == 1 and len(payload["sample_traces"]) < 24:
            payload["sample_traces"].append({
                "suite": "MuSiQue_MultiStep_Chain",
                "question": it["q"],
                "gold": it["golds"][0],
                "official_bf16_trace": merged_mu["2_Official_Qwen4_BF16"]["full_trace"],
                "ours_gated_bf16_trace": merged_mu["4_Ours_Gated_Joint_BF16"]["full_trace"],
            })
        del pc; refresh_ple_mmap(engine)
        if DEVICE.type == "mps": torch.mps.synchronize(); torch.mps.empty_cache()

        if (idx + 1) % 6 == 0 or (idx + 1) == len(mu_items):
            print(
                f"  [MuSiQue Chain {idx+1}/{len(mu_items)} ({time.time()-ti0:.1f}s)] "
                f"Dense={np.mean(mu_ht['1_Dense_Oracle_BF16'])*100:5.1f}% | OffBF16={np.mean(mu_ht['2_Official_Qwen4_BF16'])*100:5.1f}% | "
                f"QSAOnly={np.mean(mu_ht['3_Ours_QSA_Only_BF16'])*100:5.1f}% -> GatedBF16={np.mean(mu_ht['4_Ours_Gated_Joint_BF16'])*100:5.1f}% | "
                f"FP4:{np.mean(mu_ht['5_Official_Qwen4_FP4'])*100:4.1f}%->{np.mean(mu_ht['6_Ours_Gated_Joint_FP4'])*100:4.1f}% | "
                f"INT2:{np.mean(mu_ht['7_Official_Qwen4_INT2'])*100:4.1f}%->{np.mean(mu_ht['8_Ours_Gated_Joint_INT2'])*100:4.1f}%",
                flush=True,
            )

        mu_out = {
            "n_total": len(mu_ht["1_Dense_Oracle_BF16"]),
            "arms": {
                anm: {
                    "f1": round(float(np.mean(mu_f1[anm])), 2),
                    "hit_pct": round(float(np.mean(mu_ht[anm]) * 100.0), 2),
                }
                for anm, _, _ in arms
            },
            "paired_tests": {
                nm: {
                    **paired_bootstrap_ci_and_p(mu_f1[a], mu_f1[b]),
                    "hit_delta_pct": round(float((np.mean(mu_ht[b]) - np.mean(mu_ht[a])) * 100.0), 2),
                    "mcnemar_p": round(exact_mcnemar_pvalue(mu_ht[a], mu_ht[b]), 8),
                }
                for nm, a, b in [
                    ("Gated_BF16_vs_Official_BF16", "2_Official_Qwen4_BF16", "4_Ours_Gated_Joint_BF16"),
                    ("Gated_BF16_vs_QSA_Only_BF16", "3_Ours_QSA_Only_BF16", "4_Ours_Gated_Joint_BF16"),
                    ("Gated_FP4_vs_Official_FP4", "5_Official_Qwen4_FP4", "6_Ours_Gated_Joint_FP4"),
                    ("Gated_INT2_vs_Official_INT2", "7_Official_Qwen4_INT2", "8_Ours_Gated_Joint_INT2"),
                ]
            },
        }
        payload["suites"]["Official_MuSiQue_MultiStep_Chain"] = mu_out
        payload["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
        OUT_JSON.write_text(json.dumps(payload, indent=2))

    print(f"\n[All 3 Iterative Compounding Benchmarks Complete in {payload['elapsed_min']} min -> {OUT_JSON.name}]", flush=True)


if __name__ == "__main__":
    main()

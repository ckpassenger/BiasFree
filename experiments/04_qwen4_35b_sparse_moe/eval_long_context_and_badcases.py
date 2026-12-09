#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 4 — Full 40-Layer `Qwen4-35B-A3B` Large-N (`N = 200`) Public & Multi-Constraint Benchmark Suite
+ Verbatim Real Bad-Case Autopsy (`with QSA Block + 256-Expert MoE Routing Forensics`)!

Compares 10 Zero-Trick Arms at identical sparse KV budget (`token_budget = 32` = `4` interior 4-tok blocks +
`4` sink + `12` local = `0.69%` KV ratio, strictly identical `[Ng, 128]` index cache):
  1. `1_Dense_Oracle_BF16`
  2. `2_GDN_Only_Control`
  3. `3_Official_Qwen4_BF16`
  4. `4_Ctrl_SameBudget_OffArch_BF16` (Matched calibration data/steps/capacity keeping Official QSA architecture)
  5. `5_Ours_HotRepair_QSA_Only_BF16` (Ablation: Geometric HotRepair-QSA without MoE router alignment)
  6. `6_Ours_HotRepair_Joint_BF16`    (Full: Geometric HotRepair-QSA + MoE Router Bias & Truncation Alignment)
  7. `7_Official_Qwen4_FP4`
  8. `8_Ours_HotRepair_Joint_FP4`
  9. `9_Official_Qwen4_INT2`
 10. `10_Ours_HotRepair_Joint_INT2`
"""
from __future__ import annotations
import sys
import os

import pyarrow.parquet as pq
import json, math, os, sys, time, types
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
Q4_CACHE = EXP_ROOT / "qwen4_35b_local_cache"
Q35_4B_CACHE = EXP_ROOT / "qwen3_5_4b_cache"
JOINT_CKPT = OUT_DIR / "ckpt_hotrepair_qsa_moe_joint.pt"
OUT_JSON = OUT_DIR / "results_stage4_qwen4_hotrepair_200q_and_badcases.json"

_SELF_DIR = Path(__file__).resolve().parent
_REPO_SRC = Path(__file__).resolve().parents[2] / "src"
for _p in (str(_SELF_DIR), str(_REPO_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qwen4_local_engine import Qwen4LocalEngine, build_ple_hash_spec, DEVICE
from qwen4_batched_repl_engine import apply_rope_pos_tensor
from eval_general_mmlu_humaneval import _run_moe_with_bias, gdn_chunk_from_init, load_joint_hotrepair_into_engine
from qwen4_eval_helpers import build_fda_5doc_bundles, build_hotpot_hard_bundles
_SELF_DIR = Path(__file__).resolve().parent
_REPO_SRC = Path(__file__).resolve().parents[2] / "src"
for _p in (str(_SELF_DIR), str(_REPO_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from biasfree.quantization import hadamard_transform, quant_fp4_ue8m0, quant_int2_ue8m0
from build_hard_large_n_benchmarks import (
    build_hard_292_benchmark_suite,
    exact_mcnemar_pvalue,
    normalize_ans,
    paired_bootstrap_ci_and_p,
    score_qa,
)


@torch.inference_mode()
def generate_hotrepair_fused(
    engine: Qwen4LocalEngine,
    tok,
    prefix_ids: list[int],
    base_cache: list[dict],
    query_ids_list: list[list[int]],
    arms: list[tuple[str, str, str]],
    ctrl_qsa: dict,
    ours_qsa: dict,
    moe_cal,
    token_budget: int = 32,
    max_new_tokens: int = 7,
    b_step: int = 5,
) -> dict[str, list[str]]:
    if len(arms) > 5:
        merged: dict[str, list[str]] = {}
        for a0 in range(0, len(arms), 5):
            sub = generate_hotrepair_fused(
                engine, tok, prefix_ids, base_cache, query_ids_list,
                arms=arms[a0 : a0 + 5], ctrl_qsa=ctrl_qsa, ours_qsa=ours_qsa, moe_cal=moe_cal,
                token_budget=token_budget, max_new_tokens=max_new_tokens, b_step=b_step,
            )
            merged.update(sub)
        return merged

    A = len(arms)
    P = len(prefix_ids)
    Ng = P // 4
    g_bud = max(2, (token_budget - 16) // 4)
    cos_p, sin_p = engine.get_cos_sin(P, 0)

    pref_k = []
    for _, md, qm in arms:
        d_l = {}
        if md not in ("dense_oracle", "gdn_only"):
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
                elif md in ("ours_qsa_only", "ours_joint_qsa_moe"):
                    d_l[li] = ours_qsa[li].encode_prefix_keys(xp, qm)
        pref_k.append(d_l)

    all_out: dict[str, list[str]] = {nm: [] for nm, _, _ in arms}

    for q0 in range(0, len(query_ids_list), b_step):
        q_sub = query_ids_list[q0 : q0 + b_step]
        B = len(q_sub)
        AB = A * B
        lens_B = [len(q) for q in q_sub]
        L_max = max(lens_B)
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
                    "kr_pref": lc["kr"][0],
                    "vp_pref": lc["vp"][0],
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
                valid_mask = valid_step0
                pos_mat = pos_step0
                L_in = L_max
                ple_B = torch.zeros((B, L_in, 2048), dtype=torch.bfloat16, device=DEVICE)
                for b in range(B):
                    lb = lens_B[b]
                    ple_B[b, L_in - lb :, :] = engine.lookup_ple_embeddings(hist_lists[b])[0, -lb:, :]
                ple_emb = ple_B.repeat(A, 1, 1)
            else:
                cur_tok = torch.tensor([[nxt_list[ab]] for ab in range(AB)], dtype=torch.long)
                valid_mask = torch.ones((AB, 1), dtype=torch.bool, device=DEVICE)
                pos_mat = cur_pos_vec.unsqueeze(1)
                L_in = 1
                ple_emb = torch.zeros((AB, 1, 2048), dtype=torch.bfloat16, device=DEVICE)
                for ab in range(AB):
                    hist_lists[ab].append(nxt_list[ab])
                    hist_lists[ab] = hist_lists[ab][-4:]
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
                            po_b, nt_b = engine.run_ple_layer1(
                                hyper_x[b : b + 1, L_in - lb :, :], ple_emb[b : b + 1, L_in - lb :, :], ld["ple"], conv_tail=st["ple_tail"][b : b + 1]
                            )
                            ple_out_B[b, L_in - lb :, :] = po_b[0]
                            tails_B.append(nt_b)
                        ple_out = ple_out_B.repeat(A, 1, 1)
                        st["ple_tail"] = torch.cat(tails_B, dim=0).repeat(A, 1, 1)
                    else:
                        ple_out, st["ple_tail"] = engine.run_ple_layer1(hyper_x, ple_emb, ld["ple"], conv_tail=st["ple_tail"])
                    hyper_x = hyper_x + ple_out

                x_in, hyper_orig, inj_w = engine.apply_hc(hyper_x, ld["attn_hc"])
                if ld["type"] == "linear_attention":
                    g = ld["gdn"]
                    mq_all = F.linear(x_in, g["qkv"]).transpose(1, 2)
                    z = F.linear(x_in, g["z"]).view(AB, L_in, 32, 128)
                    beta = torch.sigmoid(F.linear(x_in, g["b"]).float()).transpose(1, 2)
                    dec = (-g["A_log"].exp() * F.softplus(F.linear(x_in, g["a"]).float() + g["dt_bias"])).transpose(1, 2)
                    S = st["S"]; c_state = st["conv"]
                    if L_in == 1:
                        w_conv = g["conv"].squeeze(1)
                        vm = valid_mask[:, 0]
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

                    x_v = x_in.view(A, B, L_in, 2048)
                    p_v = pos_mat.view(A, B, L_in)
                    masks_a, scales_a = [], []
                    for a_i, (_, md, qm) in enumerate(arms):
                        if md == "dense_oracle":
                            m_i = torch.ones((B, L_in, P), dtype=torch.bool, device=DEVICE)
                        else:
                            m_i = torch.zeros((B, L_in, P), dtype=torch.bool, device=DEVICE)
                            m_i[:, :, :4] = True
                            m_i[:, :, max(0, P - 12) :] = True
                            if md != "gdn_only":
                                if md == "official_qsa":
                                    iq_p, _ = torch.split(F.linear(x_v[a_i], at["iqk_proj"]), [512, 128], dim=-1)
                                    qu = apply_rope_pos_tensor(engine.rms_1plus(iq_p.view(B, L_in, 4, 128), at["iq_norm"]), p_v[a_i], engine.inv_freq).float()
                                    if qm in ("fp4", "int2"): qu = hadamard_transform(qu)
                                    sc = F.relu(torch.einsum("blhd,gd->blhg", qu, pref_k[a_i][li]) / math.sqrt(128.0)).sum(-2)
                                elif md == "ctrl_offarch":
                                    sc = ctrl_qsa[li].score_queries(x_v[a_i], p_v[a_i], pref_k[a_i][li], qm)
                                elif md in ("ours_qsa_only", "ours_joint_qsa_moe"):
                                    sc = ours_qsa[li].score_queries(x_v[a_i], p_v[a_i], pref_k[a_i][li], qm)
                                tg = sc[:, :, 1 : Ng - 3].topk(g_bud, dim=-1).indices + 1  # PURE Top-K! ZERO post-processing!
                                m_i.scatter_(2, (tg.unsqueeze(-1) * 4 + torch.arange(4, device=DEVICE)).reshape(B, L_in, -1), True)
                        masks_a.append(m_i)
                        if md == "ours_joint_qsa_moe":
                            scales_a.append((1.0 + moe_cal.attn_scale_delta[str(li)]).view(1, 16, 1, 1).expand(B, -1, -1, -1))
                        else:
                            scales_a.append(torch.ones((B, 16, 1, 1), device=DEVICE))
                    M_pref = torch.cat(masks_a, dim=0)
                    sc_mul = torch.cat(scales_a, dim=0).to(vp.dtype)

                    qb = qr.float().view(AB, 2, 8, L_in, 256)
                    q_sidx = torch.arange(L_suf - L_in, L_suf, device=DEVICE)[None, :, None]
                    k_sidx = torch.arange(0, L_suf, device=DEVICE)[None, None, :]
                    m_suf_all = st["suf_valid"][:, None, :] & (k_sidx <= q_sidx)
                    ao_chunks = []
                    for r0 in range(0, AB, 2):
                        r1 = min(AB, r0 + 2)
                        lg_pref = (torch.einsum("bhgqd,hkd->bhgqk", qb[r0:r1], st["kr_pref"].float()) / 16.0).masked_fill(~M_pref[r0:r1, None, None, :, :], float("-inf"))
                        lg_suf = (torch.einsum("bhgqd,bhkd->bhgqk", qb[r0:r1], st["kr_suf"][r0:r1].float()) / 16.0).masked_fill(~m_suf_all[r0:r1, None, None, :, :], float("-inf"))
                        pr_c = F.softmax(torch.cat([lg_pref, lg_suf], dim=-1), dim=-1).to(vp.dtype)
                        ao_c = torch.einsum("bhgqk,hkd->bhgqd", pr_c[..., :P], st["vp_pref"]) + torch.einsum("bhgqk,bhkd->bhgqd", pr_c[..., P:], st["vp_suf"][r0:r1])
                        ao_chunks.append(ao_c)
                    ao = (torch.cat(ao_chunks, dim=0).reshape(AB, 16, L_in, 256) * sc_mul).transpose(1, 2).contiguous().view(AB, L_in, 4096)
                    attn_out = F.linear(ao * torch.sigmoid(gate.reshape(AB, L_in, 4096)), at["o_proj"])

                hyper_x = hyper_orig + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
                x_mlp_in, hyper_orig2, inj_w2 = engine.apply_hc(hyper_x, ld["mlp_hc"])
                if li in engine.qsa_layer_ids and any(md == "ours_joint_qsa_moe" for _, md, _ in arms):
                    rb = torch.zeros((A, B, L_in, 256), dtype=torch.float32, device=DEVICE)
                    for a_i, (_, md, _) in enumerate(arms):
                        if md == "ours_joint_qsa_moe":
                            rb[a_i] = moe_cal.delta_router_bias[str(li)].view(1, 1, 256)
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
            torch.mps.synchronize()
            torch.mps.empty_cache()

    return all_out


@torch.inference_mode()
def dissect_repaired_badcase(
    engine: Qwen4LocalEngine,
    tok,
    prefix_ids: list[int],
    base_cache: list[dict],
    q_ids: list[int],
    gold_ans: str,
    ours_qsa: dict,
    moe_cal,
    token_budget: int,
) -> dict:
    """Runs 1 fast 3-row Step-0 forensic pass (`[Dense, Official, OursJoint]`) on a repaired Bad Case,
    recording exact selected 4-token blocks (hijacker vs gold) AND 256-Expert MoE Top-8 Agreement %!
    """
    P = len(prefix_ids); Ng = P // 4; L_q = len(q_ids)
    g_bud = max(2, (token_budget - 16) // 4)
    cos_p, sin_p = engine.get_cos_sin(P, 0)

    ans_n = normalize_ans(gold_ans)
    gold_blks = []
    for g in range(1, Ng - 3):
        if ans_n in normalize_ans(tok.decode(prefix_ids[max(0, 4 * g - 2) : min(P, 4 * (g + 1) + 2)])):
            gold_blks.append(g)

    # Row 0 = Dense, Row 1 = Official Sparse, Row 2 = Ours Joint Hot-Repair
    t_cpu = torch.tensor([q_ids] * 3, dtype=torch.long)
    x_emb = F.embedding(t_cpu, engine.embed_w).to(DEVICE, dtype=torch.bfloat16)
    ple_emb = engine.lookup_ple_embeddings(prefix_ids[-2:] + q_ids)[:, -L_q:, :].expand(3, -1, -1).contiguous()
    pos_mat = torch.arange(P, P + L_q, device=DEVICE).unsqueeze(0).expand(3, -1)
    hyper_x = x_emb.repeat(1, 1, 4)

    layers_trace = {}
    for li, ld in enumerate(engine.layers):
        st = base_cache[li]
        if ld["ple"] is not None:
            po, _ = engine.run_ple_layer1(hyper_x, ple_emb, ld["ple"], conv_tail=st["ple_tail"].expand(3, -1, -1))
            hyper_x = hyper_x + po
        x_in, hyper_orig, inj_w = engine.apply_hc(hyper_x, ld["attn_hc"])

        if ld["type"] == "linear_attention":
            g = ld["gdn"]
            mq = F.linear(x_in, g["qkv"]).transpose(1, 2)
            cat_q = torch.cat([st["conv"].expand(3, -1, -1), mq], dim=-1)
            mout = F.silu(F.conv1d(cat_q, g["conv"], groups=8192)).transpose(1, 2)
            qg, kg, vg = torch.split(mout, [2048, 2048, 4096], dim=-1)
            qg = qg.view(3, L_q, 16, 128).repeat_interleave(2, 2).transpose(1, 2).float()
            kg = kg.view(3, L_q, 16, 128).repeat_interleave(2, 2).transpose(1, 2).float()
            vg = vg.view(3, L_q, 32, 128).transpose(1, 2).float()
            qg = qg * torch.rsqrt(qg.pow(2).sum(-1, keepdim=True) + 1e-6) / math.sqrt(128.0)
            kg = kg * torch.rsqrt(kg.pow(2).sum(-1, keepdim=True) + 1e-6)
            z = F.linear(x_in, g["z"]).view(3, L_q, 32, 128)
            beta = torch.sigmoid(F.linear(x_in, g["b"]).float()).transpose(1, 2)
            dec = (-g["A_log"].exp() * F.softplus(F.linear(x_in, g["a"]).float() + g["dt_bias"])).transpose(1, 2)
            outs, _ = gdn_chunk_from_init(qg, kg, vg, dec, beta, st["S"].expand(3, -1, -1, -1), valid_mask=None, chunk_size=32)
            cf = outs.transpose(1, 2).contiguous().reshape(-1, 128)
            cf = (cf * torch.rsqrt(cf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x_in.dtype).float() * g["norm_w"] * torch.sigmoid(z.float().reshape(-1, 128))
            attn_out = F.linear(cf.to(x_in.dtype).view(3, L_q, 4096), g["out"])
            hyper_x = hyper_orig + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
            x_mlp_in, hyper_orig2, inj_w2 = engine.apply_hc(hyper_x, ld["mlp_hc"])
            mlp_out = engine.run_moe_mlp(x_mlp_in.reshape(1, 3 * L_q, 2048), ld).view(3, L_q, 2048)
            hyper_x = hyper_orig2 + (mlp_out.unsqueeze(-2) * inj_w2.unsqueeze(-1)).flatten(-2)
        else:
            at = ld["attn"]
            xp = st["x_pref"]
            qr_raw, gate = torch.chunk(F.linear(x_in, at["q_proj"]).view(3, L_q, 16, 512), 2, dim=-1)
            qp = engine.rms_1plus(qr_raw, at["q_norm"]).transpose(1, 2)
            kp = engine.rms_1plus(F.linear(x_in, at["k_proj"]).view(3, L_q, 2, 256), at["k_norm"]).transpose(1, 2)
            vp = F.linear(x_in, at["v_proj"]).view(3, L_q, 2, 256).transpose(1, 2)
            qr = apply_rope_pos_tensor(qp.transpose(1, 2), pos_mat, engine.inv_freq).transpose(1, 2)
            kr = apply_rope_pos_tensor(kp.transpose(1, 2), pos_mat, engine.inv_freq).transpose(1, 2)

            # Row 0: Dense
            m0 = torch.ones((1, L_q, P), dtype=torch.bool, device=DEVICE)
            # Row 1: Official QSA
            _, ik_p = torch.split(F.linear(xp[: Ng * 4], at["iqk_proj"]), [512, 128], dim=-1)
            ik_g = engine.apply_p_rope(engine.rms_1plus(ik_p.float().view(Ng, 4, 128).mean(1).to(xp.dtype), at["ik_norm"]), cos_p[: Ng * 4 : 4], sin_p[: Ng * 4 : 4]).float()
            iq_1, _ = torch.split(F.linear(x_in[1:2], at["iqk_proj"]), [512, 128], dim=-1)
            qu_1 = apply_rope_pos_tensor(engine.rms_1plus(iq_1.view(1, L_q, 4, 128), at["iq_norm"]), pos_mat[1:2], engine.inv_freq).float()
            sc_off = F.relu(torch.einsum("blhd,gd->blhg", qu_1, ik_g) / math.sqrt(128.0)).sum(-2)
            tg_off = sc_off[:, :, 1 : Ng - 3].topk(g_bud, dim=-1).indices + 1
            m1 = torch.zeros((1, L_q, P), dtype=torch.bool, device=DEVICE); m1[:, :, :4] = True; m1[:, :, P - 12 :] = True
            m1.scatter_(2, (tg_off.unsqueeze(-1) * 4 + torch.arange(4, device=DEVICE)).reshape(1, L_q, -1), True)

            # Row 2: Ours HotRepair-QSA
            ck_ours = ours_qsa[li].encode_prefix_keys(xp, "bf16")
            sc_ours = ours_qsa[li].score_queries(x_in[2:3], pos_mat[2:3], ck_ours, "bf16")
            tg_ours = sc_ours[:, :, 1 : Ng - 3].topk(g_bud, dim=-1).indices + 1
            m2 = torch.zeros((1, L_q, P), dtype=torch.bool, device=DEVICE); m2[:, :, :4] = True; m2[:, :, P - 12 :] = True
            m2.scatter_(2, (tg_ours.unsqueeze(-1) * 4 + torch.arange(4, device=DEVICE)).reshape(1, L_q, -1), True)

            M_p = torch.cat([m0, m1, m2], dim=0)
            qb = qr.float().view(3, 2, 8, L_q, 256)
            cm_s = torch.ones((L_q, L_q), dtype=torch.bool, device=DEVICE).triu(1)
            lg_p = (torch.einsum("bhgqd,hkd->bhgqk", qb, st["kr"][0].float()) / 16.0).masked_fill(~M_p[:, None, None, :, :], float("-inf"))
            lg_s = (torch.einsum("bhgqd,bhkd->bhgqk", qb, kr.float()) / 16.0).masked_fill(cm_s[None, None, None, :, :], float("-inf"))
            pr = F.softmax(torch.cat([lg_p, lg_s], dim=-1), dim=-1).to(vp.dtype)
            ao = (torch.einsum("bhgqk,hkd->bhgqd", pr[..., :P], st["vp"][0]) + torch.einsum("bhgqk,bhkd->bhgqd", pr[..., P:], vp)).reshape(3, 16, L_q, 256)
            sc_vec = torch.ones((3, 16, 1, 1), dtype=vp.dtype, device=DEVICE)
            sc_vec[2] = (1.0 + moe_cal.attn_scale_delta[str(li)]).view(16, 1, 1).to(vp.dtype)
            ao = (ao * sc_vec).transpose(1, 2).contiguous().view(3, L_q, 4096)
            attn_out = F.linear(ao * torch.sigmoid(gate.reshape(3, L_q, 4096)), at["o_proj"])

            hyper_x = hyper_orig + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
            x_mlp_in, hyper_orig2, inj_w2 = engine.apply_hc(hyper_x, ld["mlp_hc"])

            rb = torch.zeros((3, L_q, 256), dtype=torch.float32, device=DEVICE)
            rb[2] = moe_cal.delta_router_bias[str(li)].view(1, 256)

            # Inspect exact Top-8 MoE experts at `LastTok` (`-1`)!
            r_last = F.linear(x_mlp_in[:, -1, :], ld["router_w"]).float() + rb[:, -1, :]  # [3, 256]
            t8 = r_last.topk(8, dim=-1).indices  # [3, 8]
            dn_set = set(t8[0].tolist())
            moe_off_agree = round(len(dn_set & set(t8[1].tolist())) / 8.0 * 100.0, 1)
            moe_ours_agree = round(len(dn_set & set(t8[2].tolist())) / 8.0 * 100.0, 1)

            if li in (15, 19, 23, 27, 31, 35):
                ob = tg_off[0, -1].tolist()
                ub = tg_ours[0, -1].tolist()
                layers_trace[f"L{li}"] = {
                    "official_blocks": [{"g": g, "txt": tok.decode(prefix_ids[4 * g : 4 * (g + 1)])} for g in ob],
                    "ours_blocks": [{"g": g, "txt": tok.decode(prefix_ids[4 * g : 4 * (g + 1)])} for g in ub],
                    "moe_top8_agree_with_dense_pct": {"official_sparse": moe_off_agree, "ours_hotrepair_joint": moe_ours_agree},
                    "moe_top8_experts": {
                        "dense": t8[0].tolist(),
                        "official_sparse": t8[1].tolist(),
                        "ours_hotrepair_joint": t8[2].tolist(),
                    },
                }

            mlp_out = _run_moe_with_bias(engine, x_mlp_in.reshape(3 * L_q, 2048), ld, rb.reshape(3 * L_q, 256)).view(3, L_q, 2048)
            hyper_x = hyper_orig2 + (mlp_out.unsqueeze(-2) * inj_w2.unsqueeze(-1)).flatten(-2)

    return {"gold_blocks": gold_blks[:8], "layers": layers_trace}


def refresh_ple_mmap(engine: Qwen4LocalEngine) -> None:
    """Releases `model-00001..00003` mmap resident pages back to macOS after each bundle so unified RAM never swaps!"""
    import gc
    from safetensors import safe_open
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


def summarize_suite(sc_m: dict, ht_m: dict, dg_sc_m: dict, dg_ht_m: dict, dist_m: dict | None = None) -> dict:
    n_all = len(next(iter(sc_m.values())))
    n_dg = len(next(iter(dg_sc_m.values())))
    arms_out = {}
    for k in sc_m:
        arr = np.asarray(sc_m[k], dtype=np.float64)
        dg = np.asarray(dg_sc_m[k], dtype=np.float64) if n_dg > 0 else np.zeros(1)
        d = {
            "n": n_all,
            "score_mean": round(float(arr.mean()), 2),
            "score_se": round(float(arr.std(ddof=1) / np.sqrt(max(1, n_all))), 2) if n_all > 1 else 0.0,
            "hit_pct": round(float(np.mean(ht_m[k]) * 100.0), 2),
            "dense_grounded_n": n_dg,
            "dense_grounded_hit_pct": round(float(np.mean(dg_ht_m[k]) * 100.0), 2) if n_dg > 0 else 0.0,
            "dense_grounded_score": round(float(dg.mean()), 2),
        }
        if dist_m and dist_m.get(k):
            d["distractor_copy_err_pct"] = round(float(np.mean(dist_m[k])), 2)
        arms_out[k] = d

    pairs = [
        ("Joint_BF16_vs_Official_BF16", "3_Official_Qwen4_BF16", "6_Ours_HotRepair_Joint_BF16"),
        ("Joint_BF16_vs_SameBudget_Ctrl_BF16", "4_Ctrl_SameBudget_OffArch_BF16", "6_Ours_HotRepair_Joint_BF16"),
        ("Joint_BF16_vs_QSA_Only_BF16", "5_Ours_HotRepair_QSA_Only_BF16", "6_Ours_HotRepair_Joint_BF16"),
        ("Joint_FP4_vs_Official_FP4", "7_Official_Qwen4_FP4", "8_Ours_HotRepair_Joint_FP4"),
        ("Joint_FP4_vs_Official_BF16", "3_Official_Qwen4_BF16", "8_Ours_HotRepair_Joint_FP4"),
        ("Joint_INT2_vs_Official_INT2", "9_Official_Qwen4_INT2", "10_Ours_HotRepair_Joint_INT2"),
    ]
    tests = {}
    for nm, a, b in pairs:
        t = paired_bootstrap_ci_and_p(sc_m[a], sc_m[b])
        t["hit_delta_pct"] = round(float((np.mean(ht_m[b]) - np.mean(ht_m[a])) * 100.0), 2)
        t["mcnemar_p"] = round(exact_mcnemar_pvalue(ht_m[a], ht_m[b]), 8)
        if n_dg >= 4:
            tdg = paired_bootstrap_ci_and_p(dg_sc_m[a], dg_sc_m[b])
            tdg["hit_delta_pct"] = round(float((np.mean(dg_ht_m[b]) - np.mean(dg_ht_m[a])) * 100.0), 2)
            tdg["mcnemar_p"] = round(exact_mcnemar_pvalue(dg_ht_m[a], dg_ht_m[b]), 8)
            t["dense_grounded"] = tdg
        tests[nm] = t
    return {"n_total": n_all, "n_dense_grounded": n_dg, "arms": arms_out, "paired_tests": tests}


def main():
    t0 = time.time()
    tok_dir = Q4_CACHE if (Q4_CACHE / "tokenizer_config.json").exists() else Q35_4B_CACHE
    tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    tc = json.loads((Q4_CACHE / "official_config.json").read_text())["text_config"]
    suite = build_hard_292_benchmark_suite(tok)
    fda5_bundles = build_fda_5doc_bundles(tok, n_bundles=3, P_ctx=4608)
    hp_bundles = build_hotpot_hard_bundles(tok, n_bundles=4, q_per_bundle=10, P_ctx=4608)

    engine = Qwen4LocalEngine(build_ple_hash_spec(tc), {})
    ctrl_qsa, ours_qsa, moe_cal = load_joint_hotrepair_into_engine(engine, JOINT_CKPT)

    TOKEN_BUDGET = 32  # g_bud = 4 interior 4-tok blocks + 4 sink + 12 local = 32 tokens (`0.69%` KV ratio!)
    arms = [
        ("1_Dense_Oracle_BF16", "dense_oracle", "bf16"),
        ("2_GDN_Only_Control", "gdn_only", "bf16"),
        ("3_Official_Qwen4_BF16", "official_qsa", "bf16"),
        ("4_Ctrl_SameBudget_OffArch_BF16", "ctrl_offarch", "bf16"),
        ("5_Ours_HotRepair_QSA_Only_BF16", "ours_qsa_only", "bf16"),
        ("6_Ours_HotRepair_Joint_BF16", "ours_joint_qsa_moe", "bf16"),
        ("7_Official_Qwen4_FP4", "official_qsa", "fp4"),
        ("8_Ours_HotRepair_Joint_FP4", "ours_joint_qsa_moe", "fp4"),
        ("9_Official_Qwen4_INT2", "official_qsa", "int2"),
        ("10_Ours_HotRepair_Joint_INT2", "ours_joint_qsa_moe", "int2"),
    ]

    swde_bundles = suite["Public_FDA_SWDE_HTML"][3:6]                                                           # 30
    hop3_bundles = [{"prefix_ids": b["prefix_ids"], "queries": b["queries"][:10]} for b in suite["Hard_3Hop_Compositional"][:2]]  # 20
    code_bundles = [{"prefix_ids": b["prefix_ids"], "queries": b["queries"][:15]} for b in suite["Hard_Indented_RepoCode"][:2]]   # 30
    k4_bundles = [{"prefix_ids": b["prefix_ids"], "queries": b["queries"][:25]} for b in suite["Hard_K4_MultiConstraint"][:2]]    # 50

    eval_plan = [
        ("Official_SWDE_RawHTML", swde_bundles),                   # N = 30
        ("Official_FDA_510k_MultiDoc", fda5_bundles),              # N = 30
        ("Official_HotpotQA_Hard", hp_bundles),                    # N = 40
        ("Hard_K4_MultiConstraint", k4_bundles),                   # N = 50
        ("Hard_RepoCode_and_3Hop", code_bundles + hop3_bundles),   # N = 50
    ]

    payload = {
        "experiment": "Stage 4: Zero-Trick Domain-Invariant Hot-Repair (`QSA Geometric Head + MoE Router Alignment`) on 40-Layer Qwen4-35B-A3B",
        "token_budget": TOKEN_BUDGET,
        "interior_blocks": (TOKEN_BUDGET - 16) // 4,
        "sparse_kv_ratio_pct": round(TOKEN_BUDGET / 4608.0 * 100.0, 3),
        "benchmarks": {},
        "repaired_badcase_autopsies": [],
    }

    pool_sc = {a[0]: [] for a in arms}
    pool_ht = {a[0]: [] for a in arms}
    pool_dg_sc = {a[0]: [] for a in arms}
    pool_dg_ht = {a[0]: [] for a in arms}

    for bname, blist in eval_plan:
        sc_m = {a[0]: [] for a in arms}
        ht_m = {a[0]: [] for a in arms}
        dg_sc_m = {a[0]: [] for a in arms}
        dg_ht_m = {a[0]: [] for a in arms}
        dist_m = {a[0]: [] for a in arms}
        nq_tot = sum(len(b["queries"]) for b in blist)
        print(f"\n==================== [{bname}] Evaluating N={nq_tot} ({len(blist)} Prefills, budget={TOKEN_BUDGET}) ====================", flush=True)

        for bi, bnd in enumerate(blist):
            t_b = time.time()
            p_ids = bnd["prefix_ids"]
            qs = bnd["queries"]
            max_nt = min(8, max(q.get("max_new_tokens", 7) for q in qs))
            strict = qs[0].get("strict_exact", False)

            p_cache = engine.prefill_prefix(p_ids)
            preds_by_arm = generate_hotrepair_fused(
                engine, tok, p_ids, p_cache, [q["query_ids"] for q in qs],
                arms=arms, ctrl_qsa=ctrl_qsa, ours_qsa=ours_qsa, moe_cal=moe_cal,
                token_budget=TOKEN_BUDGET, max_new_tokens=max_nt, b_step=3,
            )

            for qi, q in enumerate(qs):
                _, d_ok = score_qa(preds_by_arm["1_Dense_Oracle_BF16"][qi], q["answers"], strict_exact=strict)
                for anm, _, _ in arms:
                    pr = preds_by_arm[anm][qi]
                    sc, h_bin = score_qa(pr, q["answers"], strict_exact=strict)
                    sc_m[anm].append(sc); ht_m[anm].append(h_bin)
                    pool_sc[anm].append(sc); pool_ht[anm].append(h_bin)
                    if d_ok == 1:
                        dg_sc_m[anm].append(sc); dg_ht_m[anm].append(h_bin)
                        pool_dg_sc[anm].append(sc); pool_dg_ht[anm].append(h_bin)
                    if q.get("distractors"):
                        dh = 100.0 if (h_bin == 0 and score_qa(pr, q["distractors"], strict_exact=True)[1] == 1) else 0.0
                        dist_m[anm].append(dh)

                if d_ok == 1:
                    _, off_ok = score_qa(preds_by_arm["3_Official_Qwen4_BF16"][qi], q["answers"], strict_exact=strict)
                    _, jnt_ok = score_qa(preds_by_arm["6_Ours_HotRepair_Joint_BF16"][qi], q["answers"], strict_exact=strict)
                    if off_ok == 0 and jnt_ok == 1 and len(payload["repaired_badcase_autopsies"]) < 32:
                        q_txt = q.get("question", tok.decode(q["query_ids"]).split("<|im_end|>")[0].strip())
                        aut = dissect_repaired_badcase(engine, tok, p_ids, p_cache, q["query_ids"], q["answers"][0], ours_qsa, moe_cal, TOKEN_BUDGET)
                        payload["repaired_badcase_autopsies"].append({
                            "benchmark": bname,
                            "question": q_txt,
                            "gold": q["answers"][0],
                            "dense_bf16": preds_by_arm["1_Dense_Oracle_BF16"][qi],
                            "official_bf16": preds_by_arm["3_Official_Qwen4_BF16"][qi],
                            "ctrl_offarch_bf16": preds_by_arm["4_Ctrl_SameBudget_OffArch_BF16"][qi],
                            "ours_qsa_only_bf16": preds_by_arm["5_Ours_HotRepair_QSA_Only_BF16"][qi],
                            "ours_joint_qsa_moe_bf16": preds_by_arm["6_Ours_HotRepair_Joint_BF16"][qi],
                            "official_fp4": preds_by_arm["7_Official_Qwen4_FP4"][qi],
                            "ours_joint_fp4": preds_by_arm["8_Ours_HotRepair_Joint_FP4"][qi],
                            "official_int2": preds_by_arm["9_Official_Qwen4_INT2"][qi],
                            "ours_joint_int2": preds_by_arm["10_Ours_HotRepair_Joint_INT2"][qi],
                            "forensics": aut,
                        })
                        print(
                            f"  [REPAIRED BAD-CASE #{len(payload['repaired_badcase_autopsies'])} ({bname})] Gold={q['answers'][0]!r} | "
                            f"OffBF16={preds_by_arm['3_Official_Qwen4_BF16'][qi]!r} -> QSAOnly={preds_by_arm['5_Ours_HotRepair_QSA_Only_BF16'][qi]!r} -> JointBF16={preds_by_arm['6_Ours_HotRepair_Joint_BF16'][qi]!r}",
                            flush=True,
                        )

            del p_cache
            refresh_ple_mmap(engine)
            if DEVICE.type == "mps":
                torch.mps.synchronize(); torch.mps.empty_cache()

            print(
                f"  [{bname} {bi+1}/{len(blist)}] Hit%: Dense={np.mean(ht_m['1_Dense_Oracle_BF16'])*100:5.1f}% | Off={np.mean(ht_m['3_Official_Qwen4_BF16'])*100:5.1f}% | "
                f"Ctrl={np.mean(ht_m['4_Ctrl_SameBudget_OffArch_BF16'])*100:5.1f}% | QSAOnly={np.mean(ht_m['5_Ours_HotRepair_QSA_Only_BF16'])*100:5.1f}% -> JointBF16={np.mean(ht_m['6_Ours_HotRepair_Joint_BF16'])*100:5.1f}% | "
                f"FP4:{np.mean(ht_m['7_Official_Qwen4_FP4'])*100:4.1f}%->{np.mean(ht_m['8_Ours_HotRepair_Joint_FP4'])*100:4.1f}% | INT2:{np.mean(ht_m['9_Official_Qwen4_INT2'])*100:4.1f}%->{np.mean(ht_m['10_Ours_HotRepair_Joint_INT2'])*100:4.1f}% ({time.time()-t_b:.1f}s)",
                flush=True,
            )
            payload["benchmarks"][bname] = summarize_suite(sc_m, ht_m, dg_sc_m, dg_ht_m, dist_m)
            OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    N_all = len(pool_sc["1_Dense_Oracle_BF16"])
    N_dg = len(pool_dg_sc["1_Dense_Oracle_BF16"])
    overall = {}
    print(f"\n==================== [GLOBAL N={N_all} (Dense-Grounded N={N_dg}) SUMMARY] ====================", flush=True)
    for anm, _, _ in arms:
        arr = np.asarray(pool_sc[anm], dtype=np.float64)
        macro_hit = float(np.mean([payload["benchmarks"][bn]["arms"][anm]["hit_pct"] for bn in payload["benchmarks"]]))
        overall[anm] = {
            "n_total": N_all,
            "macro_5bench_hit_pct": round(macro_hit, 2),
            "pooled_hit_pct": round(float(np.mean(pool_ht[anm]) * 100.0), 2),
            "pooled_score_mean": round(float(arr.mean()), 2),
            "pooled_score_se": round(float(arr.std(ddof=1) / np.sqrt(N_all)), 2),
            "dense_grounded_n": N_dg,
            "dense_grounded_hit_pct": round(float(np.mean(pool_dg_ht[anm]) * 100.0), 2),
        }
        print(f"  {anm:32s}: MacroHit={macro_hit:6.2f}% | PooledHit={overall[anm]['pooled_hit_pct']:6.2f}% | DenseGroundedHit={overall[anm]['dense_grounded_hit_pct']:6.2f}%", flush=True)

    g_tests = {}
    for cname, bk, nk in [
        ("Global_Joint_BF16_vs_Official_BF16", "3_Official_Qwen4_BF16", "6_Ours_HotRepair_Joint_BF16"),
        ("Global_Joint_BF16_vs_SameBudget_Ctrl_BF16", "4_Ctrl_SameBudget_OffArch_BF16", "6_Ours_HotRepair_Joint_BF16"),
        ("Global_Joint_BF16_vs_QSA_Only_BF16", "5_Ours_HotRepair_QSA_Only_BF16", "6_Ours_HotRepair_Joint_BF16"),
        ("Global_Joint_FP4_vs_Official_FP4", "7_Official_Qwen4_FP4", "8_Ours_HotRepair_Joint_FP4"),
        ("Global_Joint_FP4_vs_Official_BF16", "3_Official_Qwen4_BF16", "8_Ours_HotRepair_Joint_FP4"),
        ("Global_Joint_INT2_vs_Official_INT2", "9_Official_Qwen4_INT2", "10_Ours_HotRepair_Joint_INT2"),
    ]:
        st = paired_bootstrap_ci_and_p(pool_sc[bk], pool_sc[nk])
        st["hit_delta_pct"] = round(float((np.mean(pool_ht[nk]) - np.mean(pool_ht[bk])) * 100.0), 2)
        st["mcnemar_p"] = round(exact_mcnemar_pvalue(pool_ht[bk], pool_ht[nk]), 10)
        st_dg = paired_bootstrap_ci_and_p(pool_dg_sc[bk], pool_dg_sc[nk])
        st_dg["hit_delta_pct"] = round(float((np.mean(pool_dg_ht[nk]) - np.mean(pool_dg_ht[bk])) * 100.0), 2)
        st_dg["mcnemar_p"] = round(exact_mcnemar_pvalue(pool_dg_ht[bk], pool_dg_ht[nk]), 10)
        st["dense_grounded"] = st_dg
        g_tests[cname] = st
        print(f"  [Test] {cname:42s}: HitΔ={st['hit_delta_pct']:+6.2f}% (p_mc={st['mcnemar_p']}) | DenseGrounded HitΔ={st_dg['hit_delta_pct']:+6.2f}% (p_mc={st_dg['mcnemar_p']})", flush=True)

    payload["overall"] = overall
    payload["global_hypothesis_tests"] = g_tests
    payload["elapsed_min"] = round((time.time() - t0) / 60.0, 2)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"\n[Stage 4 Complete in {payload['elapsed_min']} min -> {OUT_JSON.name}, Repaired Bad Cases = {len(payload['repaired_badcase_autopsies'])}]", flush=True)


if __name__ == "__main__":
    main()

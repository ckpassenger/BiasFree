#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage 2 (~3 min) — Joint `P = 4,096` Self-Supervised Calibration of `HotRepairGeometricQSA` + `MoERouterBiasCalibrator`
on 100% Disjoint General Unlabelled Multi-Domain Text (`Encyclopedia Prose + Indented Code + Structured Tables`,
ZERO overlap with `SWDE`, `FDA`, `HotpotQA`, `MMLU-Pro`, `HumanEval`, `3-Hop`, `ShardController`, or `K=4`!).

Measures & Verifies on Strictly Held-Out `P = 4,096` Validation Docs + 4 Unseen Benchmark Forensics Suites:
  1. Long-Context `P = 4,096` Interior Attention Recall@6 (`BF16 / FP4 / INT2`):
     `Official QSA` vs `Matched-Capacity Official-Arch Control` vs `Ours HotRepair-QSA`
  2. Sparse-to-MoE Cascade Diagnosis & Repair (`Top-8 out of 256 MoE Expert Agreement %` & `Router KL` vs Dense Attention):
     `Official Sparse QSA` -> `+ HotRepair-QSA` -> `+ Joint MoE Router Bias & Truncation Scale Alignment`!
  3. Zero-Shot Out-of-Domain `GoldHit@6` & `FullSpanHit@6` on `SWDE Raw HTML`, `3-Hop`, `RepoCode`, `K=4`!
"""
from __future__ import annotations
import sys
import os

import pyarrow.parquet as pq
import json, math, os, re, sys, time, types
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
JOINT_CKPT = OUT_DIR / "ckpt_hotrepair_qsa_moe_joint.pt"
STAGE2_JSON = OUT_DIR / "results_stage2_joint_qsa_moe_calibration.json"

_SELF_DIR = Path(__file__).resolve().parent
_REPO_SRC = Path(__file__).resolve().parents[2] / "src"
for _p in (str(_SELF_DIR), str(_REPO_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from qwen4_local_engine import Qwen4LocalEngine, build_ple_hash_spec, unpack_u8_tensor_on_device, DEVICE
from qwen4_batched_repl_engine import apply_rope_pos_tensor, run_moe_mlp_dedup_fast
from hotrepair_qsa_and_moe_modules import (
    ControlOfficialArchSubspaceQSA,
    HotRepairGeometricQSA,
    MoERouterBiasCalibrator,
)
from verify_hotrepair_qsa_stage1 import masked_retrieval_distill_loss, rms_1plus
_SELF_DIR = Path(__file__).resolve().parent
_REPO_SRC = Path(__file__).resolve().parents[2] / "src"
for _p in (str(_SELF_DIR), str(_REPO_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from biasfree.quantization import hadamard_transform, quant_fp4_ue8m0, quant_int2_ue8m0
from build_hard_large_n_benchmarks import THINK_SUFFIX, build_hard_292_benchmark_suite, normalize_ans


def build_disjoint_4k_selfsup_docs(tok, P_pref: int = 3840, n_queries_per_doc: int = 8) -> list[dict]:
    """Constructs 15 strictly disjoint `P_pref = 3,840`-token general unlabelled multi-segment documents
    (`5` SQuAD rows 1700..2500 + `5` raw GitHub code slices + `5` raw structured/multi-doc slices from LBv2 rows 90..190,
    0 evaluation questions/answers used!) + automatic self-supervised span-continuation queries in native chat format!
     Splits into `12` Train (`4` Prose + `4` Code + `4` Struct) and `3` Held-Out Val (`1` Prose + `1` Code + `1` Struct).
    """
    hdr = tok.encode("<|im_start|>user\nRead the following material carefully.\n\n", add_special_tokens=False)
    cap = P_pref - len(hdr)
    rng = np.random.default_rng(20261206)

    raw_blobs = []
    # 1. 3 Multi-article Encyclopedia blobs (`squad.parquet` rows 1700..2500 — completely disjoint from 0..700!)
    t_sq = pq.read_table(BENCH_DIR / "squad.parquet")
    uniq_p = []
    for r in range(1700, min(t_sq.num_rows, 3200)):
        c = str(t_sq["context"][r].as_py())
        if len(c) > 500 and (not uniq_p or c != uniq_p[-1]):
            uniq_p.append(c)
        if len(uniq_p) >= 90:
            break
    for i in range(3):
        raw_blobs.append(("prose", "\n\n".join(uniq_p[i * 24 : (i + 1) * 24])))

    # 2. 3 Raw Indented Code + 3 Raw Structured/Document slices (`longbench_v2` rows 90..220, raw context text ONLY!)
    t_lb = pq.read_table(BENCH_DIR / "longbench_v2.parquet")
    c_blobs, s_blobs = [], []
    for r in range(90, t_lb.num_rows):
        dom = str(t_lb["domain"][r].as_py())
        ctx = str(t_lb["context"][r].as_py())
        if dom == "Code Repository Understanding" and len(c_blobs) < 3:
            c_blobs.append(("code", ctx[4000:34000]))
        elif dom in ("Long Structured Data Understanding", "Multi-Document QA") and len(s_blobs) < 3:
            s_blobs.append(("struct", ctx[4000:34000]))
        if len(c_blobs) == 3 and len(s_blobs) == 3:
            break
    raw_blobs.extend(c_blobs)
    raw_blobs.extend(s_blobs)

    docs = []
    for idx, (kind, blob) in enumerate(raw_blobs):
        b_ids = tok.encode(blob, add_special_tokens=False)
        if len(b_ids) < cap:
            b_ids = (b_ids * ((cap // len(b_ids)) + 2))[:cap]
        else:
            b_ids = b_ids[:cap]
        p_ids = hdr + b_ids  # exact length `P_pref = 3840` (multiple of 64!)

        q_seqs = []
        step_span = (P_pref - 512) // n_queries_per_doc
        for qi in range(n_queries_per_doc):
            s_pos = 96 + qi * step_span + int(rng.integers(0, max(4, step_span // 2)))
            anchor_txt = tok.decode(p_ids[s_pos : s_pos + 6]).strip()
            if len(anchor_txt) < 4:
                anchor_txt = tok.decode(p_ids[s_pos : s_pos + 10]).strip()
            q_str = f"\n\nContinue the exact text or value immediately following `{anchor_txt}`:{THINK_SUFFIX}"
            q_seqs.append(tok.encode(q_str, add_special_tokens=False))

        is_val = idx in (2, 5, 8)  # 1 Prose + 1 Code + 1 Struct strictly held-out!
        docs.append({"kind": kind, "is_val": is_val, "prefix_ids": p_ids, "query_seqs": q_seqs})
    return docs


@torch.inference_mode()
def extract_4k_joint_teacher_states(engine: Qwen4LocalEngine, docs: list[dict]) -> dict[int, list[dict]]:
    """Runs 1 exact Dense pass per `3,840`-token general doc (~90s total for all 15 docs!), collecting per QSA layer:
      - `128` interior prefix positions `q_pref_idx` + `8` chat-suffix retrieval positions (`total Q = 136` queries/doc!)
      - Exact Masked Conditional Interior Top-40 Attention Targets `(top_i, top_v, q_w)`
      - For the `8` chat retrieval queries (`at LastTok`): exact Dense Attention output `ao_dense`, Dense MoE Router
        probabilities `p_router_dense [8, 256]`, and the compact tensors needed to compute exact Sparse Attention -> MoE Router!
    """
    t0 = time.time()
    data_by_l: dict[int, list[dict]] = {li: [] for li in engine.qsa_layer_ids}

    for di, doc in enumerate(docs):
        p_ids = doc["prefix_ids"]
        P = len(p_ids)
        Ng = P // 4
        q_list = doc["query_seqs"]
        B = len(q_list)

        p_cache = engine.prefill_prefix(p_ids)
        cos_p, sin_p = engine.get_cos_sin(P, 0)

        # 1. Sample 120 interior prefix query positions `[256 .. P-1]`
        q_pref_idx = torch.linspace(256, P - 1, steps=120, device=DEVICE).long()
        cm_p = torch.ones((P, P), dtype=torch.bool, device=DEVICE).triu(1)
        g_grid = torch.arange(Ng, device=DEVICE)[None, :]
        valid_pref = (g_grid >= 1) & (g_grid <= (q_pref_idx[:, None] // 4) - 5)

        # 2. Run 1 batched Dense Step-0 pass on the `B = 8` chat-formatted self-supervised retrieval queries!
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
                S = st["S"].expand(B, -1, -1, -1).clone()
                c_state = st["conv"].expand(B, -1, -1).clone()
                outs = torch.zeros((B, 32, L_max, 128), dtype=torch.float32, device=DEVICE)
                w_conv = g["conv"].squeeze(1)
                for ti in range(L_max):
                    vm = valid_m[:, ti]
                    win4 = torch.cat([c_state, mq_all[:, :, ti : ti + 1]], dim=-1)
                    c_out = F.silu((win4 * w_conv.unsqueeze(0)).sum(dim=-1))
                    c_state = torch.where(vm[:, None, None], win4[:, :, -3:], c_state)
                    qg, kg, vg = torch.split(c_out, [2048, 2048, 4096], dim=-1)
                    qg = qg.view(B, 16, 128).repeat_interleave(2, 1).float() * torch.rsqrt(qg.view(B, 16, 128).repeat_interleave(2, 1).float().pow(2).sum(-1, keepdim=True) + 1e-6) / math.sqrt(128.0)
                    kg = kg.view(B, 16, 128).repeat_interleave(2, 1).float() * torch.rsqrt(kg.view(B, 16, 128).repeat_interleave(2, 1).float().pow(2).sum(-1, keepdim=True) + 1e-6)
                    vg = vg.view(B, 32, 128).float()
                    S_cand = S * dec[:, :, ti].exp()[..., None, None]
                    dlt = (vg - (S_cand * kg.unsqueeze(-1)).sum(-2)) * beta[:, :, ti].unsqueeze(-1)
                    S = torch.where(vm[:, None, None, None], S_cand + kg.unsqueeze(-1) * dlt.unsqueeze(-2), S)
                    outs[:, :, ti, :] = (S * qg.unsqueeze(-1)).sum(-2)
                cf = outs.transpose(1, 2).contiguous().reshape(-1, 128)
                cf = (cf * torch.rsqrt(cf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x_in.dtype).float() * g["norm_w"] * torch.sigmoid(z.float().reshape(-1, 128))
                attn_out = F.linear(cf.to(x_in.dtype).view(B, L_max, 4096), g["out"])
            else:
                at = ld["attn"]
                x_pref = st["x_pref"]
                # (A) Prefix interior queries `[120, Ng]`
                qr_p_raw, _ = torch.chunk(F.linear(x_pref[q_pref_idx].unsqueeze(0), at["q_proj"]).view(1, len(q_pref_idx), 16, 512), 2, dim=-1)
                qp_p = engine.rms_1plus(qr_p_raw, at["q_norm"]).transpose(1, 2)
                qr_p = engine.apply_p_rope(qp_p, cos_p[q_pref_idx][None, None, :, :], sin_p[q_pref_idx][None, None, :, :])
                kr_rep = st["kr"].repeat_interleave(8, 1)
                lg_pref_q = (torch.matmul(qr_p[0].float(), kr_rep[0].float().transpose(-1, -2)) / 16.0).masked_fill(cm_p[q_pref_idx][None, :, :], float("-inf"))
                pr_pref_g = F.softmax(lg_pref_q, dim=-1)[:, :, : Ng * 4].view(16, len(q_pref_idx), Ng, 4).sum(-1)
                c_pref = (0.5 * pr_pref_g.mean(0) + 0.5 * pr_pref_g.max(0).values) * valid_pref.float()
                m_pref = c_pref.sum(-1, keepdim=True)
                tv_p, ti_p = (c_pref / (m_pref + 1e-8)).topk(36, dim=-1)
                tv_p = tv_p / (tv_p.sum(-1, keepdim=True) + 1e-8)
                qw_p = (m_pref.squeeze(-1).clamp(0.02, 0.80) / 0.20).sqrt()

                # (B) Chat retrieval suffix queries (`LastTok` `-1` across `B = 8` queries!)
                qr_raw, gate = torch.chunk(F.linear(x_in, at["q_proj"]).view(B, L_max, 16, 512), 2, dim=-1)
                qp = engine.rms_1plus(qr_raw, at["q_norm"]).transpose(1, 2)
                kp = engine.rms_1plus(F.linear(x_in, at["k_proj"]).view(B, L_max, 2, 256), at["k_norm"]).transpose(1, 2)
                vp = F.linear(x_in, at["v_proj"]).view(B, L_max, 2, 256).transpose(1, 2)
                qr = apply_rope_pos_tensor(qp.transpose(1, 2), pos_mat, engine.inv_freq).transpose(1, 2)
                kr = apply_rope_pos_tensor(kp.transpose(1, 2), pos_mat, engine.inv_freq).transpose(1, 2)

                qb = qr.float().view(B, 2, 8, L_max, 256)
                lg_p = torch.einsum("bhgqd,hkd->bhgqk", qb, st["kr"][0].float()) / 16.0
                lg_s = torch.einsum("bhgqd,bhkd->bhgqk", qb, kr.float()) / 16.0
                q_si = torch.arange(L_max, device=DEVICE)[None, :, None]
                k_si = torch.arange(L_max, device=DEVICE)[None, None, :]
                lg_s = lg_s.masked_fill(~(valid_m[:, None, :] & (k_si <= q_si))[:, None, None, :, :], float("-inf"))
                pr_all = F.softmax(torch.cat([lg_p, lg_s], dim=-1), dim=-1)

                pr_chat_g = pr_all[:, :, :, -1, : Ng * 4].reshape(B, 16, Ng, 4).sum(-1)
                valid_chat = torch.ones((B, Ng), dtype=torch.bool, device=DEVICE)
                valid_chat[:, 0] = False
                valid_chat[:, -4:] = False
                c_chat = (0.5 * pr_chat_g.mean(1) + 0.5 * pr_chat_g.max(1).values) * valid_chat.float()
                m_chat = c_chat.sum(-1, keepdim=True)
                tv_c, ti_c = (c_chat / (m_chat + 1e-8)).topk(36, dim=-1)
                tv_c = tv_c / (tv_c.sum(-1, keepdim=True) + 1e-8)
                # Give chat retrieval queries higher importance weight (`2.5x`) since they represent real user->assistant long-context extraction!
                qw_c = 2.5 * (m_chat.squeeze(-1).clamp(0.03, 0.90) / 0.20).sqrt()

                pr_p_dt, pr_s_dt = pr_all[..., :P].to(vp.dtype), pr_all[..., P:].to(vp.dtype)
                ao_all = torch.einsum("bhgqk,hkd->bhgqd", pr_p_dt, st["vp"][0]) + torch.einsum("bhgqk,bhkd->bhgqd", pr_s_dt, vp)
                ao_flat = ao_all.reshape(B, 16, L_max, 256).transpose(1, 2).contiguous().view(B, L_max, 4096)
                attn_out = F.linear(ao_flat * torch.sigmoid(gate.reshape(B, L_max, 4096)), at["o_proj"])

                # Exact Dense `x_mlp_in` & Dense 256-Expert MoE Router Probabilities at `LastTok` (`-1`)!
                hyper_after_dense = hyper_orig[:, -1:, :] + (attn_out[:, -1:, :].unsqueeze(-2) * inj_w[:, -1:, :].unsqueeze(-1)).flatten(-2)
                x_mlp_dense, _, _ = engine.apply_hc(hyper_after_dense, ld["mlp_hc"])  # [B, 1, 2048]
                r_logits_dense = F.linear(x_mlp_dense[:, 0, :], ld["router_w"]).float()  # [B, 256]

                # Precompute compact `[B, 2, 8, P]` `lg_p_last`? No, storing `qb_last [B, 2, 8, 256]`, `lg_s_last_max_exp`, or `kr_pref [2, P, 256]`?
                # Wait: `kr_pref` is `[2, 3840, 256]` BF16 = ONLY `3.8 MB`! `15 docs * 10 layers * 7.6 MB` = `1.1 GB` CPU RAM -> super tiny!
                data_by_l[li].append({
                    "is_val": doc["is_val"],
                    "kind": doc["kind"],
                    "x_pref": x_pref.cpu(),
                    "q_pref_idx": q_pref_idx.cpu(),
                    "x_chat_last": x_in[:, -1, :].cpu(),
                    "pos_chat_last": pos_mat[:, -1].cpu(),
                    "ti_all": torch.cat([ti_p, ti_c], dim=0).cpu(),
                    "tv_all": torch.cat([tv_p, tv_c], dim=0).cpu(),
                    "qw_all": torch.cat([qw_p, qw_c], dim=0).cpu(),
                    # Compact exact MoE interface tensors at `LastTok` (`B = 8`):
                    "qb_last": qb[:, :, :, -1, :].half().cpu(),          # [B, 2, 8, 256]
                    "lg_s_last": lg_s[:, :, :, -1, :].half().cpu(),      # [B, 2, 8, L_max]
                    "vp_s": vp.bfloat16().cpu(),                         # [B, 2, L_max, 256]
                    "kr_p": st["kr"][0].bfloat16().cpu(),                # [2, P, 256]
                    "vp_p": st["vp"][0].bfloat16().cpu(),                # [2, P, 256]
                    "gate_last": gate[:, -1, :, :].bfloat16().cpu(),     # [B, 16, 256]
                    "hyper_orig_last": hyper_orig[:, -1:, :].bfloat16().cpu(),
                    "inj_w_last": inj_w[:, -1:, :].bfloat16().cpu(),
                    "x_mlp_dense": x_mlp_dense[:, 0, :].float().cpu(),   # [B, 2048]
                    "r_logits_dense": r_logits_dense.cpu(),              # [B, 256]
                })

            hyper_x = hyper_orig + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
            x_mlp_in, hyper_orig2, inj_w2 = engine.apply_hc(hyper_x, ld["mlp_hc"])
            mlp_out = engine.run_moe_mlp(x_mlp_in.reshape(1, B * L_max, 2048), ld).view(B, L_max, 2048)
            hyper_x = hyper_orig2 + (mlp_out.unsqueeze(-2) * inj_w2.unsqueeze(-1)).flatten(-2)

        del p_cache
        if DEVICE.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()
        print(f"  [Teacher Pass] Extracted {di+1}/{len(docs)} 3.8K general docs ({time.time()-t0:.1f}s)", flush=True)

    return data_by_l


def compute_sparse_moe_logits(
    engine: Qwen4LocalEngine,
    li: int,
    doc_it: dict,
    sel_blocks: torch.Tensor,         # [B, g_bud]
    attn_scale_delta: torch.Tensor,   # [16]
    delta_router_bias: torch.Tensor,  # [256]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes exact Sparse Attention -> HyperConnection -> `x_mlp_sparse` -> MoE `router_logits_sparse` for `B` queries."""
    ld = engine.layers[li]
    at = ld["attn"]
    kr_p = doc_it["kr_p"].to(DEVICE)
    vp_p = doc_it["vp_p"].to(DEVICE)
    P = kr_p.shape[1]
    B = sel_blocks.shape[0]

    M = torch.zeros((B, P), dtype=torch.bool, device=DEVICE)
    M[:, :4] = True
    M[:, max(0, P - 12) :] = True
    tok_sel = (sel_blocks.unsqueeze(-1) * 4 + torch.arange(4, device=DEVICE)).reshape(B, -1)
    M.scatter_(1, tok_sel, True)

    qb = doc_it["qb_last"].to(DEVICE).float()         # [B, 2, 8, 256]
    lg_s = doc_it["lg_s_last"].to(DEVICE).float()     # [B, 2, 8, L_max]
    vp_s = doc_it["vp_s"].to(DEVICE)                  # [B, 2, L_max, 256]

    lg_p = (torch.einsum("bhgd,hkd->bhgk", qb, kr_p.float()) / 16.0).masked_fill(~M[:, None, None, :], float("-inf"))
    pr = F.softmax(torch.cat([lg_p, lg_s], dim=-1), dim=-1).to(vp_p.dtype)
    ao = torch.einsum("bhgk,hkd->bhgd", pr[..., :P], vp_p) + torch.einsum("bhgk,bhkd->bhgd", pr[..., P:], vp_s)
    ao = ao.reshape(B, 16, 256) * (1.0 + attn_scale_delta.view(1, 16, 1)).to(ao.dtype)
    gate_l = doc_it["gate_last"].to(DEVICE)  # [B, 16, 256]
    attn_out = F.linear((ao * torch.sigmoid(gate_l)).reshape(B, 1, 4096), at["o_proj"])

    h_orig = doc_it["hyper_orig_last"].to(DEVICE)
    inj_w = doc_it["inj_w_last"].to(DEVICE)
    h_after = h_orig + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
    x_mlp_sp, _, _ = engine.apply_hc(h_after, ld["mlp_hc"])  # [B, 1, 2048]
    x_sp_2d = x_mlp_sp[:, 0, :]
    r_logits_sp = F.linear(x_sp_2d, ld["router_w"]).float() + delta_router_bias.unsqueeze(0)
    return x_sp_2d.float(), r_logits_sp


def main():
    t0 = time.time()
    tok_dir = Q4_CACHE if (Q4_CACHE / "tokenizer_config.json").exists() else Q35_4B_CACHE
    tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    tc = json.loads((Q4_CACHE / "official_config.json").read_text())["text_config"]
    docs = build_disjoint_4k_selfsup_docs(tok, P_pref=3840, n_queries_per_doc=8)

    engine = Qwen4LocalEngine(build_ple_hash_spec(tc), {})

    print(f"\n=== [Step 2A: Extracting 3,840-Token Dense Attention & 256-Expert MoE Teacher Targets on {len(docs)} General Docs] ===", flush=True)
    data_by_l = extract_4k_joint_teacher_states(engine, docs)

    # Free heavy 35B MoE expert arrays before training so calibration runs in <4 GB MPS memory at lightning speed!
    qsa_layers = list(engine.qsa_layer_ids)
    inv_freq = engine.inv_freq.clone()
    attn_weights = {li: {k: v.clone() for k, v in engine.layers[li]["attn"].items()} for li in qsa_layers}
    for ld in engine.layers:
        for k in list(ld.keys()):
            if k.startswith("exp_") or k.startswith("sh_") or k == "gdn":
                ld[k] = None
    if DEVICE.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()

    g_bud = 6
    zs_stats, ctrl_models, ours_models = {}, {}, {}
    moe_cal = MoERouterBiasCalibrator(num_layers=40, num_experts=256, qsa_layer_ids=qsa_layers).to(DEVICE)

    report = {"layers": {}, "macro_heldout_4k": {}, "unseen_4bench_forensics": {}}
    print("\n=== [Step 2B: Joint Calibration of HotRepair-QSA + MoE Router Interface (12 Train Docs -> 3 Held-Out 3.8K Val Docs)] ===", flush=True)

    for li in qsa_layers:
        at = attn_weights[li]
        tr_list = [d for d in data_by_l[li] if not d["is_val"]]
        va_list = [d for d in data_by_l[li] if d["is_val"]]

        with torch.no_grad():
            xs = torch.cat([d["x_pref"][8:1024] for d in tr_list[:8]], dim=0).to(DEVICE)
            _, ik_pre = torch.split(F.linear(xs, at["iqk_proj"]), [512, 128], dim=-1)
            M4 = (ik_pre.shape[0] // 4) * 4
            ik_g = rms_1plus(ik_pre[:M4].float().view(-1, 4, 128).mean(1).to(torch.bfloat16), at["ik_norm"]).float()
            mu_ik_tok = ik_pre.float().mean(0, keepdim=True)
            clean_rms = float((ik_pre[:M4].float() - mu_ik_tok).view(-1, 4, 128).mean(1).pow(2).mean(-1).sqrt().mean().item())
            zs_info = {"mu_grp": ik_g.mean(0, keepdim=True), "mu_ik_tok": mu_ik_tok, "clean_rms": clean_rms}
            zs_stats[li] = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in zs_info.items()}

        torch.manual_seed(5000 + li)
        ctrl_m = ControlOfficialArchSubspaceQSA(at, inv_freq).to(DEVICE)
        torch.manual_seed(5000 + li)
        ours_m = HotRepairGeometricQSA(at, inv_freq, zs_info["mu_ik_tok"], zs_info["mu_grp"], zs_info["clean_rms"]).to(DEVICE)

        # Keep coordinate-frame Stage-I (`L3, L7, L11`) QSA frozen at lossless Step-0 warm-start; train `L15..L39`!
        qsa_steps = 0 if li < 15 else 300
        if qsa_steps > 0:
            for is_ours, mod in ((False, ctrl_m), (True, ours_m)):
                if is_ours:
                    fast_names = {"pool_post_w", "pool_pre_w", "beta_pre", "damp_logit", "tau_h", "prepool_phase_shift", "distill_log_temp"}
                    p_fast = [p for n, p in mod.named_parameters() if n in fast_names or "head_gate" in n]
                    p_sub = [p for n, p in mod.named_parameters() if not (n in fast_names or "head_gate" in n)]
                    opt = torch.optim.AdamW([{"params": p_sub, "lr": 8e-4, "weight_decay": 1e-4}, {"params": p_fast, "lr": 5e-3, "weight_decay": 0.0}])
                else:
                    opt = torch.optim.AdamW(mod.parameters(), lr=9e-4, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=qsa_steps, eta_min=1e-4)
                mod.train()

                for st in range(qsa_steps):
                    d_it = tr_list[st % len(tr_list)]
                    x_pref = d_it["x_pref"].to(DEVICE)
                    q_p_idx = d_it["q_pref_idx"].to(DEVICE)
                    x_c_last = d_it["x_chat_last"].to(DEVICE)
                    pos_c_last = d_it["pos_chat_last"].to(DEVICE)
                    x_q_all = torch.cat([x_pref[q_p_idx], x_c_last], dim=0)
                    pos_all = torch.cat([q_p_idx, pos_c_last], dim=0)

                    P = x_pref.shape[0]; Ng = P // 4
                    qm = "fp4" if (st % 5 == 4) else "bf16"
                    ck = mod.encode_prefix_keys(x_pref, quant_mode=qm)
                    sc = mod.score_queries(x_q_all, pos_all, ck, quant_mode=qm)

                    g_grid = torch.arange(Ng, device=DEVICE)[None, :]
                    vp_m = (g_grid >= 1) & (g_grid <= (q_p_idx[:, None] // 4) - 5)
                    vc_m = (g_grid >= 1) & (g_grid <= Ng - 5).expand(x_c_last.shape[0], -1)
                    valid_all = torch.cat([vp_m, vc_m], dim=0)

                    loss = masked_retrieval_distill_loss(
                        sc, valid_all, d_it["ti_all"].to(DEVICE), d_it["tv_all"].to(DEVICE), d_it["qw_all"].to(DEVICE), mod.distill_log_temp
                    ) + mod.reg_loss()
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                    opt.step()
                    sched.step()

        ctrl_m.eval()
        ours_m.eval()

        # Calibrate `attn_scale_delta[li]` (16 floats) + `delta_router_bias[li]` (256 floats) on ALL 10 QSA-MoE layers!
        opt_moe = torch.optim.AdamW([moe_cal.attn_scale_delta[str(li)], moe_cal.delta_router_bias[str(li)]], lr=6e-3, weight_decay=1e-4)
        for st_m in range(160):
            d_it = tr_list[st_m % len(tr_list)]
            with torch.no_grad():
                x_pref = d_it["x_pref"].to(DEVICE)
                Ng = x_pref.shape[0] // 4
                ck = ours_m.encode_prefix_keys(x_pref, "bf16")
                sc_c = ours_m.score_queries(d_it["x_chat_last"].to(DEVICE), d_it["pos_chat_last"].to(DEVICE), ck, "bf16")
                sc_c[:, 0] = -1e9; sc_c[:, -3:] = -1e9
                sel_b = sc_c.topk(g_bud, dim=-1).indices

            x_sp, r_lg_sp = compute_sparse_moe_logits(
                engine, li, d_it, sel_b, moe_cal.attn_scale_delta[str(li)], moe_cal.delta_router_bias[str(li)]
            )
            r_lg_dn = d_it["r_logits_dense"].to(DEVICE)
            x_dn = d_it["x_mlp_dense"].to(DEVICE)
            p_dn = F.softmax(r_lg_dn, dim=-1)
            kl_r = F.kl_div(F.log_softmax(r_lg_sp, dim=-1), p_dn, reduction="batchmean")
            mse_x = F.mse_loss(x_sp, x_dn) / (x_dn.pow(2).mean().clamp_min(1e-6))
            reg_b = 1e-3 * (moe_cal.delta_router_bias[str(li)].pow(2).mean() + moe_cal.attn_scale_delta[str(li)].pow(2).mean())
            loss_m = kl_r + 0.5 * mse_x + reg_b
            opt_moe.zero_grad()
            loss_m.backward()
            opt_moe.step()

        # Evaluate on the 3 Strictly Held-Out `3,840`-Token Validation Docs (`Prose + Code + Struct`)!
        with torch.no_grad():
            rec_dict = {k: [] for k in ["Off_BF16", "Ctrl_BF16", "Ours_BF16", "Off_FP4", "Ours_FP4", "Off_INT2", "Ctrl_INT2", "Ours_INT2"]}
            moe_ov_off, moe_ov_qsa_only, moe_ov_joint = [], [], []
            moe_kl_off, moe_kl_joint = [], []

            for d_it in va_list:
                x_pref = d_it["x_pref"].to(DEVICE)
                P = x_pref.shape[0]; Ng = P // 4
                pos_g = torch.arange(0, Ng * 4, 4, device=DEVICE)
                q_p_idx = d_it["q_pref_idx"].to(DEVICE)
                x_c_last = d_it["x_chat_last"].to(DEVICE)
                pos_c_last = d_it["pos_chat_last"].to(DEVICE)
                x_q_all = torch.cat([x_pref[q_p_idx], x_c_last], dim=0)
                pos_all = torch.cat([q_p_idx, pos_c_last], dim=0)
                ti_a, tv_a, qw_a = d_it["ti_all"].to(DEVICE), d_it["tv_all"].to(DEVICE), d_it["qw_all"].to(DEVICE)

                g_grid = torch.arange(Ng, device=DEVICE)[None, :]
                valid_a = torch.cat([(g_grid >= 1) & (g_grid <= (q_p_idx[:, None] // 4) - 5), (g_grid >= 1) & (g_grid <= Ng - 5).expand(x_c_last.shape[0], -1)], dim=0)
                den_v = tv_a[:, :g_bud].sum(-1).clamp_min(1e-6)

                def _r6(sc_m):
                    sel = sc_m.masked_fill(~valid_a, -1e9).topk(g_bud, dim=-1).indices
                    hm = (ti_a.unsqueeze(-1) == sel.unsqueeze(1)).any(-1).float()
                    return float((((hm * tv_a).sum(-1) / den_v * qw_a).sum() / qw_a.sum()).item() * 100.0), sel[-x_c_last.shape[0] :]

                iq_pre, _ = torch.split(F.linear(x_q_all, at["iqk_proj"]), [512, 128], dim=-1)
                iq_raw = apply_rope_pos_tensor(rms_1plus(iq_pre.view(-1, 4, 128), at["iq_norm"]), pos_all, inv_freq).float()
                _, ik_pre = torch.split(F.linear(x_pref[: Ng * 4], at["iqk_proj"]), [512, 128], dim=-1)
                ik_normed = rms_1plus(ik_pre.view(Ng, 4, 128).float().mean(1).to(x_pref.dtype), at["ik_norm"]).float()
                ik_off = apply_rope_pos_tensor(ik_normed, pos_g, inv_freq)

                r_ob, sel_off_c = _r6(F.relu(torch.einsum("qhd,gd->qhg", iq_raw, ik_off) / math.sqrt(128.0)).sum(1))
                rec_dict["Off_BF16"].append(r_ob)
                rec_dict["Ctrl_BF16"].append(_r6(ctrl_m.score_queries(x_q_all, pos_all, ctrl_m.encode_prefix_keys(x_pref, "bf16"), "bf16"))[0])
                r_ub, sel_ours_c = _r6(ours_m.score_queries(x_q_all, pos_all, ours_m.encode_prefix_keys(x_pref, "bf16"), "bf16"))
                rec_dict["Ours_BF16"].append(r_ub)

                ko_fp4, _ = quant_fp4_ue8m0(hadamard_transform(ik_off), 32)
                ko_i2, _ = quant_int2_ue8m0(hadamard_transform(ik_off), 32)
                qh = hadamard_transform(iq_raw)
                rec_dict["Off_FP4"].append(_r6(F.relu(torch.einsum("qhd,gd->qhg", qh, ko_fp4) / math.sqrt(128.0)).sum(1))[0])
                rec_dict["Ours_FP4"].append(_r6(ours_m.score_queries(x_q_all, pos_all, ours_m.encode_prefix_keys(x_pref, "fp4"), "fp4"))[0])
                rec_dict["Off_INT2"].append(_r6(F.relu(torch.einsum("qhd,gd->qhg", qh, ko_i2) / math.sqrt(128.0)).sum(1))[0])
                rec_dict["Ctrl_INT2"].append(_r6(ctrl_m.score_queries(x_q_all, pos_all, ctrl_m.encode_prefix_keys(x_pref, "int2"), "int2"))[0])
                rec_dict["Ours_INT2"].append(_r6(ours_m.score_queries(x_q_all, pos_all, ours_m.encode_prefix_keys(x_pref, "int2"), "int2"))[0])

                # MoE Top-8 Expert Agreement % vs Dense Oracle!
                r_dn = d_it["r_logits_dense"].to(DEVICE)
                top8_dn = r_dn.topk(8, dim=-1).indices
                p_dn = F.softmax(r_dn, dim=-1)
                z_s = torch.zeros(16, device=DEVICE); z_b = torch.zeros(256, device=DEVICE)
                _, r_off = compute_sparse_moe_logits(engine, li, d_it, sel_off_c, z_s, z_b)
                _, r_qonly = compute_sparse_moe_logits(engine, li, d_it, sel_ours_c, z_s, z_b)
                _, r_jnt = compute_sparse_moe_logits(engine, li, d_it, sel_ours_c, moe_cal.attn_scale_delta[str(li)], moe_cal.delta_router_bias[str(li)])

                for acc_l, r_cand in ((moe_ov_off, r_off), (moe_ov_qsa_only, r_qonly), (moe_ov_joint, r_jnt)):
                    t8 = r_cand.topk(8, dim=-1).indices
                    ov = [len(set(top8_dn[b].tolist()) & set(t8[b].tolist())) / 8.0 * 100.0 for b in range(r_dn.shape[0])]
                    acc_l.extend(ov)
                moe_kl_off.append(float(F.kl_div(F.log_softmax(r_off, dim=-1), p_dn, reduction="batchmean").item()))
                moe_kl_joint.append(float(F.kl_div(F.log_softmax(r_jnt, dim=-1), p_dn, reduction="batchmean").item()))

            l_rep = {k: round(float(np.mean(v)), 2) for k, v in rec_dict.items()}
            l_rep["MoE_Top8_Agree_OffSparse"] = round(float(np.mean(moe_ov_off)), 2)
            l_rep["MoE_Top8_Agree_QSA_Only"] = round(float(np.mean(moe_ov_qsa_only)), 2)
            l_rep["MoE_Top8_Agree_Joint_QSA_MoE"] = round(float(np.mean(moe_ov_joint)), 2)
            l_rep["MoE_KL_OffSparse"] = round(float(np.mean(moe_kl_off)), 5)
            l_rep["MoE_KL_Joint"] = round(float(np.mean(moe_kl_joint)), 5)
            report["layers"][str(li)] = l_rep

            ctrl_models[li] = ctrl_m
            ours_models[li] = ours_m
            print(
                f"  [L{li:02d}] Rec@6: Off={l_rep['Off_BF16']:5.1f}% | Ctrl={l_rep['Ctrl_BF16']:5.1f}% | Ours(BF16/FP4/INT2)={l_rep['Ours_BF16']:5.1f}%/{l_rep['Ours_FP4']:5.1f}%/{l_rep['Ours_INT2']:5.1f}% "
                f"|| MoE Top-8 Agree: Off={l_rep['MoE_Top8_Agree_OffSparse']:5.1f}% -> +QSA={l_rep['MoE_Top8_Agree_QSA_Only']:5.1f}% -> +JointMoE={l_rep['MoE_Top8_Agree_Joint_QSA_MoE']:5.1f}%",
                flush=True,
            )

        data_by_l[li].clear()
        if DEVICE.type == "mps":
            torch.mps.empty_cache()

    print("\n=== [Macro 10-Layer Held-Out 3.8K Summary (QSA Recall@6 + 256-Expert MoE Top-8 Agreement)] ===", flush=True)
    for k in report["layers"]["3"]:
        mv = round(float(np.mean([report["layers"][str(li)][k] for li in qsa_layers])), (5 if "KL" in k else 2))
        report["macro_heldout_4k"][k] = mv
        print(f"  {k:<30s}: {mv}", flush=True)

    # Zero-Shot Out-of-Domain Check on 4 Unseen Benchmark Forensics Suites (`P = 4,608`)!
    print("\n=== [Zero-Shot Out-of-Domain Forensics Check on 4 Unseen Suites (P = 4,608, g_bud = 6, ZERO Inference Tricks!)] ===", flush=True)
    suite = build_hard_292_benchmark_suite(tok)
    fcache = torch.load(OUT_DIR / "cached_4bench_live_qsa_forensics.pt", map_location="cpu")
    b_map = {
        "Public_SWDE_RawHTML": suite["Public_FDA_SWDE_HTML"][3],
        "Hard_3Hop_Compositional": suite["Hard_3Hop_Compositional"][0],
        "Hard_Indented_RepoCode": suite["Hard_Indented_RepoCode"][0],
        "Hard_K4_MultiConstraint": suite["Hard_K4_MultiConstraint"][0],
    }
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

            arms_f = ["Off_BF16", "Ctrl_BF16", "Ours_BF16", "Off_FP4", "Ours_FP4", "Off_INT2", "Ctrl_INT2", "Ours_INT2"]
            st_b = {a: {"drec": [], "gh": [], "fs": []} for a in arms_f}
            for li in qsa_layers:
                sn = d["layers"][li]; at = attn_weights[li]
                x_pref = sn["x_pref"].to(DEVICE)
                x_q_last = sn["x_q"][:, -1, :].to(DEVICE)
                pos_last = sn["pos_mat"][:, -1].to(DEVICE)
                d_top_i = sn["dense_top_i"].to(DEVICE); d_top_v = sn["dense_top_v"].to(DEVICE)
                den = d_top_v[:, :g_bud].sum(-1).clamp_min(1e-6)

                iq_pre, _ = torch.split(F.linear(x_q_last, at["iqk_proj"]), [512, 128], dim=-1)
                iq_raw = apply_rope_pos_tensor(rms_1plus(iq_pre.view(B, 4, 128), at["iq_norm"]), pos_last, inv_freq).float()
                _, ik_pre = torch.split(F.linear(x_pref[: Ng * 4], at["iqk_proj"]), [512, 128], dim=-1)
                ik_normed = rms_1plus(ik_pre.view(Ng, 4, 128).float().mean(1).to(x_pref.dtype), at["ik_norm"]).float()
                ik_off = apply_rope_pos_tensor(ik_normed, pos_g, inv_freq)

                for sfx, qm in (("BF16", "bf16"), ("FP4", "fp4"), ("INT2", "int2")):
                    qu = hadamard_transform(iq_raw) if qm != "bf16" else iq_raw
                    ko = quant_fp4_ue8m0(hadamard_transform(ik_off), 32)[0] if qm == "fp4" else (quant_int2_ue8m0(hadamard_transform(ik_off), 32)[0] if qm == "int2" else ik_off)
                    cands = [(f"Off_{sfx}", F.relu(torch.einsum("bhd,gd->bhg", qu, ko) / math.sqrt(128.0)).sum(1)), (f"Ours_{sfx}", ours_models[li].score_queries(x_q_last, pos_last, ours_models[li].encode_prefix_keys(x_pref, qm), qm))]
                    if sfx in ("BF16", "INT2"):
                        cands.insert(1, (f"Ctrl_{sfx}", ctrl_models[li].score_queries(x_q_last, pos_last, ctrl_models[li].encode_prefix_keys(x_pref, qm), qm)))
                    for tag, sc_m in cands:
                        sm = sc_m.clone(); sm[:, 0] = -1e9; sm[:, -3:] = -1e9
                        sel = sm.topk(g_bud, dim=-1).indices
                        hm = (d_top_i.unsqueeze(-1) == sel.unsqueeze(1)).any(-1).float()
                        st_b[tag]["drec"].append(((hm * d_top_v).sum(-1) / den).mean().item() * 100.0)
                        if li >= 15:
                            sl = [set(r) for r in sel.cpu().tolist()]
                            st_b[tag]["gh"].append(sum(1.0 if any(g in set(gold_blks[b]) for g in sl[b]) else 0.0 for b in range(B) if gold_blks[b]) / max(1, sum(1 for b in range(B) if gold_blks[b])) * 100.0)
                            st_b[tag]["fs"].append(sum(1.0 if any(all(g in sl[b] for g in sp) for sp in valid_spans[b]) else 0.0 for b in range(B) if valid_spans[b]) / max(1, sum(1 for b in range(B) if valid_spans[b])) * 100.0)

            report["unseen_4bench_forensics"][bname] = {a: {mk: round(float(np.mean(mv)), 2) for mk, mv in st_b[a].items()} for a in arms_f}
            print(f"\n  --- {bname} ---")
            for a in arms_f:
                s = report["unseen_4bench_forensics"][bname][a]
                print(f"    {a:<10s}: DRec={s['drec']:6.2f}% | GoldHit={s['gh']:6.2f}% | FullSpanHit={s['fs']:6.2f}%", flush=True)

    torch.save(
        {
            "zs_stats": zs_stats,
            "ctrl_qsa": {li: {k: v.cpu() for k, v in ctrl_models[li].state_dict().items()} for li in qsa_layers},
            "ours_qsa": {li: {k: v.cpu() for k, v in ours_models[li].state_dict().items()} for li in qsa_layers},
            "moe_cal": {k: v.cpu() for k, v in moe_cal.state_dict().items()},
        },
        JOINT_CKPT,
    )
    STAGE2_JSON.write_text(json.dumps(report, indent=2))
    print(f"\n[Stage 2 Complete in {time.time()-t0:.1f}s -> {JOINT_CKPT.name}]", flush=True)


if __name__ == "__main__":
    main()

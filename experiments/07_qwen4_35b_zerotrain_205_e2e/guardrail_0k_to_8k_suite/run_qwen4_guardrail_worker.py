#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""100% Factory-Aligned Full-Stream Dynamic QSA Evaluation Runner for `Qwen4-35B-A3B` (`40L`, `1x 98GB H20`)
across the `N = 200` Short-to-Medium (`0K–8K`) Non-Regression & Math Reasoning Guardrail Suite:
  - `aime_24_25` (`60` items: AIME 2024 + AIME 2025, `~100`-tok prompt + `2K–8K` mathematical CoT)
  - `math500_hard` (`40` items: Hendrycks MATH-500 Level 4 & 5, `1K–5K` mathematical CoT)
  - `gsm8k_short` (`40` items: GSM8K, `< 2,048` total tokens exact-identity guardrail)
  - `lb_2wikimqa_2k8k` (`20` items: `2.6K–7.5K` medium-context multi-hop QA)
  - `lb_qasper_2k8k` (`20` items: `2.4K–6.2K` medium-context scientific QA)
  - `lb_repobench_2k8k` (`20` items: `2.8K–7.3K` medium-context cross-file code completion)

100% OFFICIAL `Qwen4-35B-A3B` FACTORY SETTINGS (`config.json` & HuggingFace `transformers`):
  1. `dtype = bfloat16`, `mamba_ssm_dtype = float32`, `indexer_budget = 2048`, `indexer_compress_ratio = 4`.
  2. BOTH Prefill AND Decode run the exact official `prepare_compression_groups` + `select_compression_indices`:
     - For `T_cur <= 2048` (`own_group <= 511`): 100% dense causal attention (`Stock@2048` and `ZeroTrain@2048` are
       100% bit-for-bit identical!).
     - For `T_cur > 2048` (including Prefill tokens `2048 .. L_p - 1` when `L_p > 2048` AND Decode tokens):
       each arm (`Stock@2048` and `ZeroTrain@2048`) runs its own independent sparse QSA Prefill from token `2048` onward
       (zero Dense-Prefill -> Sparse-Decode jump!), keeping `own_group = pos // 4` (`1..4` causal tokens) unconditionally
       and selecting `k_prior = (2048 - 4) // 4 = 511` strictly earlier complete groups `[0 .. own_group - 1]` via `topk`.
  3. ZERO hyperparameters (`0` hardcoded reference half-span, `0` causal ramp bias, `0` artificial `force_close_at` injection):
     - At any query step with `own_group > 511`, `ZeroTrain@2048` uses the exact parameter-free discrete Dirichlet mask
       (Paper Eq. 6) evaluated at the true current candidate count `N_cand = own_group - 1`:
           `w_m^*(N_cand) = 1 - [ sin(N_cand * 2 * omega_m) / (N_cand * sin(2 * omega_m)) ]^2`
       and the exact uniform candidate pre-RoPE key mean `bar_mu_k = mean_{1 <= g < own_group} k_g^pre` via algebraic
       wave subtraction on the untouched official `k_raw` cache (`0` historical key re-encoding!).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
MULTIBENCH_CANDIDATES = (
    HERE.parent / "multibench_suite",
    HERE.parent / "Qwen4_H20_MultiBench_Suite",
)
for p in (str(HERE), *(str(c) for c in MULTIBENCH_CANDIDATES if c.exists())):
    if p not in sys.path:
        sys.path.insert(0, p)

from grading_guardrail import GUARDRAIL_INSTRUCTIONS, grade_guardrail_prediction
from run_qwen4_h20_worker import (
    DEFAULT_MODEL_DIR,
    NativeQwen4PipelineEngine,
    compute_sequence_ngram_ids,
    count_rep8_and_recopy5,
    exact_mcnemar_pvalue,
    gdn_chunk_prefill,
    l2norm,
    paired_bootstrap_ci,
    update_rtp_progress,
)

# 2 pure factory-budget (`BF16 + B = 2048`) comparison arms (`0` trainable parameters, `0` hyperparameters!)
GUARDRAIL_ARMS: Tuple[Tuple[str, str, int], ...] = (
    ("bf16_raw_2048", "raw", 2048),
    ("bf16_zerotrain_2048", "zerotrain_key_only", 2048),
)

# Optional 3-arm comparison adding Stage-1 (`4->1` CSA RMS-Pool + Intra-Block True-Token RoPE + Filler DenomFloor) stacked on Stage-2 (`ZeroTrain`):
GUARDRAIL_3ARMS_WITH_CSA4TO1: Tuple[Tuple[str, str, int], ...] = (
    ("bf16_raw_2048", "raw", 2048),
    ("bf16_zerotrain_2048", "zerotrain_key_only", 2048),
    ("bf16_csa4to1_zt_2048", "zerotrain_csa4to1_stacked", 2048),
)


def discrete_dirichlet_mask_halfsplit(inv_freq: torch.Tensor, num_blocks: int, block_stride: float = 4.0) -> torch.Tensor:
    """Exact zero-hyperparameter discrete Dirichlet mask `w_m^*(N)` (Paper Eq. 6) in half-split `[64]` layout."""
    if num_blocks <= 1:
        return torch.zeros(2 * inv_freq.numel(), device=inv_freq.device, dtype=torch.float32)
    half_step = 0.5 * float(block_stride) * inv_freq.float()
    n_f = float(num_blocks)
    num = torch.sin(n_f * half_step)
    den = n_f * torch.sin(half_step)
    ratio = torch.where(half_step.abs() < 1e-6, torch.ones_like(half_step), num / den.clamp_min(1e-12))
    w_half = (1.0 - ratio.pow(2)).clamp(0.0, 1.0)
    return torch.cat([w_half, w_half], dim=-1)


def render_guardrail_prompt(tok, row: Dict[str, Any], effort: str = "high") -> List[int]:
    left = f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n<|im_start|>user\n"
    right = "<|im_end|>\n<|im_start|>assistant\n<think>"
    q_str = row["question"].strip() + GUARDRAIL_INSTRUCTIONS[row["kind"]]
    ctx = str(row.get("context", "")).strip()
    body = (ctx + "\n\n" + q_str) if ctx else q_str
    return tok.encode(left + body + right, add_special_tokens=False).ids


class FactoryAlignedQwen4Runner:
    """100% Factory-Aligned `Qwen4-35B-A3B` Full-Stream Dynamic QSA Engine (Prefill + Decode, 0 Hyperparameters)."""

    def __init__(self, engine: NativeQwen4PipelineEngine) -> None:
        self.eng = engine

    @staticmethod
    def _score_prior_groups(
        qr_idx: torch.Tensor,          # [4, 128] float32 rotated indexer query at cur_pos
        k_raw_prior: torch.Tensor,     # [own_group, 128] float32 untouched official rotated block keys
        qmode: str,
        mu_k_rot64: Optional[torch.Tensor],   # [64] float32 uniform pre-RoPE rotary mean over 1..own_group-1
        cos_g_int: Optional[torch.Tensor],    # [own_group - 1, 64] float32
        sin_g_int: Optional[torch.Tensor],    # [own_group - 1, 64] float32
        inv_freq: torch.Tensor,
    ) -> torch.Tensor:
        """Scores strictly earlier complete groups `[0 .. own_group - 1]` (`0` historical KV re-encoding!)."""
        dots = torch.einsum("hd,gd->hg", qr_idx, k_raw_prior) * (128.0 ** -0.5)
        if qmode == "raw" or k_raw_prior.shape[0] <= 2 or mu_k_rot64 is None:
            return F.relu(dots).sum(dim=0)

        # Exact Zero-Hyperparameter Key-Only ZeroTrain (Paper Eqs. 6-7):
        # Attenuates ONLY multi-cycle rotary mean waves over the true current candidate span `N_cand = own_group - 1`,
        # using uniform candidate mean `mu_k_rot64 = mean_{1 <= g < own_group} ik_grp[g, :64]` (ZERO causal ramp bias!).
        n_cand = k_raw_prior.shape[0] - 1
        w64 = discrete_dirichlet_mask_halfsplit(inv_freq, num_blocks=n_cand, block_stride=4.0)
        v_att = w64 * mu_k_rot64  # [64]
        v_rot_h = torch.cat([-v_att[32:], v_att[:32]], dim=-1)
        assert cos_g_int is not None and sin_g_int is not None
        mu_wave = v_att.unsqueeze(0) * cos_g_int + v_rot_h.unsqueeze(0) * sin_g_int  # [own_group - 1, 64]
        corr = torch.einsum("hd,gd->hg", qr_idx[:, :64], mu_wave) * (128.0 ** -0.5)
        dots = dots.clone()
        dots[:, 1:] = dots[:, 1:] - corr
        return F.relu(dots).sum(dim=0)

    @torch.inference_mode()
    def run_item_factory_qsa(
        self,
        prompt_ids: List[int],
        arm_specs: Sequence[Tuple[str, str, int]] = GUARDRAIL_ARMS,
        cap: int = 8000,
        progress_cb: Optional[Any] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Runs 100% factory-aligned Qwen4 QSA across BOTH Prefill and Decode:
          - Tokens `[0 .. min(L_p - 1, 2048) - 1]` (`P_dense <= 2048`): `T_cur <= 2048`, so official QSA is 100% dense
            and bit-identical across all `B = 2048` arms -> prefilled once in `B = 1`!
          - Remaining prompt tokens `[P_dense .. L_p - 1]` (whenever `L_p > 2048`): processed in chunked batched sparse
            QSA prefill across arms (`Stock@2048` vs `ZeroTrain@2048`), so every prompt token `t >= 2048` uses its own
            arm's exact sparse QSA mask during prefill — 100% matching official `model(input_ids=prompt)`!
          - Autoregressive generation (`step = 0 .. cap - 1`): pure unmodified greedy decoding until `<|im_end|>`/`<|endoftext|>`
            (ZERO artificial `force_close_at` injection!).
        """
        eng = self.eng
        A = len(arm_specs)
        L_p = len(prompt_ids)
        assert L_p >= 4, f"Prompt too short: {L_p}"
        min_bud = min(b for _, _, b in arm_specs)
        max_tot = L_p + cap + 16
        max_groups = (max_tot // 4) + 2
        scale = eng.d_head ** -0.5
        stop_ids = {248046, 248044}  # Official generation_config.json eos_token_id: [248046, 248044]

        # All prompt tokens with `T_cur <= min_bud` (`pos < min_bud`) are 100% dense in official HF QSA;
        # keep at least the final prompt token `L_p - 1` for step-0 logit prediction (or sparse tail prefill if `L_p > min_bud`).
        P_dense = min(L_p - 1, min_bud)
        dense_ids = prompt_ids[:P_dense]

        has_csa_arm = any(qm == "zerotrain_csa4to1_stacked" for _, qm, _ in arm_specs)

        # Precompute group-start RoPE tables `[max_groups, 64]` and intra-block 4-offset RoPE `[4, 64]` per device
        cos_grp_by_dev: Dict[torch.device, torch.Tensor] = {}
        sin_grp_by_dev: Dict[torch.device, torch.Tensor] = {}
        cos_r4_by_dev: Dict[torch.device, torch.Tensor] = {}
        sin_r4_by_dev: Dict[torch.device, torch.Tensor] = {}
        for dev in eng.devices:
            pos_g = torch.arange(0, max_groups * 4, 4, device=dev, dtype=torch.float32)
            fr_g = torch.outer(pos_g, eng.inv_freq_by_dev[dev])
            emb_g = torch.cat([fr_g, fr_g], dim=-1)
            cos_grp_by_dev[dev] = emb_g.cos()
            sin_grp_by_dev[dev] = emb_g.sin()

            pos_r4 = torch.arange(4, device=dev, dtype=torch.float32)
            fr_r4 = torch.outer(pos_r4, eng.inv_freq_by_dev[dev])
            emb_r4 = torch.cat([fr_r4, fr_r4], dim=-1)
            cos_r4_by_dev[dev] = emb_r4.cos()
            sin_r4_by_dev[dev] = emb_r4.sin()

        # ----------------------------------------------------------------------
        # Phase 1: Exact Shared Dense Prefix `[0 .. P_dense - 1]` (`P_dense <= 2048`, 100% identical in Official HF!)
        # ----------------------------------------------------------------------
        ids_2d = torch.tensor([dense_ids], dtype=torch.long)
        x_emb = F.embedding(ids_2d.to(eng.devices[0]), eng.embed_w)
        ple_emb_l1 = eng.lookup_ple_embeddings(ids_2d, eng.layers[1]["dev"])
        hyper_x = x_emb.repeat(1, 1, eng.hc_count)
        del x_emb

        live: List[Dict[str, Any]] = []
        Ng_0 = P_dense // 4
        rem_0 = P_dense - Ng_0 * 4

        for li, ld in enumerate(eng.layers):
            dev = ld["dev"]
            if hyper_x.device != dev:
                hyper_x = hyper_x.to(dev)

            ple_tail = None
            if ld["ple"] is not None:
                ple_out, ple_tail = eng.run_ple_layer1(hyper_x, ple_emb_l1, ld["ple"], conv_tail=None)
                hyper_x = hyper_x + ple_out
                del ple_out, ple_emb_l1

            x_in, hyper_orig, inj_w = eng.apply_hc(hyper_x, ld["attn_hc"])

            if ld["type"] == "linear_attention":
                g = ld["gdn"]
                mq = F.linear(x_in, g["qkv"]).transpose(1, 2)
                conv_tail = mq[:, :, -3:].detach().clone() if P_dense >= 3 else F.pad(mq, (3 - P_dense, 0)).detach().clone()
                mout = F.silu(F.conv1d(F.pad(mq, (3, 0)), g["conv"], groups=g["conv"].shape[0])[:, :, :P_dense]).transpose(1, 2)
                del mq
                dk_tot = eng.lin_hk * eng.lin_dk
                dv_tot = eng.lin_hv * eng.lin_dv
                qg, kg, vg = torch.split(mout, [dk_tot, dk_tot, dv_tot], dim=-1)
                qg = qg.reshape(1, P_dense, eng.lin_hk, eng.lin_dk)
                kg = kg.reshape(1, P_dense, eng.lin_hk, eng.lin_dk)
                vg = vg.reshape(1, P_dense, eng.lin_hv, eng.lin_dv)
                beta = torch.sigmoid(F.linear(x_in, g["b"]).float())
                dec = -g["A_log"].exp() * F.softplus(F.linear(x_in, g["a"]).float() + g["dt_bias"])

                co, S_P = gdn_chunk_prefill(qg, kg, vg, g=dec, beta=beta, chunk_size=64, head_block=eng.gdn_head_block)
                del mout, qg, kg, vg, beta, dec
                z = F.linear(x_in, g["z"]).view(1, P_dense, eng.lin_hv, eng.lin_dv)
                cf = co.float().reshape(-1, eng.lin_dv)
                del co
                cf = (cf * torch.rsqrt(cf.pow(2).mean(-1, keepdim=True) + eng.eps)) * g["norm_w"] * torch.sigmoid(z.float().reshape(-1, eng.lin_dv))
                del z
                attn_out = F.linear(cf.to(x_in.dtype).view(1, P_dense, eng.lin_hv * eng.lin_dv), g["out"])
                del cf
                live.append({
                    "type": "gdn",
                    "S": S_P.detach().expand(A, -1, -1, -1).clone(),
                    "conv": conv_tail.expand(A, -1, -1).clone(),
                    "ple_tail": ple_tail.expand(A, -1, -1).clone() if ple_tail is not None else None,
                })
            else:
                at = ld["attn"]
                cos_p, sin_p = eng.get_cos_sin(P_dense, 0, dev)
                qr_raw, gate = torch.chunk(F.linear(x_in, at["q_proj"]).view(1, P_dense, eng.hq, eng.d_head * 2), 2, dim=-1)
                qp = eng.rms_1plus(qr_raw, at["q_norm"]).transpose(1, 2)
                kp = eng.rms_1plus(F.linear(x_in, at["k_proj"]).view(1, P_dense, eng.hkv, eng.d_head), at["k_norm"]).transpose(1, 2)
                vp = F.linear(x_in, at["v_proj"]).view(1, P_dense, eng.hkv, eng.d_head).transpose(1, 2)

                qr = eng.apply_p_rope(qp, cos_p[None, None, :, :], sin_p[None, None, :, :])
                kr = eng.apply_p_rope(kp, cos_p[None, None, :, :], sin_p[None, None, :, :])

                kr_rep = kr.repeat_interleave(eng.gqa, dim=1)
                vp_rep = vp.repeat_interleave(eng.gqa, dim=1)
                ao = F.scaled_dot_product_attention(qr, kr_rep, vp_rep, is_causal=True)
                del kr_rep, vp_rep
                ao_flat = ao.transpose(1, 2).contiguous().view(1, P_dense, eng.hq * eng.d_head)
                del ao, qr, qp, kp
                attn_out = F.linear(ao_flat * torch.sigmoid(gate.reshape(1, P_dense, eng.hq * eng.d_head)), at["o_proj"])
                del ao_flat, gate

                k_buf = torch.empty((A, eng.hkv, max_tot, eng.d_head), dtype=torch.bfloat16, device=dev)
                v_buf = torch.empty((A, eng.hkv, max_tot, eng.d_head), dtype=torch.bfloat16, device=dev)
                k_buf[:, :, :P_dense, :] = kr.expand(A, -1, -1, -1)
                v_buf[:, :, :P_dense, :] = vp.expand(A, -1, -1, -1)
                del kr, vp

                k_dense_grp = max(2, min_bud // 4)
                ik_pre_all = F.linear(x_in[0], at["iqk_proj"])[:, 512:].float()  # [P_dense, 128]
                qsa_k_raw = torch.empty((A, max_groups, 128), dtype=torch.float32, device=dev)
                qsa_k_csa = torch.empty((A, max_groups, 128), dtype=torch.float32, device=dev) if has_csa_arm else None
                csa_dense_bars = torch.zeros((A, k_dense_grp, 128), dtype=torch.float32, device=dev) if has_csa_arm else None
                ik_rem_buf = torch.zeros((A, 4, 128), dtype=torch.float32, device=dev)
                mu_rot_sum = torch.zeros((A, 64), dtype=torch.float32, device=dev)
                csa_lost_var_sum = torch.zeros((A, 1), dtype=torch.float32, device=dev) if has_csa_arm else None
                csa_mu_rot_sum = torch.zeros((A, 64), dtype=torch.float32, device=dev) if has_csa_arm else None
                mu_cnt = 0

                if Ng_0 > 0:
                    ik_tok_0 = ik_pre_all[: Ng_0 * 4].view(Ng_0, 4, 128)
                    ik_bar_0 = ik_tok_0.mean(dim=1)  # [Ng_0, 128]
                    ik_grp_0 = eng.rms_1plus(ik_bar_0.to(x_in.dtype), at["ik_norm"]).float()  # [Ng_0, 128]
                    k_raw_0 = eng.apply_p_rope(
                        ik_grp_0.to(x_in.dtype),
                        cos_grp_by_dev[dev][:Ng_0],
                        sin_grp_by_dev[dev][:Ng_0],
                    ).float()
                    qsa_k_raw[:, :Ng_0, :] = k_raw_0.unsqueeze(0).expand(A, -1, -1)
                    if Ng_0 > 1:
                        mu_rot_sum[:] = ik_grp_0[1:, :64].sum(dim=0).unsqueeze(0).expand(A, -1)
                        mu_cnt = Ng_0 - 1

                    if has_csa_arm and qsa_k_csa is not None and csa_dense_bars is not None and csa_lost_var_sum is not None and csa_mu_rot_sum is not None:
                        qsa_k_csa[:, :1, :] = k_raw_0[:1].unsqueeze(0).expand(A, -1, -1)
                        csa_dense_bars[:, :Ng_0, :] = ik_bar_0.unsqueeze(0).expand(A, -1, -1)
                        if Ng_0 > 1:
                            lv_0 = (ik_tok_0[1:].pow(2).mean(dim=(1, 2)) - ik_bar_0[1:].pow(2).mean(dim=-1)).clamp_min(0.0)
                            csa_lost_var_sum[:] = lv_0.sum().view(1, 1).expand(A, 1)
                        if Ng_0 == k_dense_grp:
                            lv_init = csa_lost_var_sum[0] / float(k_dense_grp - 1)  # [1]
                            den0 = torch.sqrt(ik_bar_0.pow(2).mean(dim=-1, keepdim=True) + lv_init + eng.eps)
                            k_csa_pre0 = (ik_bar_0 / den0) * (1.0 + at["ik_norm"].float())
                            k_csa_pre0[0] = ik_grp_0[0]
                            k_csa_0 = eng.apply_p_rope(
                                k_csa_pre0.to(x_in.dtype),
                                cos_grp_by_dev[dev][:Ng_0],
                                sin_grp_by_dev[dev][:Ng_0],
                            ).float()
                            qsa_k_csa[:, :Ng_0, :] = k_csa_0.unsqueeze(0).expand(A, -1, -1)
                            csa_mu_rot_sum[:] = k_csa_pre0[1:, :64].sum(dim=0).unsqueeze(0).expand(A, -1)

                if rem_0 > 0:
                    ik_rem_buf[:, :rem_0, :] = ik_pre_all[Ng_0 * 4 : P_dense].unsqueeze(0).expand(A, -1, -1)

                live.append({
                    "type": "attn",
                    "k_buf": k_buf,
                    "v_buf": v_buf,
                    "qsa_k_raw": qsa_k_raw,
                    "qsa_k_csa": qsa_k_csa,
                    "csa_dense_bars": csa_dense_bars,
                    "ik_rem": ik_rem_buf,
                    "mu_rot_sum": mu_rot_sum,
                    "csa_lost_var_sum": csa_lost_var_sum,
                    "csa_mu_rot_sum": csa_mu_rot_sum,
                    "mu_cnt": mu_cnt,
                    "ple_tail": ple_tail.expand(A, -1, -1).clone() if ple_tail is not None else None,
                })

            del x_in
            hyper_x = hyper_orig + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
            del hyper_orig, attn_out, inj_w
            x_mlp_in, hyper_orig2, inj_w2 = eng.apply_hc(hyper_x, ld["mlp_hc"])
            mlp_out = eng.run_moe_mlp(x_mlp_in, ld)
            del x_mlp_in
            hyper_x = hyper_orig2 + (mlp_out.unsqueeze(-2) * inj_w2.unsqueeze(-1)).flatten(-2)
            del hyper_orig2, mlp_out, inj_w2

        del hyper_x

        # Helper executing a chunk of `L_in >= 1` tokens `[start_pos .. start_pos + L_in - 1]` across active arms
        # with 100% official `prepare_compression_groups` + `select_compression_indices`!
        sparse_steps_triggered = [0] * A
        hist_2d = torch.tensor([dense_ids[-2:]], dtype=torch.long).expand(A, -1).clone()

        def _forward_chunk(cur_tokens_2d: torch.Tensor, start_pos: int, active: List[int]) -> torch.Tensor:
            B_act = len(active)
            all_active = (B_act == A)
            L_in = cur_tokens_2d.shape[1]
            act_cpu = None if all_active else torch.tensor(active, dtype=torch.long)
            act_by_dev = {} if all_active else {dev: act_cpu.to(dev, non_blocking=True) for dev in eng.devices}

            hist_act = hist_2d if all_active else hist_2d.index_select(0, act_cpu)
            ple_win = torch.cat([hist_act, cur_tokens_2d], dim=1)
            if all_active:
                hist_2d.copy_(ple_win[:, -2:])
            else:
                hist_2d.index_copy_(0, act_cpu, ple_win[:, -2:])

            x_emb_c = F.embedding(cur_tokens_2d.to(eng.devices[0], non_blocking=True), eng.embed_w)
            ple_emb_c = eng.lookup_ple_embeddings(ple_win, eng.layers[1]["dev"])[:, -L_in:, :]
            hx = x_emb_c.repeat(1, 1, eng.hc_count)

            for li, ld in enumerate(eng.layers):
                dev = ld["dev"]
                st = live[li]
                act_dev = None if all_active else act_by_dev[dev]
                if hx.device != dev:
                    hx = hx.to(dev)

                if ld["ple"] is not None:
                    pt_in = st["ple_tail"] if all_active else st["ple_tail"].index_select(0, act_dev)
                    ple_out, pt_new = eng.run_ple_layer1(hx, ple_emb_c, ld["ple"], conv_tail=pt_in)
                    if all_active:
                        st["ple_tail"] = pt_new
                    else:
                        st["ple_tail"].index_copy_(0, act_dev, pt_new)
                    hx = hx + ple_out

                x_in, hyper_orig, inj_w = eng.apply_hc(hx, ld["attn_hc"])

                if ld["type"] == "linear_attention":
                    g = ld["gdn"]
                    mq = F.linear(x_in, g["qkv"]).transpose(1, 2)
                    conv_prev = st["conv"] if all_active else st["conv"].index_select(0, act_dev)
                    cat_q = torch.cat([conv_prev, mq], dim=-1)
                    conv_new = cat_q[:, :, -3:].detach()
                    if all_active:
                        st["conv"] = conv_new
                    else:
                        st["conv"].index_copy_(0, act_dev, conv_new)
                    mout = F.silu(F.conv1d(cat_q, g["conv"], groups=g["conv"].shape[0])).transpose(1, 2)
                    dk_tot = eng.lin_hk * eng.lin_dk
                    dv_tot = eng.lin_hv * eng.lin_dv
                    qg, kg, vg = torch.split(mout, [dk_tot, dk_tot, dv_tot], dim=-1)
                    rep = eng.lin_hv // eng.lin_hk
                    qg = l2norm(qg.view(B_act, L_in, eng.lin_hk, eng.lin_dk).repeat_interleave(rep, dim=2).transpose(1, 2).float()) * (eng.lin_dk ** -0.5)
                    kg = l2norm(kg.view(B_act, L_in, eng.lin_hk, eng.lin_dk).repeat_interleave(rep, dim=2).transpose(1, 2).float())
                    vg = vg.view(B_act, L_in, eng.lin_hv, eng.lin_dv).transpose(1, 2).float()
                    z = F.linear(x_in, g["z"]).view(B_act, L_in, eng.lin_hv, eng.lin_dv)
                    beta = torch.sigmoid(F.linear(x_in, g["b"]).float()).transpose(1, 2)
                    dec = (-g["A_log"].exp() * F.softplus(F.linear(x_in, g["a"]).float() + g["dt_bias"])).transpose(1, 2)

                    S = st["S"] if all_active else st["S"].index_select(0, act_dev)
                    if L_in == 1:
                        S = S * dec[:, :, 0].exp()[..., None, None]
                        mem = torch.einsum("bhkv,bhk->bhv", S, kg[:, :, 0])
                        dlt = (vg[:, :, 0] - mem) * beta[:, :, 0].unsqueeze(-1)
                        S = S + kg[:, :, 0].unsqueeze(-1) * dlt.unsqueeze(-2)
                        cf = torch.einsum("bhkv,bhk->bhv", S, qg[:, :, 0]).unsqueeze(1).reshape(-1, eng.lin_dv)
                    elif L_in >= 64:
                        # Fast chunked GDN update for long sparse-prefill chunks!
                        qg_c = qg[:, :, :, :].transpose(1, 2)  # already L2-normed; use step loop for exact state continuity from S
                        outs = torch.empty_like(vg)
                        for ti in range(L_in):
                            S = S * dec[:, :, ti].exp()[..., None, None]
                            mem = torch.einsum("bhkv,bhk->bhv", S, kg[:, :, ti])
                            dlt = (vg[:, :, ti] - mem) * beta[:, :, ti].unsqueeze(-1)
                            S = S + kg[:, :, ti].unsqueeze(-1) * dlt.unsqueeze(-2)
                            outs[:, :, ti] = torch.einsum("bhkv,bhk->bhv", S, qg[:, :, ti])
                        del qg_c
                        cf = outs.transpose(1, 2).contiguous().reshape(-1, eng.lin_dv)
                    else:
                        outs = torch.empty_like(vg)
                        for ti in range(L_in):
                            S = S * dec[:, :, ti].exp()[..., None, None]
                            mem = torch.einsum("bhkv,bhk->bhv", S, kg[:, :, ti])
                            dlt = (vg[:, :, ti] - mem) * beta[:, :, ti].unsqueeze(-1)
                            S = S + kg[:, :, ti].unsqueeze(-1) * dlt.unsqueeze(-2)
                            outs[:, :, ti] = torch.einsum("bhkv,bhk->bhv", S, qg[:, :, ti])
                        cf = outs.transpose(1, 2).contiguous().reshape(-1, eng.lin_dv)

                    if all_active:
                        st["S"] = S
                    else:
                        st["S"].index_copy_(0, act_dev, S)
                    cf = (cf * torch.rsqrt(cf.pow(2).mean(-1, keepdim=True) + eng.eps)) * g["norm_w"] * torch.sigmoid(z.float().reshape(-1, eng.lin_dv))
                    attn_out = F.linear(cf.to(x_in.dtype).view(B_act, L_in, eng.lin_hv * eng.lin_dv), g["out"])
                else:
                    at = ld["attn"]
                    cos_s, sin_s = eng.get_cos_sin(L_in, start_pos, dev)
                    qr_raw, gate = torch.chunk(F.linear(x_in, at["q_proj"]).view(B_act, L_in, eng.hq, eng.d_head * 2), 2, dim=-1)
                    qp = eng.rms_1plus(qr_raw, at["q_norm"]).transpose(1, 2)
                    kp = eng.rms_1plus(F.linear(x_in, at["k_proj"]).view(B_act, L_in, eng.hkv, eng.d_head), at["k_norm"]).transpose(1, 2)
                    vp = F.linear(x_in, at["v_proj"]).view(B_act, L_in, eng.hkv, eng.d_head).transpose(1, 2)

                    qr = eng.apply_p_rope(qp, cos_s[None, None, :, :], sin_s[None, None, :, :])
                    kr = eng.apply_p_rope(kp, cos_s[None, None, :, :], sin_s[None, None, :, :])

                    if all_active:
                        st["k_buf"][:, :, start_pos : start_pos + L_in, :] = kr
                        st["v_buf"][:, :, start_pos : start_pos + L_in, :] = vp
                    else:
                        st["k_buf"][act_dev, :, start_pos : start_pos + L_in, :] = kr
                        st["v_buf"][act_dev, :, start_pos : start_pos + L_in, :] = vp

                    iqk_c = F.linear(x_in, at["iqk_proj"])  # [B_act, L_in, 640]
                    iq_c, ik_c = torch.split(iqk_c, [512, 128], dim=-1)
                    qn_c = eng.rms_1plus(iq_c.view(B_act, L_in, 4, 128), at["iq_norm"])
                    qr_idx_c = eng.apply_p_rope(qn_c, cos_s[:, None, :], sin_s[:, None, :]).float()  # [B_act, L_in, 4, 128]
                    ik_c_f = ik_c.float()

                    ao_arms = torch.empty((B_act, eng.hkv, eng.gqa, L_in, eng.d_head), dtype=torch.bfloat16, device=dev)
                    cos_grp = cos_grp_by_dev[dev]
                    sin_grp = sin_grp_by_dev[dev]
                    inv_freq_dev = eng.inv_freq_by_dev[dev]

                    for ti in range(L_in):
                        cur_pos = start_pos + ti
                        T_cur = cur_pos + 1
                        own_group = cur_pos // 4
                        rem_slot = cur_pos - own_group * 4

                        # 1. Update 4-token tail buffer & finalize compressed group when `rem_slot == 3`
                        if all_active:
                            st["ik_rem"][:, rem_slot, :] = ik_c_f[:, ti, :]
                        else:
                            st["ik_rem"][act_dev, rem_slot, :] = ik_c_f[:, ti, :]

                        # Note: in official `select_compression_indices`, `own_group` is ALWAYS excluded from `topk`
                        # even when `rem_slot == 3` (its 4 causal tokens are unconditionally retained in `own_tokens`!),
                        # so `qsa_k_raw[:, :own_group]` and `mu_rot_sum` over `1 .. own_group - 1` are already complete
                        # BEFORE scoring `cur_pos`, and any newly completed `own_group` is used starting at `cur_pos + 1`!
                        mu_cnt_before = st["mu_cnt"]

                        for bi, ai in enumerate(active):
                            _, qmode, bud = arm_specs[ai]
                            qa_i = qr[bi, :, ti : ti + 1, :].view(eng.hkv, eng.gqa, 1, eng.d_head)
                            k_prior = max(1, (bud - 4) // 4)

                            if T_cur <= bud or own_group <= k_prior:
                                k_all = st["k_buf"][ai, :, :T_cur, :]
                                v_all = st["v_buf"][ai, :, :T_cur, :]
                                lg = torch.matmul(qa_i, k_all.unsqueeze(1).transpose(-1, -2)).float() * scale
                                pr = F.softmax(lg, dim=-1).to(torch.bfloat16)
                                ao_arms[bi, :, :, ti : ti + 1, :] = torch.matmul(pr, v_all.unsqueeze(1))
                            else:
                                if li == eng.qsa_layer_ids[0]:
                                    sparse_steps_triggered[ai] += 1
                                is_csa = (qmode == "zerotrain_csa4to1_stacked")
                                k_prior_bank = (
                                    st["qsa_k_csa"][ai, :own_group, :]
                                    if (is_csa and st["qsa_k_csa"] is not None)
                                    else st["qsa_k_raw"][ai, :own_group, :]
                                )
                                if qmode == "raw" or mu_cnt_before <= 0:
                                    mu_rot64 = None
                                elif is_csa and st["csa_mu_rot_sum"] is not None:
                                    mu_rot64 = st["csa_mu_rot_sum"][ai] / float(mu_cnt_before)
                                else:
                                    mu_rot64 = st["mu_rot_sum"][ai] / float(mu_cnt_before)
                                sc_g = self._score_prior_groups(
                                    qr_idx=qr_idx_c[bi, ti],
                                    k_raw_prior=k_prior_bank,
                                    qmode=qmode,
                                    mu_k_rot64=mu_rot64,
                                    cos_g_int=cos_grp[1:own_group] if qmode != "raw" else None,
                                    sin_g_int=sin_grp[1:own_group] if qmode != "raw" else None,
                                    inv_freq=inv_freq_dev,
                                )
                                sel_g = sc_g.topk(k_prior, dim=-1).indices.sort().values
                                prior_tok_idx = (sel_g.unsqueeze(-1) * 4 + torch.arange(4, device=dev)).reshape(-1)
                                own_tok_idx = torch.arange(own_group * 4, T_cur, device=dev, dtype=torch.long)
                                tok_idx = torch.cat([prior_tok_idx, own_tok_idx], dim=0)

                                k_sel = st["k_buf"][ai].index_select(1, tok_idx)
                                v_sel = st["v_buf"][ai].index_select(1, tok_idx)
                                lg = torch.matmul(qa_i, k_sel.unsqueeze(1).transpose(-1, -2)).float() * scale
                                pr = F.softmax(lg, dim=-1).to(torch.bfloat16)
                                ao_arms[bi, :, :, ti : ti + 1, :] = torch.matmul(pr, v_sel.unsqueeze(1))

                        if rem_slot == 3:
                            g_idx = own_group
                            rem_act = st["ik_rem"] if all_active else st["ik_rem"].index_select(0, act_dev)  # [B_act, 4, 128]
                            ik_bar_new = rem_act.mean(dim=1)  # [B_act, 128]
                            ik_grp_new = eng.rms_1plus(ik_bar_new.to(x_in.dtype), at["ik_norm"]).float()
                            k_raw_new = eng.apply_p_rope(
                                ik_grp_new.to(x_in.dtype),
                                cos_grp[g_idx : g_idx + 1],
                                sin_grp[g_idx : g_idx + 1],
                            ).float()
                            if all_active:
                                st["qsa_k_raw"][:, g_idx, :] = k_raw_new
                                if g_idx >= 1:
                                    st["mu_rot_sum"] = st["mu_rot_sum"] + ik_grp_new[:, :64]
                            else:
                                st["qsa_k_raw"][act_dev, g_idx, :] = k_raw_new
                                if g_idx >= 1:
                                    st["mu_rot_sum"][act_dev] = st["mu_rot_sum"][act_dev] + ik_grp_new[:, :64]

                            if has_csa_arm and st["qsa_k_csa"] is not None:
                                k_d_grp = max(2, min_bud // 4)
                                if g_idx == 0:
                                    if all_active:
                                        st["qsa_k_csa"][:, 0, :] = k_raw_new
                                        st["csa_dense_bars"][:, 0, :] = ik_bar_new
                                    else:
                                        st["qsa_k_csa"][act_dev, 0, :] = k_raw_new
                                        st["csa_dense_bars"][act_dev, 0, :] = ik_bar_new
                                else:
                                    lv_new = (rem_act.pow(2).mean(dim=(1, 2)).unsqueeze(-1) - ik_bar_new.pow(2).mean(dim=-1, keepdim=True)).clamp_min(0.0)
                                    if all_active:
                                        st["csa_lost_var_sum"] = st["csa_lost_var_sum"] + lv_new
                                        lv_sum_act = st["csa_lost_var_sum"]
                                    else:
                                        st["csa_lost_var_sum"][act_dev] = st["csa_lost_var_sum"][act_dev] + lv_new
                                        lv_sum_act = st["csa_lost_var_sum"][act_dev]

                                    if g_idx < k_d_grp - 1:
                                        if all_active:
                                            st["csa_dense_bars"][:, g_idx, :] = ik_bar_new
                                        else:
                                            st["csa_dense_bars"][act_dev, g_idx, :] = ik_bar_new
                                    elif g_idx == k_d_grp - 1:
                                        if all_active:
                                            st["csa_dense_bars"][:, g_idx, :] = ik_bar_new
                                            bars_1_d = st["csa_dense_bars"][:, 1:k_d_grp, :]
                                        else:
                                            st["csa_dense_bars"][act_dev, g_idx, :] = ik_bar_new
                                            bars_1_d = st["csa_dense_bars"][act_dev, 1:k_d_grp, :]
                                        lv_d = (lv_sum_act / float(k_d_grp - 1)).unsqueeze(1)  # [B_act, 1, 1]
                                        den_d = torch.sqrt(bars_1_d.pow(2).mean(dim=-1, keepdim=True) + lv_d + eng.eps)
                                        k_pre_d = (bars_1_d / den_d) * (1.0 + at["ik_norm"].float())
                                        k_rot_d = eng.apply_p_rope(
                                            k_pre_d.to(x_in.dtype),
                                            cos_grp[1:k_d_grp].unsqueeze(0),
                                            sin_grp[1:k_d_grp].unsqueeze(0),
                                        ).float()
                                        if all_active:
                                            st["qsa_k_csa"][:, 1:k_d_grp, :] = k_rot_d
                                            st["csa_mu_rot_sum"] = k_pre_d[:, :, :64].sum(dim=1)
                                        else:
                                            st["qsa_k_csa"][act_dev, 1:k_d_grp, :] = k_rot_d
                                            st["csa_mu_rot_sum"][act_dev] = k_pre_d[:, :, :64].sum(dim=1)
                                    else:
                                        lv_cur = lv_sum_act / float(g_idx)  # [B_act, 1]
                                        den_n = torch.sqrt(ik_bar_new.pow(2).mean(dim=-1, keepdim=True) + lv_cur + eng.eps)
                                        k_csa_pre_n = (ik_bar_new / den_n) * (1.0 + at["ik_norm"].float())
                                        k_csa_new = eng.apply_p_rope(
                                            k_csa_pre_n.to(x_in.dtype),
                                            cos_grp[g_idx : g_idx + 1],
                                            sin_grp[g_idx : g_idx + 1],
                                        ).float()
                                        if all_active:
                                            st["qsa_k_csa"][:, g_idx, :] = k_csa_new
                                            st["csa_mu_rot_sum"] = st["csa_mu_rot_sum"] + k_csa_pre_n[:, :64]
                                        else:
                                            st["qsa_k_csa"][act_dev, g_idx, :] = k_csa_new
                                            st["csa_mu_rot_sum"][act_dev] = st["csa_mu_rot_sum"][act_dev] + k_csa_pre_n[:, :64]

                            if g_idx >= 1:
                                st["mu_cnt"] += 1

                    ao_flat = ao_arms.permute(0, 3, 1, 2, 4).contiguous().view(B_act, L_in, eng.hq * eng.d_head)
                    attn_out = F.linear(ao_flat * torch.sigmoid(gate.reshape(B_act, L_in, eng.hq * eng.d_head)), at["o_proj"])

                hx = hyper_orig + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
                x_mlp_in, hyper_orig2, inj_w2 = eng.apply_hc(hx, ld["mlp_hc"])
                mlp_out = eng.run_moe_mlp(x_mlp_in, ld)
                hx = hyper_orig2 + (mlp_out.unsqueeze(-2) * inj_w2.unsqueeze(-1)).flatten(-2)

            last_h = eng.apply_hc(hx[:, -1:, :], eng.final_hc)
            logits_last = F.linear(last_h[:, 0, :], eng.lm_head_w).float()
            if not logits_last.isfinite().all():
                raise FloatingPointError(f"Non-finite LM logits at pos {start_pos + L_in - 1}")
            return logits_last

        # ----------------------------------------------------------------------
        # Phase 2: Exact Arm-Specific Sparse QSA Prefill on `[P_dense .. L_p - 1]`
        #          (Runs when `L_p > 2048` so Prefill > 2048 ALSO uses exact Sparse QSA, matching Official HF 100%!)
        # ----------------------------------------------------------------------
        all_arm_ids = list(range(A))
        tail_prompt_ids = prompt_ids[P_dense:]
        assert len(tail_prompt_ids) >= 1
        PREFILL_CHUNK = 256
        logits_last: Optional[torch.Tensor] = None
        for c0 in range(0, len(tail_prompt_ids), PREFILL_CHUNK):
            sub_ids = tail_prompt_ids[c0 : c0 + PREFILL_CHUNK]
            sub_2d = torch.tensor([sub_ids], dtype=torch.long).expand(A, -1).contiguous()
            logits_last = _forward_chunk(sub_2d, start_pos=P_dense + c0, active=all_arm_ids)
        assert logits_last is not None

        # ----------------------------------------------------------------------
        # Phase 3: Unmodified Factory Greedy Autoregressive Decode (`0` artificial force_close!)
        # ----------------------------------------------------------------------
        gen_ids: List[List[int]] = [[] for _ in range(A)]
        ended: List[Optional[str]] = [None] * A
        last_prog_ts = time.time()

        nxt_list = logits_last.argmax(dim=-1).cpu().tolist()
        nxt_full = [0] * A
        for ai in range(A):
            tid = int(nxt_list[ai])
            nxt_full[ai] = tid
            if tid in stop_ids:
                ended[ai] = "eos"
            else:
                gen_ids[ai].append(tid)

        cur_2d = torch.tensor(nxt_full, dtype=torch.long).view(A, 1)

        for step in range(1, cap):
            active = [ai for ai in range(A) if ended[ai] is None]
            if not active:
                break
            cur_act = cur_2d if len(active) == A else cur_2d.index_select(0, torch.tensor(active, dtype=torch.long))
            logits_step = _forward_chunk(cur_act, start_pos=L_p + step - 1, active=active)
            nxt_step = logits_step.argmax(dim=-1).cpu().tolist()

            for bi, ai in enumerate(active):
                tid = int(nxt_step[bi])
                nxt_full[ai] = tid
                if tid in stop_ids:
                    ended[ai] = "eos"
                else:
                    gen_ids[ai].append(tid)

            if all(e is not None for e in ended):
                break
            cur_2d = torch.tensor(nxt_full, dtype=torch.long).view(A, 1)

            if progress_cb is not None and (step + 1) % 256 == 0 and (time.time() - last_prog_ts) >= 25.0:
                last_prog_ts = time.time()
                progress_cb(step + 1, cap, sum(e is None for e in ended))

        out: Dict[str, Dict[str, Any]] = {}
        for ai, (aname, _, _) in enumerate(arm_specs):
            g_i = gen_ids[ai]
            end_reason = ended[ai] or "limit"
            raw_txt = eng.tokenizer.decode(g_i, skip_special_tokens=False)
            out[aname] = {
                "raw_text": raw_txt,
                "gen_ids": g_i,
                "tokens": len(g_i),
                "total_seq_len": L_p + len(g_i),
                "sparse_steps": sparse_steps_triggered[ai],
                "capped": (end_reason == "limit"),
                "end_reason": end_reason,
            }
        del live
        return out


def summarize_guardrail_records(records: List[Dict[str, Any]], shard_id: int, num_shards: int, total_target: int, t_start: float) -> Dict[str, Any]:
    arm_names = list(dict.fromkeys([a[0] for a in GUARDRAIL_3ARMS_WITH_CSA4TO1]))

    def _agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {}
        out: Dict[str, Any] = {
            "n": len(sub),
            "mean_prompt_len": round(float(np.mean([r["prompt_len"] for r in sub])), 1),
            "bitwise_exact_2048_pct": round(100.0 * float(np.mean([1.0 if r.get("exact_token_match_2048") else 0.0 for r in sub])), 2),
            "arms": {},
            "paired": {},
        }
        for a in arm_names:
            sa = [r["arms"][a] for r in sub if a in r["arms"]]
            if not sa:
                continue
            closed_toks = [x["tokens"] for x in sa if x["think_closed"]]
            out["arms"][a] = {
                "score": round(float(np.mean([x["score"] for x in sa])), 2),
                "em_pct": round(float(np.mean([x["em"] for x in sa])), 2),
                "closed_pct": round(float(np.mean([100.0 * int(x["think_closed"]) for x in sa])), 2),
                "mean_tokens": round(float(np.mean([x["tokens"] for x in sa])), 1),
                "median_tokens": round(float(np.median([x["tokens"] for x in sa])), 1),
                "mean_tokens_closed": round(float(np.mean(closed_toks)), 1) if closed_toks else 0.0,
                "mean_total_seq_len": round(float(np.mean([x["total_seq_len"] for x in sa])), 1),
                "mean_sparse_steps": round(float(np.mean([x["sparse_steps"] for x in sa])), 1),
                "mean_doubt_count": round(float(np.mean([x["doubt_count"] for x in sa])), 2),
            }
        for tag, ba, na in [
            ("bf16_2048", "bf16_raw_2048", "bf16_zerotrain_2048"),
            ("csa4to1_vs_raw_2048", "bf16_raw_2048", "bf16_csa4to1_zt_2048"),
            ("csa4to1_vs_zt_2048", "bf16_zerotrain_2048", "bf16_csa4to1_zt_2048"),
        ]:
            if ba in out["arms"] and na in out["arms"]:
                out["paired"][tag] = {
                    "score": paired_bootstrap_ci([r["arms"][ba]["score"] for r in sub], [r["arms"][na]["score"] for r in sub]),
                    "mcnemar_em_p": round(exact_mcnemar_pvalue([1 if r["arms"][ba]["em"] == 100 else 0 for r in sub], [1 if r["arms"][na]["em"] == 100 else 0 for r in sub]), 6),
                    "wins": sum(1 for r in sub if r["arms"][na]["score"] > r["arms"][ba]["score"] + 1e-6),
                    "losses": sum(1 for r in sub if r["arms"][na]["score"] < r["arms"][ba]["score"] - 1e-6),
                    "ties": sum(1 for r in sub if abs(r["arms"][na]["score"] - r["arms"][ba]["score"]) <= 1e-6),
                    "tokens": paired_bootstrap_ci([float(r["arms"][ba]["tokens"]) for r in sub], [float(r["arms"][na]["tokens"]) for r in sub]),
                }
        return out

    suites = sorted(set(r["suite"] for r in records))
    by_suite = {s: _agg([r for r in records if r["suite"] == s]) for s in suites}

    def _ref_seq_len(r: Dict[str, Any]) -> int:
        if "bf16_raw_2048" in r["arms"]:
            return int(r["arms"]["bf16_raw_2048"]["total_seq_len"])
        return int(next(iter(r["arms"].values()))["total_seq_len"])

    buckets = {
        "bucket1_le_2048_exact_identity": [r for r in records if _ref_seq_len(r) <= 2048],
        "bucket2_2049_to_4096_crossover": [r for r in records if 2048 < _ref_seq_len(r) <= 4096],
        "bucket3_gt_4096_long_cot_or_med_ctx": [r for r in records if _ref_seq_len(r) > 4096],
    }
    by_total_len_bucket = {k: _agg(v) for k, v in buckets.items() if v}

    math_recs = [r for r in records if r["suite"] in ("aime_24_25", "math500_hard", "gsm8k_short")]
    lb28_recs = [r for r in records if r["suite"].startswith("lb_")]

    overall = _agg(records)
    flat_metrics = {
        "completed": float(len(records)),
        "raw2048_score": overall.get("arms", {}).get("bf16_raw_2048", {}).get("score", 0.0),
        "zt2048_score": overall.get("arms", {}).get("bf16_zerotrain_2048", {}).get("score", 0.0),
        "csa4to1_zt2048_score": overall.get("arms", {}).get("bf16_csa4to1_zt_2048", {}).get("score", 0.0),
    }
    return {
        "model": "Qwen4-35B-A3B (40L 100% Factory-Aligned Prefill+Decode Dynamic QSA, BF16, B=2048, 0-Hyperparam Dirichlet Eq.6-7)",
        "shard_id": shard_id,
        "num_shards": num_shards,
        "completed": len(records),
        "total_target": total_target,
        "elapsed_hours": round((time.time() - t_start) / 3600.0, 2),
        "overall": overall,
        "short_prompt_math_all": _agg(math_recs),
        "medium_prompt_2k_8k_all": _agg(lb28_recs),
        "by_suite": by_suite,
        "by_total_len_bucket": by_total_len_bucket,
        "flat_metrics": flat_metrics,
    }


def write_rtp_report(shard_id: int, num_shards: int, summary_payload: Dict[str, Any], out_jsonl_rel: str) -> None:
    rp = os.environ.get("RTP_REPORT_PATH")
    if not rp:
        return
    try:
        with open(rp, "w", encoding="utf-8") as f:
            json.dump({
                "schema": "rtp.report/v1",
                "task": "biasfree_qwen4_factory_qsa_guardrail_0k8k",
                "data": {"eval": {"uri": "local://qwen4_factory_qsa_0k_8k_200", "fingerprint": f"qwen4-factory-qsa-s{shard_id}of{num_shards}"}},
                "metrics": summary_payload.get("flat_metrics", {}),
                "predictions": [out_jsonl_rel],
            }, f, ensure_ascii=False)
    except Exception:
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--cap", type=int, default=12288)
    ap.add_argument("--effort", type=str, default="high")
    ap.add_argument("--mode", type=str, default="2arm", choices=["2arm", "3arm_csa", "csa_only"])
    ap.add_argument("--suites", type=str, default="all", help="Comma-separated suite filter or 'all'")
    ap.add_argument("--out-dir", type=str, default="./outputs")
    args = ap.parse_args()

    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_p = HERE / "data" / "guardrail_0k_to_8k_suite.jsonl"
    all_rows = [json.loads(line) for line in open(data_p, encoding="utf-8") if line.strip()]
    if args.suites != "all":
        keep_s = {x.strip() for x in args.suites.split(",") if x.strip()}
        all_rows = [r for r in all_rows if r["suite"] in keep_s]
    my_rows = all_rows[args.shard_id :: args.num_shards]

    active_arms: Tuple[Tuple[str, str, int], ...]
    if args.mode == "3arm_csa":
        active_arms = GUARDRAIL_3ARMS_WITH_CSA4TO1
        pfx = "qwen4_35b_guardrail_3arm_csa4to1"
    elif args.mode == "csa_only":
        active_arms = (("bf16_csa4to1_zt_2048", "zerotrain_csa4to1_stacked", 2048),)
        pfx = "qwen4_35b_guardrail_csa4to1_only"
    else:
        active_arms = GUARDRAIL_ARMS
        pfx = "qwen4_35b_guardrail_0k8k"

    engine = NativeQwen4PipelineEngine(args.model_dir)
    runner = FactoryAlignedQwen4Runner(engine)

    shard_jsonl = out_dir / f"{pfx}_shard{args.shard_id}of{args.num_shards}.jsonl"
    summary_json = out_dir / f"{pfx}_shard{args.shard_id}of{args.num_shards}_summary.json"

    records: List[Dict[str, Any]] = []
    done_ids = set()
    if shard_jsonl.exists():
        for line in open(shard_jsonl, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                records.append(r)
                done_ids.add(r["id"])

    pending_rows = [r for r in my_rows if r["id"] not in done_ids]
    print(
        f"[Qwen4 Factory-QSA Guardrail 0K-8K s{args.shard_id}/{args.num_shards}] Queue={len(my_rows)} items "
        f"(pending={len(pending_rows)}, cap={args.cap}, 2 arms @ BF16+2048, full_ple_in_ram={engine.ple_full_table is not None})!",
        flush=True,
    )
    update_rtp_progress(len(records), len(my_rows), t_start, "Qwen4-35B loaded, starting 100% factory-QSA 0K-8K evaluation")

    for idx_p, row in enumerate(pending_rows):
        if engine.ple_full_table is None and idx_p % 10 == 0:
            warm_gids = set()
            for r_sub in pending_rows[idx_p : idx_p + 10]:
                pids = render_guardrail_prompt(engine.tokenizer, r_sub, effort=args.effort)
                g_sub = compute_sequence_ngram_ids(torch.tensor([pids], dtype=torch.long), engine.ple_spec)
                warm_gids.update(g_sub.reshape(-1).tolist())
            engine.warm_ple_global_ids(warm_gids)

        t0 = time.time()
        prompt_ids = render_guardrail_prompt(engine.tokenizer, row, effort=args.effort)

        def _prog(cur_step: int, tot_cap: int, n_act: int) -> None:
            update_rtp_progress(
                len(records),
                len(my_rows),
                t_start,
                f"[{len(records)+1}/{len(my_rows)}] {row['id']} (P={len(prompt_ids)}) step {cur_step}/{tot_cap} ({n_act}/{len(active_arms)} arms)",
            )

        raw_outs = runner.run_item_factory_qsa(
            prompt_ids=prompt_ids,
            arm_specs=active_arms,
            cap=args.cap,
            progress_cb=_prog,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        exact_2048 = (
            raw_outs["bf16_raw_2048"]["gen_ids"] == raw_outs["bf16_zerotrain_2048"]["gen_ids"]
            if ("bf16_raw_2048" in raw_outs and "bf16_zerotrain_2048" in raw_outs)
            else False
        )

        rec: Dict[str, Any] = {
            "id": row["id"],
            "suite": row["suite"],
            "sub_domain": row.get("sub_domain", ""),
            "kind": row["kind"],
            "prompt_len": len(prompt_ids),
            "total_sec": round(time.time() - t0, 2),
            "answer_gold": str(row.get("answer", "")),
            "exact_token_match_2048": bool(exact_2048),
            "arms": {},
        }
        for aname, _, _ in active_arms:
            ro = raw_outs[aname]
            graded = grade_guardrail_prediction(row, ro["raw_text"], ro["tokens"], ro["capped"], tok=engine.tokenizer, open_think=True)
            cot_part = ro["raw_text"].split("</think>")[0]
            rep8, rec5 = count_rep8_and_recopy5(cot_part, str(row.get("context", ""))[:12000])
            rec["arms"][aname] = {
                **graded,
                "total_seq_len": ro["total_seq_len"],
                "sparse_steps": ro["sparse_steps"],
                "end_reason": ro["end_reason"],
                "rep8_loops": rep8,
                "prefix_recopy5": rec5,
                "cot_tail": cot_part[-240:],
            }
        del raw_outs

        records.append(rec)
        done_ids.add(row["id"])
        with open(shard_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()

        sum_payload = summarize_guardrail_records(records, args.shard_id, args.num_shards, len(my_rows), t_start)
        summary_json.write_text(json.dumps(sum_payload, indent=2, ensure_ascii=False))
        update_rtp_progress(len(records), len(my_rows), t_start, f"{row['id']} done")

        a = rec["arms"]
        arm_msg = " -> ".join(f"{k}={v['score']:.1f}({v['tokens']}t)" for k, v in a.items())
        print(
            f"[FactoryQSA({args.mode}) s{args.shard_id}/{args.num_shards} | {len(records)}/{len(my_rows)} | {row['id']} | P={len(prompt_ids)} | {rec['total_sec']:.1f}s] {arm_msg}",
            flush=True,
        )

    final_sum = summarize_guardrail_records(records, args.shard_id, args.num_shards, len(my_rows), t_start)
    summary_json.write_text(json.dumps(final_sum, indent=2, ensure_ascii=False))
    write_rtp_report(args.shard_id, args.num_shards, final_sum, f"outputs/{shard_jsonl.name}")
    print(f"=== [DONE] Factory-QSA Guardrail 0K-8K shard {args.shard_id}/{args.num_shards}: {len(records)} items written ===", flush=True)


if __name__ == "__main__":
    main()

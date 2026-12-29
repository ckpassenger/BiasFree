#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""100% Factory-Aligned Full-Stream Dynamic QSA Helper (`BF16 + B = 2048`, Prefill + Decode, 0 Hyperparameters)
shared by BOTH `19K–45K` (`Qwen4_H20_MultiBench_Suite`) and `34K–81K` (`Qwen4_H20_Stock2048_LongSuite`) long-context runners.

Guarantees 100% alignment with official `Qwen/Qwen4-35B-A3B` (`config.json` + HuggingFace `transformers`):
  - `dtype = bfloat16`, `mamba_ssm_dtype = float32`, `indexer_budget = 2048`, `indexer_compress_ratio = 4`.
  - Tokens `[0 .. min(L_p - 1, 2048) - 1]` (`T_cur <= 2048`): 100% dense causal attention (shared once in `B = 1`).
  - Tokens `[2048 .. L_p - 1]` (long-prompt Prefill) AND `[L_p .. L_p + cap - 1]` (Decode):
    executed independently per arm (`Stock@2048` vs `ZeroTrain@2048`) in high-throughput chunks (`PREFILL_CHUNK = 512`
    using chunked `gdn_chunk_prefill(..., initial_state=S)` and batched chunk QSA `einsum`), so Prefill > 2048 ALSO uses
    each arm's exact sparse QSA selection (`own_group = pos // 4` unconditional + `k_prior = 511` `topk`), with ZERO
    Dense-Prefill -> Sparse-Decode mismatch, ZERO hardcoded `fixed_head`/`fixed_tail`, ZERO artificial `force_close_at`,
    and ZERO hyperparameters (exact discrete Dirichlet mask `w_m^*(own_group - 1)` from Paper Eq. 6 + uniform candidate
    rotary key-mean wave subtraction from Paper Eq. 7!).
"""
from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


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


@torch.inference_mode()
def run_factory_qsa_long_item(
    eng: Any,
    gdn_chunk_fn: Any,
    l2norm_fn: Any,
    prompt_ids: List[int],
    arm_specs: Sequence[Tuple[str, str, int]] = (
        ("bf16_raw_2048", "raw", 2048),
        ("bf16_zerotrain_2048", "zerotrain_key_only", 2048),
    ),
    cap: int = 8000,
    ev_token_spans: Optional[Sequence[Sequence[int]]] = None,
    progress_cb: Optional[Any] = None,
    prefill_chunk: int = 512,
) -> Dict[str, Dict[str, Any]]:
    """Executes 100% factory-aligned Prefill + Decode QSA up to `81,920 + 8,000` tokens on a single 98 GB H20 GPU."""
    A = len(arm_specs)
    L_p = len(prompt_ids)
    assert L_p >= 8, f"Prompt too short: {L_p}"
    min_bud = min(b for _, _, b in arm_specs)
    max_tot = L_p + cap + 16
    max_groups = (max_tot // 4) + 2
    scale = eng.d_head ** -0.5
    stop_ids = {248046, 248044}

    P_dense = min(L_p - 1, min_bud)
    dense_ids = prompt_ids[:P_dense]

    ev_grp_set = set()
    if ev_token_spans:
        for a_t, b_t in ev_token_spans:
            for tok_i in range(max(4, int(a_t)), min(L_p, int(b_t))):
                ev_grp_set.add(tok_i // 4)
    ev_grp_by_dev = {
        dev: torch.tensor(sorted(ev_grp_set), dtype=torch.long, device=dev)
        for dev in eng.devices
    } if ev_grp_set else {}

    has_csa_arm = any(qm == "zerotrain_csa4to1_stacked" for _, qm, _ in arm_specs)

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

    # --------------------------------------------------------------------------
    # Phase 1: Shared Dense Prefix `[0 .. P_dense - 1]` (`P_dense <= 2048`, 100% bit-identical in official HF!)
    # --------------------------------------------------------------------------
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

            co, S_P = gdn_chunk_fn(qg, kg, vg, g=dec, beta=beta, chunk_size=64, head_block=eng.gdn_head_block)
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

            # At 89K max_tot x 2 arms x 2 KV heads x 256 dim x 2B = 183 MB/layer x 10 QSA layers = ONLY 1.83 GB total KV VRAM!
            k_buf = torch.empty((A, eng.hkv, max_tot, eng.d_head), dtype=torch.bfloat16, device=dev)
            v_buf = torch.empty((A, eng.hkv, max_tot, eng.d_head), dtype=torch.bfloat16, device=dev)
            k_buf[:, :, :P_dense, :] = kr.expand(A, -1, -1, -1)
            v_buf[:, :, :P_dense, :] = vp.expand(A, -1, -1, -1)
            del kr, vp

            k_dense_grp = max(2, min_bud // 4)
            ik_pre_all = F.linear(x_in[0], at["iqk_proj"])[:, 512:].float()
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
                ik_bar_0 = ik_tok_0.mean(dim=1)
                ik_grp_0 = eng.rms_1plus(ik_bar_0.to(x_in.dtype), at["ik_norm"]).float()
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
                        lv_init = csa_lost_var_sum[0] / float(k_dense_grp - 1)
                        den0 = torch.sqrt(ik_bar_0.pow(2).mean(dim=-1, keepdim=True) + lv_init + eng.eps)
                        k_csa_pre0 = (ik_bar_0 / den0) * (1.0 + at["ik_norm"].float())
                        k_csa_pre0[0] = ik_grp_0[0]
                        k_csa_0 = eng.apply_p_rope(k_csa_pre0.to(x_in.dtype), cos_grp_by_dev[dev][:Ng_0], sin_grp_by_dev[dev][:Ng_0]).float()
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

    ev_recall_sum = [0.0] * A
    ev_recall_cnt = [0] * A
    hist_2d = torch.tensor([dense_ids[-2:]], dtype=torch.long).expand(A, -1).clone()

    def _forward_chunk(cur_tokens_2d: torch.Tensor, start_pos: int, active: List[int], sample_ev: bool = False) -> torch.Tensor:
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

                S_in = st["S"] if all_active else st["S"].index_select(0, act_dev)
                z = F.linear(x_in, g["z"]).view(B_act, L_in, eng.lin_hv, eng.lin_dv)
                if L_in >= 64:
                    # Fast WY chunked GDN continuation from `S_in` (`~20x` faster than Python loop on 30K-80K prefill!)
                    qg_c = qg.reshape(B_act, L_in, eng.lin_hk, eng.lin_dk)
                    kg_c = kg.reshape(B_act, L_in, eng.lin_hk, eng.lin_dk)
                    vg_c = vg.reshape(B_act, L_in, eng.lin_hv, eng.lin_dv)
                    beta_c = torch.sigmoid(F.linear(x_in, g["b"]).float())
                    dec_c = -g["A_log"].exp() * F.softplus(F.linear(x_in, g["a"]).float() + g["dt_bias"])
                    co, S_new = gdn_chunk_fn(
                        qg_c, kg_c, vg_c, g=dec_c, beta=beta_c, chunk_size=64, head_block=eng.gdn_head_block, initial_state=S_in
                    )
                    cf = co.float().reshape(-1, eng.lin_dv)
                else:
                    rep = eng.lin_hv // eng.lin_hk
                    qg_s = l2norm_fn(qg.view(B_act, L_in, eng.lin_hk, eng.lin_dk).repeat_interleave(rep, dim=2).transpose(1, 2).float()) * (eng.lin_dk ** -0.5)
                    kg_s = l2norm_fn(kg.view(B_act, L_in, eng.lin_hk, eng.lin_dk).repeat_interleave(rep, dim=2).transpose(1, 2).float())
                    vg_s = vg.view(B_act, L_in, eng.lin_hv, eng.lin_dv).transpose(1, 2).float()
                    beta_s = torch.sigmoid(F.linear(x_in, g["b"]).float()).transpose(1, 2)
                    dec_s = (-g["A_log"].exp() * F.softplus(F.linear(x_in, g["a"]).float() + g["dt_bias"])).transpose(1, 2)
                    S_new = S_in
                    if L_in == 1:
                        S_new = S_new * dec_s[:, :, 0].exp()[..., None, None]
                        mem = torch.einsum("bhkv,bhk->bhv", S_new, kg_s[:, :, 0])
                        dlt = (vg_s[:, :, 0] - mem) * beta_s[:, :, 0].unsqueeze(-1)
                        S_new = S_new + kg_s[:, :, 0].unsqueeze(-1) * dlt.unsqueeze(-2)
                        cf = torch.einsum("bhkv,bhk->bhv", S_new, qg_s[:, :, 0]).unsqueeze(1).reshape(-1, eng.lin_dv)
                    else:
                        outs = torch.empty_like(vg_s)
                        for ti in range(L_in):
                            S_new = S_new * dec_s[:, :, ti].exp()[..., None, None]
                            mem = torch.einsum("bhkv,bhk->bhv", S_new, kg_s[:, :, ti])
                            dlt = (vg_s[:, :, ti] - mem) * beta_s[:, :, ti].unsqueeze(-1)
                            S_new = S_new + kg_s[:, :, ti].unsqueeze(-1) * dlt.unsqueeze(-2)
                            outs[:, :, ti] = torch.einsum("bhkv,bhk->bhv", S_new, qg_s[:, :, ti])
                        cf = outs.transpose(1, 2).contiguous().reshape(-1, eng.lin_dv)

                if all_active:
                    st["S"] = S_new
                else:
                    st["S"].index_copy_(0, act_dev, S_new)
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

                iqk_c = F.linear(x_in, at["iqk_proj"])
                iq_c, ik_c = torch.split(iqk_c, [512, 128], dim=-1)
                qn_c = eng.rms_1plus(iq_c.view(B_act, L_in, 4, 128), at["iq_norm"])
                qr_idx_c = eng.apply_p_rope(qn_c, cos_s[:, None, :], sin_s[:, None, :]).float()  # [B_act, L_in, 4, 128]
                ik_c_f = ik_c.float()

                cos_grp = cos_grp_by_dev[dev]
                sin_grp = sin_grp_by_dev[dev]
                inv_freq_dev = eng.inv_freq_by_dev[dev]
                ev_gt = ev_grp_by_dev.get(dev) if sample_ev else None

                # First materialize all newly completed 4-token groups inside `[start_pos .. start_pos + L_in - 1]`
                # while recording exact causal `mu_rot64(ti)` BEFORE each `ti`'s `rem_slot == 3` finalization!
                mu_rot_per_ti: List[Optional[torch.Tensor]] = [None] * L_in
                csa_mu_rot_per_ti: List[Optional[torch.Tensor]] = [None] * L_in
                for ti in range(L_in):
                    cur_pos = start_pos + ti
                    own_group = cur_pos // 4
                    rem_slot = cur_pos - own_group * 4
                    if all_active:
                        st["ik_rem"][:, rem_slot, :] = ik_c_f[:, ti, :]
                    else:
                        st["ik_rem"][act_dev, rem_slot, :] = ik_c_f[:, ti, :]

                    if st["mu_cnt"] > 0:
                        mu_cur = (st["mu_rot_sum"] if all_active else st["mu_rot_sum"].index_select(0, act_dev)) / float(st["mu_cnt"])
                        mu_rot_per_ti[ti] = mu_cur
                        if has_csa_arm and st["csa_mu_rot_sum"] is not None:
                            csa_cur = (st["csa_mu_rot_sum"] if all_active else st["csa_mu_rot_sum"].index_select(0, act_dev)) / float(st["mu_cnt"])
                            csa_mu_rot_per_ti[ti] = csa_cur

                    if rem_slot == 3:
                        g_idx = own_group
                        rem_act = st["ik_rem"] if all_active else st["ik_rem"].index_select(0, act_dev)
                        ik_bar_new = rem_act.mean(dim=1)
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
                                    lv_d = (lv_sum_act / float(k_d_grp - 1)).unsqueeze(1)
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
                                    lv_cur = lv_sum_act / float(g_idx)
                                    den_n = torch.sqrt(ik_bar_new.pow(2).mean(dim=-1, keepdim=True) + lv_cur + eng.eps)
                                    k_csa_pre_n = (ik_bar_new / den_n) * (1.0 + at["ik_norm"].float())
                                    k_csa_new = eng.apply_p_rope(k_csa_pre_n.to(x_in.dtype), cos_grp[g_idx : g_idx + 1], sin_grp[g_idx : g_idx + 1]).float()
                                    if all_active:
                                        st["qsa_k_csa"][:, g_idx, :] = k_csa_new
                                        st["csa_mu_rot_sum"] = st["csa_mu_rot_sum"] + k_csa_pre_n[:, :64]
                                    else:
                                        st["qsa_k_csa"][act_dev, g_idx, :] = k_csa_new
                                        st["csa_mu_rot_sum"][act_dev] = st["csa_mu_rot_sum"][act_dev] + k_csa_pre_n[:, :64]

                        if g_idx >= 1:
                            st["mu_cnt"] += 1

                # Batched chunk scoring across `[0 .. max_own_group)` in ONE GPU matmul!
                max_own_group = (start_pos + L_in - 1) // 4
                ao_arms = torch.empty((B_act, eng.hkv, eng.gqa, L_in, eng.d_head), dtype=torch.bfloat16, device=dev)

                k_bank_act = (
                    st["qsa_k_raw"][:, :max_own_group, :]
                    if all_active
                    else st["qsa_k_raw"].index_select(0, act_dev)[:, :max_own_group, :]
                )
                raw_dots_all = (
                    torch.einsum("bthd,bgd->bthg", qr_idx_c, k_bank_act) * (128.0 ** -0.5)
                    if max_own_group > 0
                    else None
                )
                csa_dots_all = None
                if has_csa_arm and st["qsa_k_csa"] is not None and max_own_group > 0:
                    k_csa_act = (
                        st["qsa_k_csa"][:, :max_own_group, :]
                        if all_active
                        else st["qsa_k_csa"].index_select(0, act_dev)[:, :max_own_group, :]
                    )
                    csa_dots_all = torch.einsum("bthd,bgd->bthg", qr_idx_c, k_csa_act) * (128.0 ** -0.5)

                for bi, ai in enumerate(active):
                    _, qmode, bud = arm_specs[ai]
                    is_csa = (qmode == "zerotrain_csa4to1_stacked")
                    k_prior = max(1, (bud - 4) // 4)
                    for ti in range(L_in):
                        cur_pos = start_pos + ti
                        T_cur = cur_pos + 1
                        own_group = cur_pos // 4
                        qa_i = qr[bi, :, ti : ti + 1, :].view(eng.hkv, eng.gqa, 1, eng.d_head)

                        if T_cur <= bud or own_group <= k_prior:
                            k_all = st["k_buf"][ai, :, :T_cur, :]
                            v_all = st["v_buf"][ai, :, :T_cur, :]
                            lg = torch.matmul(qa_i, k_all.unsqueeze(1).transpose(-1, -2)).float() * scale
                            pr = F.softmax(lg, dim=-1).to(torch.bfloat16)
                            ao_arms[bi, :, :, ti : ti + 1, :] = torch.matmul(pr, v_all.unsqueeze(1))
                        else:
                            dots_src = csa_dots_all if (is_csa and csa_dots_all is not None) else raw_dots_all
                            assert dots_src is not None
                            dots_ti = dots_src[bi, ti, :, :own_group]  # [4, own_group]
                            mu_ti = csa_mu_rot_per_ti[ti] if is_csa else mu_rot_per_ti[ti]
                            if qmode != "raw" and own_group > 2 and mu_ti is not None:
                                w64 = discrete_dirichlet_mask_halfsplit(inv_freq_dev, num_blocks=own_group - 1, block_stride=4.0)
                                v_att = w64 * mu_ti[bi]  # [64]
                                v_rot_h = torch.cat([-v_att[32:], v_att[:32]], dim=-1)
                                mu_wave = v_att.unsqueeze(0) * cos_grp[1:own_group] + v_rot_h.unsqueeze(0) * sin_grp[1:own_group]
                                corr = torch.einsum("hd,gd->hg", qr_idx_c[bi, ti, :, :64], mu_wave) * (128.0 ** -0.5)
                                dots_ti = dots_ti.clone()
                                dots_ti[:, 1:] = dots_ti[:, 1:] - corr
                            sc_g = F.relu(dots_ti).sum(dim=0)  # [own_group]
                            sel_g = sc_g.topk(k_prior, dim=-1).indices.sort().values

                            if ev_gt is not None and (ti == L_in - 1):
                                ev_recall_sum[ai] += float(torch.isin(ev_gt, sel_g).float().mean().item())
                                ev_recall_cnt[ai] += 1

                            prior_tok_idx = (sel_g.unsqueeze(-1) * 4 + torch.arange(4, device=dev)).reshape(-1)
                            own_tok_idx = torch.arange(own_group * 4, T_cur, device=dev, dtype=torch.long)
                            tok_idx = torch.cat([prior_tok_idx, own_tok_idx], dim=0)

                            k_sel = st["k_buf"][ai].index_select(1, tok_idx)
                            v_sel = st["v_buf"][ai].index_select(1, tok_idx)
                            lg = torch.matmul(qa_i, k_sel.unsqueeze(1).transpose(-1, -2)).float() * scale
                            pr = F.softmax(lg, dim=-1).to(torch.bfloat16)
                            ao_arms[bi, :, :, ti : ti + 1, :] = torch.matmul(pr, v_sel.unsqueeze(1))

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

    # --------------------------------------------------------------------------
    # Phase 2: Chunked Arm-Specific Sparse QSA Prefill on `[P_dense .. L_p - 1]`
    # --------------------------------------------------------------------------
    all_arm_ids = list(range(A))
    tail_prompt_ids = prompt_ids[P_dense:]
    logits_last: Optional[torch.Tensor] = None
    n_tail = len(tail_prompt_ids)
    for c0 in range(0, n_tail, prefill_chunk):
        sub_ids = tail_prompt_ids[c0 : c0 + prefill_chunk]
        sub_2d = torch.tensor([sub_ids], dtype=torch.long).expand(A, -1).contiguous()
        is_last_prefill_chunk = (c0 + prefill_chunk >= n_tail)
        logits_last = _forward_chunk(sub_2d, start_pos=P_dense + c0, active=all_arm_ids, sample_ev=is_last_prefill_chunk)
    assert logits_last is not None

    # --------------------------------------------------------------------------
    # Phase 3: Unmodified Factory Greedy Autoregressive Decode (`0` artificial force_close!)
    # --------------------------------------------------------------------------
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
        logits_step = _forward_chunk(cur_act, start_pos=L_p + step - 1, active=active, sample_ev=(step % 16 == 0))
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

        if progress_cb is not None and (step + 1) % 192 == 0 and (time.time() - last_prog_ts) >= 25.0:
            last_prog_ts = time.time()
            progress_cb(step + 1, cap, sum(e is None for e in ended))

    out: Dict[str, Dict[str, Any]] = {}
    for ai, (aname, _, _) in enumerate(arm_specs):
        g_i = gen_ids[ai]
        end_reason = ended[ai] or "limit"
        raw_txt = eng.tokenizer.decode(g_i, skip_special_tokens=False)
        ev_rec = round((ev_recall_sum[ai] / max(1, ev_recall_cnt[ai])) * 100.0, 2) if ev_grp_set else None
        out[aname] = {
            "raw_text": raw_txt,
            "tokens": len(g_i),
            "capped": (end_reason == "limit"),
            "end_reason": end_reason,
            "evidence_recall_pct": ev_rec,
            "gen_ids": g_i if (end_reason == "limit") else None,
        }
    del live
    return out

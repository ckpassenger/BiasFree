#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Zero-`transformers` 4-GPU Pipeline-Parallel 48-Layer Native `Qwen4` (`Qwen3.8-Flash-Next`)
End-to-End Uncapped `<think>` Multi-Benchmark Runner on H20 (`4x 98GB H20`).

Architecture (`/jizhicfs/willzhyma/hf_models/Qwen3.8-Flash-Next`):
  - `Qwen4ExpForConditionalGeneration` (`model_type: "qwen4_exp"`, `num_hidden_layers = 48`):
      * `36` Gated DeltaNet (`linear_attention`: `Hk=16, Hv=48, dk=dv=128, conv_k=4`) layers
      * `12` Native `QSA` Sparse Gated-Attention (`full_attention`: `Hq=24, Hkv=2, head_dim=256, partial_rotary_factor=0.25`,
        `indexer_n_heads=4, indexer_head_dim=128, indexer_compress_ratio=4, indexer_budget=2048`) layers `[3, 7, ..., 47]`
      * `4-Stream HyperConnection` (`hc_count=4, hc_lowrank=320`) + `512` Routed MoE Experts (`top_k=10` + gated shared expert)
      * Layer 1 (`ple_layer_ids=[2]` 1-indexed) `PLE` (`3`-gram 128-shard `102.4 GB` table sliced zero-RAM from safetensors!)
  - Pipeline-parallel placement across `cuda:0..3` (`12` layers/GPU = `~63.5 GB` weights/GPU out of `98 GB` H20 VRAM -> `34.5 GB` free per GPU).

Exact Closed-Form `ZeroTrain` Alignment (`zerotrain_closed_form.py`, 0 trainable parameters, 0 hyperparameters):
  - Symmetric Pre-RoPE & Pre-Quantization Key + Query Entrance Centering:
      * Spatial circular-variance mask `w_m(P) = 1 - sinc^2(omega_m * half_span)` removes multi-cycle rotary helical
        blind spots from BOTH `q_pre_rope` AND `k_pre_rope` (`BF16` and `INT2`), eliminating `<R_t mu_q, R_g mu_k>` AND
        `<R_t q_tilde, R_g mu_k>` while preserving `(1 - w_m) * mu_k_rope` slow recency prior.
      * Geometric `sin^2(theta)` query self-gating (`gamma = 1 - cos^2(q, mu_q)`) with strictly causal online `mu_q(t)`
        updated across the entire `<think>` rollout, plus exact NoPE `ReLU` operating-point restoration.

Lossless H20 Throughput Optimizations (100% bit-identical model forward pass):
  - 8-thread parallel safetensors model loading + 32-thread thread-local CephFS `PLE` shard prefetching into a persistent
    `3.5M x 160` (`1.12 GB`) CPU `BF16` tensor cache (zero cache eviction, eliminating 20–30 min/item CephFS page faults).
  - Pre-allocated per-GPU MoE `index_select(..., out=...)` buffers (eliminating `33 GB/token` dynamic VRAM allocations)
    and batched 7-arm QSA query projection.
  - `40,960`-token max prefix window (`0%` mid-graph truncation on `36K`-token `openai_graphwalks`) and `6,144`-token
    generous `<think>` generation cap with length-matched shard interleaving.
"""
from __future__ import annotations

import argparse
import bisect
import collections
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
import os
import random
import re
import shutil
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from grading_real import grade_prediction
from protocol import TASK_INSTRUCTIONS

DEFAULT_MODEL_DIR = "/apdcephfs_qy3/share_305164797/passencheng/hf_models/Qwen4-35B-A3B"

# 7 clean, zero-parameter comparison arms
ALL_ARMS: Tuple[Tuple[str, str, int, str], ...] = (
    # (arm_name, qsa_mode, budget_tokens, quant_mode)
    ("dense", "dense", 999999, "bf16"),
    ("bf16_raw_2048", "raw", 2048, "bf16"),
    ("bf16_zerotrain_2048", "zerotrain", 2048, "bf16"),
    ("bf16_raw_512", "raw", 512, "bf16"),
    ("bf16_zerotrain_512", "zerotrain", 512, "bf16"),
    ("int2_raw_2048", "raw", 2048, "int2"),
    ("int2_zerotrain_2048", "zerotrain", 2048, "int2"),
)

KEY_ONLY_ARMS: Tuple[Tuple[str, str, int, str], ...] = (
    ("bf16_raw_2048", "raw", 2048, "bf16"),
    ("bf16_zerotrain_2048", "zerotrain_key_only", 2048, "bf16"),
    ("bf16_ropeonly_2048", "zerotrain_rope_only", 2048, "bf16"),
)

KEY_ONLY_2ARM_ARMS: Tuple[Tuple[str, str, int, str], ...] = (
    ("bf16_raw_2048", "raw", 2048, "bf16"),
    ("bf16_zerotrain_2048", "zerotrain_key_only", 2048, "bf16"),
)

FACTORY_3ARM_CSA_ARMS: Tuple[Tuple[str, str, int, str], ...] = (
    ("bf16_raw_2048", "raw", 2048, "bf16"),
    ("bf16_zerotrain_2048", "zerotrain_key_only", 2048, "bf16"),
    ("bf16_csa4to1_zt_2048", "zerotrain_csa4to1_stacked", 2048, "bf16"),
)

FACTORY_CSA_ONLY_ARMS: Tuple[Tuple[str, str, int, str], ...] = (
    ("bf16_csa4to1_zt_2048", "zerotrain_csa4to1_stacked", 2048, "bf16"),
)

WIENER2D_ONLY_ARMS: Tuple[Tuple[str, str, int, str], ...] = (
    ("bf16_wiener2d_2048", "zerotrain_wiener2d", 2048, "bf16"),
)

ROPE_ONLY_ARMS: Tuple[Tuple[str, str, int, str], ...] = (
    ("bf16_raw_2048", "raw", 2048, "bf16"),
    ("bf16_zerotrain_2048", "zerotrain_rope_only", 2048, "bf16"),
    ("bf16_raw_512", "raw", 512, "bf16"),
    ("bf16_zerotrain_512", "zerotrain_rope_only", 512, "bf16"),
)


def exact_mcnemar_pvalue(hits_a: List[int], hits_b: List[int]) -> float:
    b01 = sum(1 for a, b in zip(hits_a, hits_b) if a == 0 and b == 1)
    b10 = sum(1 for a, b in zip(hits_a, hits_b) if a == 1 and b == 0)
    n = b01 + b10
    if n == 0:
        return 1.0
    k = min(b01, b10)
    lh = -n * math.log(2.0)
    tail = sum(math.exp(math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + lh) for j in range(k + 1))
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(a_list: List[float], b_list: List[float], n_boot: int = 10000, seed: int = 42) -> Dict[str, Any]:
    a = np.asarray(a_list, dtype=np.float64)
    b = np.asarray(b_list, dtype=np.float64)
    d = b - a
    if len(d) == 0:
        return {"n": 0, "mean_base": 0.0, "mean_new": 0.0, "delta": 0.0, "ci95": [0.0, 0.0], "boot_p": 1.0}
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p_two = min(1.0, 2.0 * min(float(np.mean(boots <= 0.0)), float(np.mean(boots >= 0.0))))
    return {
        "n": len(d),
        "mean_base": round(float(a.mean()), 2),
        "mean_new": round(float(b.mean()), 2),
        "delta": round(float(d.mean()), 2),
        "ci95": [round(float(lo), 2), round(float(hi), 2)],
        "boot_p": round(p_two, 6),
    }


def count_rep8_and_recopy5(cot_text: str, ref_text: str = "") -> Tuple[int, int]:
    words = re.findall(r"[a-zA-Z0-9_]{2,}", cot_text.lower())
    rep8 = 0
    if len(words) >= 8:
        c8 = collections.Counter(tuple(words[i : i + 8]) for i in range(len(words) - 7))
        rep8 = sum(v - 1 for v in c8.values() if v >= 2)
    recopy5 = 0
    if ref_text:
        pw = re.findall(r"[a-zA-Z0-9_]{2,}", ref_text.lower())
        if len(pw) >= 5 and len(words) >= 5:
            pset = set(tuple(pw[i : i + 5]) for i in range(len(pw) - 4))
            pc = collections.Counter(tuple(words[i : i + 5]) for i in range(len(words) - 4) if tuple(words[i : i + 5]) in pset)
            recopy5 = sum(v - 1 for v in pc.values() if v >= 2)
    return rep8, recopy5


def update_rtp_progress(step: int, total: int, t_start: float, msg: str) -> None:
    p = os.environ.get("RTP_PROGRESS_PATH")
    if not p:
        return
    try:
        el = max(1e-3, time.time() - t_start)
        rate = step / el if step > 0 else 0.0
        eta = (total - step) / rate if rate > 1e-6 else 0.0
        tmp = p + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({
                "schema": "rtp.progress/v1",
                "step": step,
                "total_steps": total,
                "items_per_sec": round(rate, 5),
                "eta_seconds": round(eta, 1),
                "message": msg[:120],
                "ts": time.time(),
            }, f)
        os.replace(tmp, p)
    except Exception:
        pass


def write_rtp_report(shard_id: int, num_shards: int, summary_payload: Dict[str, Any], out_jsonl_rel: str) -> None:
    rp = os.environ.get("RTP_REPORT_PATH")
    if not rp:
        return
    try:
        with open(rp, "w", encoding="utf-8") as f:
            json.dump({
                "schema": "rtp.report/v1",
                "task": "biasfree_qwen4_multibench_h20",
                "data": {"eval": {"uri": "local://qwen4_multibench_5suites", "fingerprint": f"qwen4-multibench-s{shard_id}of{num_shards}"}},
                "metrics": summary_payload.get("flat_metrics", {}),
                "predictions": [out_jsonl_rel],
            }, f, ensure_ascii=False)
    except Exception:
        pass


def detect_available_host_ram_gb() -> float:
    """Detects available host/container RAM in GB (respecting both `/proc/meminfo` and Linux cgroup v1/v2 caps)."""
    avail_bytes: Optional[int] = None
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    avail_bytes = int(parts[1]) * 1024
                break
    # Check cgroup v2 (`memory.max` / `memory.current`) and cgroup v1 (`memory.limit_in_bytes` / `memory.usage_in_bytes`)
    for lim_p, cur_p in (
        (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")),
        (Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"), Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")),
    ):
        try:
            if lim_p.exists() and cur_p.exists():
                lim_s = lim_p.read_text().strip()
                if lim_s.isdigit():
                    lim_v = int(lim_s)
                    if 0 < lim_v < (1 << 50):
                        cur_v = int(cur_p.read_text().strip())
                        cg_rem = max(0, lim_v - cur_v)
                        avail_bytes = cg_rem if avail_bytes is None else min(avail_bytes, cg_rem)
        except Exception:
            pass
    return float(avail_bytes) / 1e9 if avail_bytes is not None else 0.0


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + eps)


def quant_int2_per_vec(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    rms = xf.pow(2).mean(dim=-1, keepdim=True).add(1e-8).sqrt()
    step = (0.80 * rms).clamp_min(1e-6)
    q = torch.clamp(torch.round(xf / step - 0.5) + 0.5, -1.5, 1.5)
    return q * step


def causal_prefix_mean_sink0(x: torch.Tensor) -> torch.Tensor:
    """Strictly causal running mean along dim 0 (`[G, D]`), preserving sink index 0 (`mu[0] = x[0]`,
    `mu[g] = mean(x[1..g])` for `g >= 1`), matching `zerotrain_closed_form.causal_prefix_mean(..., skip_first_sink=True)`."""
    xf = x.float()
    S = xf.shape[0]
    if S <= 1:
        return xf.clone()
    tail = xf[1:]
    cnt = torch.arange(1, S, device=xf.device, dtype=torch.float32).view(S - 1, *([1] * (xf.ndim - 1)))
    mu_tail = tail.cumsum(dim=0) / cnt
    return torch.cat([xf[:1], mu_tail], dim=0)


def rotary_circular_variance_mask_halfsplit(inv_freq: torch.Tensor, half_span: float) -> torch.Tensor:
    """Exact spatial circular variance `w_m(P) = 1 - sinc^2(omega_m * half_span)` in half-split layout `[64]`."""
    u = (inv_freq.float() * float(max(half_span, 1.0))).clamp_min(1e-6)
    w = (1.0 - (torch.sin(u) / u).pow(2)).clamp(0.0, 1.0)
    return torch.cat([w, w], dim=-1)


def query_sin2_self_gate(q: torch.Tensor, mu_q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Geometric `sin^2(theta)` query self-gate (`0` hyperparameters): `0` when `q || mu_q`, `1` when `q perp mu_q`."""
    num = (q * mu_q).sum(dim=-1, keepdim=True).pow(2)
    den = q.pow(2).sum(dim=-1, keepdim=True) * mu_q.pow(2).sum(dim=-1, keepdim=True) + eps
    return (1.0 - num / den).clamp(0.0, 1.0)


def non_overshooting_orth_gate(q: torch.Tensor, mu_q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Zero-hyperparameter non-overshooting projection self-gate (`0` sign-flips!):
    `alpha = min(sin^2(theta(q, mu_q)), max(0, <q, mu_q> / ||mu_q||^2))`."""
    dot = (q * mu_q).sum(dim=-1, keepdim=True)
    q_n2 = q.pow(2).sum(dim=-1, keepdim=True)
    m_n2 = mu_q.pow(2).sum(dim=-1, keepdim=True)
    sin2 = (1.0 - dot.pow(2) / (q_n2 * m_n2 + eps)).clamp(0.0, 1.0)
    proj_pos = (dot / (m_n2 + eps)).clamp_min(0.0)
    return torch.minimum(sin2, proj_pos)


@torch.inference_mode()
def _gdn_chunk_prefill_slice(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single head-slice exact chunked Gated DeltaNet prefill (`[B, L, Hs, dv]` -> `out [B, L, Hs, dv]`, `state [B, Hs, dk, dv]`),
    supporting non-zero `initial_state` for chunked continuation across sparse QSA prefill!"""
    dtype = query.dtype
    B, L, Hs, dk = key.shape
    dv = value.shape[-1]
    query, key, value, beta, decay = [x.transpose(1, 2).float().contiguous() for x in (query, key, value, beta, g)]
    query, key = l2norm(query), l2norm(key)
    query = query * (dk ** -0.5)

    pad = (chunk_size - L % chunk_size) % chunk_size
    if pad > 0:
        query, key, value = (F.pad(x, (0, 0, 0, pad)) for x in (query, key, value))
        beta, decay = (F.pad(x, (0, pad)) for x in (beta, decay))
    nc = (L + pad) // chunk_size
    v_beta, k_beta = value * beta.unsqueeze(-1), key * beta.unsqueeze(-1)
    del value, beta
    query, key, k_beta, v_beta = [x.reshape(B, Hs, nc, chunk_size, -1) for x in (query, key, k_beta, v_beta)]
    decay = decay.reshape(B, Hs, nc, chunk_size)

    up_mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)
    cum_decay = decay.cumsum(dim=3)
    del decay
    pw_decay = (cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)).masked_fill(up_mask, float("-inf")).exp()
    ut = (k_beta @ key.transpose(-1, -2)) * pw_decay
    intra = (query @ key.transpose(-1, -2)) * pw_decay
    del pw_decay
    dec_kb = k_beta * cum_decay.exp().unsqueeze(-1)
    del k_beta

    ut_inv = -ut.tril(-1)
    del ut
    for i in range(1, chunk_size):
        row = ut_inv[..., i, :i].clone()
        sub = ut_inv[..., :i, :i].clone()
        ut_inv[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    ut_inv = ut_inv + torch.eye(chunk_size, dtype=ut_inv.dtype, device=ut_inv.device)
    new_v = ut_inv @ v_beta
    del v_beta
    k_cd = ut_inv @ dec_kb
    del ut_inv, dec_kb

    state = torch.zeros((B, Hs, dk, dv), dtype=torch.float32, device=query.device) if initial_state is None else initial_state.float().clone()
    out_bf = torch.empty((B, Hs, nc, chunk_size, dv), dtype=dtype, device=query.device)
    query = query * cum_decay.exp().unsqueeze(-1)
    key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    c_dec = cum_decay[..., -1].exp()[..., None, None]
    del cum_decay

    for i in range(nc):
        vn = new_v[:, :, i] - k_cd[:, :, i] @ state
        out_bf[:, :, i] = ((query[:, :, i] @ state) + (intra[:, :, i] @ vn)).to(dtype)
        state = state * c_dec[:, :, i] + key[:, :, i].transpose(-1, -2) @ vn
    del query, key, new_v, k_cd, intra, c_dec

    out_f = out_bf.reshape(B, Hs, -1, dv)[:, :, :L].transpose(1, 2).contiguous()
    return out_f, state


@torch.inference_mode()
def gdn_chunk_prefill(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    head_block: int = 12,
    initial_state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Head-sliced exact chunked Gated DeltaNet prefill (`100%` bit-identical across all heads, `4x` lower peak temp VRAM),
    supporting `initial_state` continuation across chunked sparse prefill."""
    B, L, Hk, dk = key.shape
    Hv, dv = value.shape[-2:]
    rep = Hv // Hk
    assert Hv % rep == 0 and head_block % rep == 0, f"head_block={head_block} must be a multiple of rep={rep}"

    if Hv <= head_block:
        q_exp = query.repeat_interleave(rep, dim=2) if rep > 1 else query
        k_exp = key.repeat_interleave(rep, dim=2) if rep > 1 else key
        return _gdn_chunk_prefill_slice(q_exp, k_exp, value, g, beta, chunk_size=chunk_size, initial_state=initial_state)

    out_all = torch.empty((B, L, Hv, dv), dtype=query.dtype, device=query.device)
    state_all = torch.empty((B, Hv, dk, dv), dtype=torch.float32, device=query.device)
    for h0 in range(0, Hv, head_block):
        h1 = min(Hv, h0 + head_block)
        hk0, hk1 = h0 // rep, h1 // rep
        q_s = query[:, :, hk0:hk1, :].repeat_interleave(rep, dim=2) if rep > 1 else query[:, :, h0:h1, :]
        k_s = key[:, :, hk0:hk1, :].repeat_interleave(rep, dim=2) if rep > 1 else key[:, :, h0:h1, :]
        init_s = initial_state[:, h0:h1, :, :] if initial_state is not None else None
        o_s, s_s = _gdn_chunk_prefill_slice(
            q_s,
            k_s,
            value[:, :, h0:h1, :],
            g[:, :, h0:h1],
            beta[:, :, h0:h1],
            chunk_size=chunk_size,
            initial_state=init_s,
        )
        out_all[:, :, h0:h1, :] = o_s
        state_all[:, h0:h1, :, :] = s_s
        del q_s, k_s, o_s, s_s
    return out_all, state_all


def compute_sequence_ngram_ids(input_ids_2d: torch.Tensor, spec: Dict[str, Any]) -> torch.Tensor:
    """Exact replica of `Qwen4MoeTextNGramEmbedding.forward` for `[B, L]` input_ids -> `[B, L, 16]` global row IDs."""
    B, L = input_ids_2d.shape
    ctx_len = spec["ngram_size"] - 1
    eos = spec["eos_id"]
    ids_cpu = input_ids_2d if input_ids_2d.device.type == "cpu" else input_ids_2d.cpu()
    prev = torch.full((B, ctx_len), eos, dtype=torch.long)
    hist = torch.cat([prev, ids_cpu.long()], dim=-1)  # [B, L + 2]
    T_h = hist.shape[1]
    pos = torch.arange(T_h, dtype=torch.long)

    shifted = []
    eos_t = torch.tensor(eos, dtype=torch.long)
    for sh in range(spec["ngram_size"]):
        if sh == 0:
            shifted.append(hist)
            continue
        eos_pos = torch.where(hist == eos, pos, -1)
        prev_inc = torch.cummax(eos_pos, dim=1).values
        prev_eos = torch.cat([eos_pos.new_full((B, 1), -1), prev_inc[:, :-1]], dim=1)
        seg_start = prev_eos + 1
        pos_in_seg = pos.unsqueeze(0) - seg_start
        src = (pos - sh).clamp_min(0).unsqueeze(0).expand(B, -1)
        gat = hist.gather(1, src)
        valid = (pos_in_seg >= sh) & ((pos - sh).unsqueeze(0) >= 0)
        shifted.append(torch.where(valid, gat, eos_t))

    mults = spec["multipliers"]
    hpn = spec["heads_per_ngram"]
    blocks = []
    for ng in range(2, spec["ngram_size"] + 1):
        s_i, e_i = (ng - 2) * hpn, (ng - 1) * hpn
        mixed = shifted[0] * mults[0]
        for p_i in range(1, ng):
            mixed = torch.bitwise_xor(mixed, shifted[p_i] * mults[p_i])
        hs = spec["head_sizes"][s_i:e_i]
        ho = spec["head_offsets"][s_i:e_i]
        n_ids = torch.remainder(mixed.unsqueeze(-1), hs.view(1, 1, -1)) + ho.view(1, 1, -1)
        blocks.append(n_ids)
    return torch.cat(blocks, dim=-1)[:, -L:, :]  # [B, L, 16]


class NativeQwen4PipelineEngine:
    """Exact Single-GPU (`1x 96GB H20`) or Multi-GPU Native `Qwen4-35B-A3B` (`40` layers, `~70.1 GB` non-PLE BF16 weights
    + `41.0 GB` in-RAM PLE table) Engine (`cap = 8000`)."""

    def __init__(self, model_dir: str, ple_cache_capacity: int = 3_500_000) -> None:
        t0 = time.time()
        self.root = Path(model_dir)
        ready_marker = self.root / ".verified" / "ALL_33_READY.ok"
        if not (self.root / "model.safetensors.index.json").exists() or ((self.root / ".verified").exists() and not ready_marker.exists()):
            t_wait0 = time.time()
            while not ready_marker.exists():
                if time.time() - t_wait0 > 21600:
                    raise TimeoutError(f"Timed out waiting for {ready_marker}")
                n_done = len(list((self.root / ".verified").glob("*.safetensors.ok"))) if (self.root / ".verified").exists() else 0
                msg = f"Waiting for Qwen4-35B-A3B shard staging ({n_done}/33 verified)..."
                print(f"[Qwen4-35B Stage Wait] {msg}", flush=True)
                update_rtp_progress(0, 25, t_wait0, msg)
                time.sleep(20.0)

        raw_cfg = json.loads((self.root / "config.json").read_text())
        self.cfg = raw_cfg.get("text_config", raw_cfg)
        tok_path = self.root / "tokenizer.json"
        if not tok_path.exists():
            tok_path = self.root / "tokenizer-compat" / "tokenizer.json"
        self.tokenizer = Tokenizer.from_file(str(tok_path))

        self.n_gpus = torch.cuda.device_count()
        assert self.n_gpus >= 1, f"Requires >=1 GPU for Qwen4-35B-A3B, got {self.n_gpus}"
        n_pipe = min(4, self.n_gpus)
        self.n_pipe = n_pipe
        self.devices = [torch.device(f"cuda:{i}") for i in range(n_pipe)]
        gpu_vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9

        self.num_layers = int(self.cfg["num_hidden_layers"])
        self.d_model = int(self.cfg["hidden_size"])
        self.hc_count = int(self.cfg["hc_count"])
        self.d_hyper = self.d_model * self.hc_count
        self.hq = int(self.cfg["num_attention_heads"])
        self.hkv = int(self.cfg["num_key_value_heads"])
        self.gqa = self.hq // self.hkv
        self.d_head = int(self.cfg["head_dim"])
        self.rope_d = int(self.d_head * float(self.cfg["partial_rotary_factor"]))
        self.idx_heads = int(self.cfg["indexer_n_heads"])
        self.idx_dim = int(self.cfg["indexer_head_dim"])
        self.idx_ratio = int(self.cfg["indexer_compress_ratio"])
        self.lin_hk = int(self.cfg["linear_num_key_heads"])
        self.lin_hv = int(self.cfg["linear_num_value_heads"])
        self.lin_dk = int(self.cfg["linear_key_head_dim"])
        self.lin_dv = int(self.cfg["linear_value_head_dim"])
        self.gdn_head_block = min(self.lin_hv, (self.lin_hv // self.lin_hk) * 4)
        self.n_experts = int(self.cfg["num_experts"])
        self.top_k_exp = int(self.cfg["num_experts_per_tok"])
        self.d_exp = int(self.cfg["moe_intermediate_size"])
        self.eps = float(self.cfg.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(self.cfg.get("rope_parameters", {}).get("rope_theta", 10000000.0))

        layers_per_gpu_est = (self.num_layers + n_pipe - 1) // n_pipe
        est_non_ple_gb = (
            2 * 248320 * self.d_model * 2
            + self.num_layers * (self.n_experts * 3 * self.d_exp * self.d_model * 2 + 85_000_000)
        ) / 1e9
        if est_non_ple_gb + 16.0 <= n_pipe * gpu_vram_gb:
            self.vram_expert_per_gpu = layers_per_gpu_est
        else:
            self.vram_expert_per_gpu = 10 if gpu_vram_gb > 75.0 else 5

        wm = json.loads((self.root / "model.safetensors.index.json").read_text())["weight_map"]
        self.wm = wm

        # Thread-local safetensor handles so 8-thread layer loading & 32-thread PLE slicing never contend on locks!
        self._tls = threading.local()

        def _tls_handle(sh_name: str):
            cache = getattr(self._tls, "handles", None)
            if cache is None:
                cache = {}
                self._tls.handles = cache
            if sh_name not in cache:
                cache[sh_name] = safe_open(str(self.root / sh_name), framework="pt", device="cpu")
            return cache[sh_name]

        def _load_t(key: str, dev: torch.device, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
            fh = _tls_handle(wm[key])
            return fh.get_tensor(key).to(device=dev, dtype=dtype)

        print(
            f"[Qwen4-35B-H20] Parallel loading {self.num_layers}-layer Qwen4 ({self.d_model}d, {self.n_experts}E, "
            f"vram_experts={self.vram_expert_per_gpu}/gpu) across {self.n_pipe}x GPU(s)...",
            flush=True,
        )

        last_dev = self.devices[-1]
        self.embed_w = _load_t("model.language_model.embed_tokens.weight", self.devices[0], torch.bfloat16)
        self.lm_head_w = _load_t("lm_head.weight", last_dev, torch.bfloat16)
        self.final_hc = {
            "norm": _load_t("model.language_model.hyper_connection_mixer.hc_norm.weight", last_dev, torch.float32),
            "down": _load_t("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", last_dev, torch.bfloat16),
            "up": _load_t("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", last_dev, torch.bfloat16),
            "inj": None,
        }

        # Full In-RAM `102.4 GB` PLE Table on H20 (`2.05 TB` free host RAM -> ZERO CephFS `/jizhicfs` disk seeks during prefill OR 6,144-step decode!),
        # with automatic local-NVMe fallback if container RAM is < 150 GB.
        self.n_ple_parts = int(self.cfg.get("split_ngram_parts", 128))
        self.ple_key_by_pid = {
            pid: f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{pid}.weight"
            for pid in range(self.n_ple_parts)
        }
        self.ple_shard_by_pid = {pid: wm[self.ple_key_by_pid[pid]] for pid in range(self.n_ple_parts)}
        sh0_slice = _tls_handle(self.ple_shard_by_pid[0]).get_slice(self.ple_key_by_pid[0])
        sh0_shape = sh0_slice.get_shape()
        self.ple_rows_per_part = int(sh0_shape[0])
        self.ple_head_dim = int(sh0_shape[1])  # 160 (`16 * 160 = 2560`)
        self.ple_full_table: Optional[torch.Tensor] = None
        self.ple_local_root = self.root
        self.ple_cache_capacity = ple_cache_capacity
        self.ple_cache_buf: Optional[torch.Tensor] = None
        self.ple_id_to_slot: Dict[int, int] = {}
        self.ple_next_slot = 0
        self.ple_pool: Optional[ThreadPoolExecutor] = None

        ple_total_rows = self.n_ple_parts * self.ple_rows_per_part
        ple_bytes_gb = (ple_total_rows * self.ple_head_dim * 2) / 1e9
        avail_ram_gb = detect_available_host_ram_gb()
        print(f"[Qwen4-H20 PLE] 128-shard table = {ple_bytes_gb:.2f} GB ({ple_total_rows} x {self.ple_head_dim} BF16) | Host available RAM = {avail_ram_gb:.1f} GB", flush=True)

        if avail_ram_gb >= ple_bytes_gb + 32.0:
            t_ple = time.time()
            self.ple_full_table = torch.empty((ple_total_rows, self.ple_head_dim), dtype=torch.bfloat16)
            pids_by_file: Dict[str, List[int]] = collections.defaultdict(list)
            for pid, sf in self.ple_shard_by_pid.items():
                pids_by_file[sf].append(pid)

            def _preload_ple_file(item: Tuple[str, List[int]]) -> int:
                sf, pids = item
                R = self.ple_rows_per_part
                with safe_open(str(self.root / sf), framework="pt", device="cpu") as fh:
                    for pid in sorted(pids):
                        t_sh = fh.get_tensor(self.ple_key_by_pid[pid])
                        assert tuple(t_sh.shape) == (R, self.ple_head_dim), f"Unexpected PLE shard {pid} shape {t_sh.shape}"
                        self.ple_full_table[pid * R : (pid + 1) * R].copy_(t_sh)
                        del t_sh
                return len(pids)

            with ThreadPoolExecutor(max_workers=12) as ple_loader:
                loaded_cnt = sum(ple_loader.map(_preload_ple_file, sorted(pids_by_file.items())))
            assert loaded_cnt == self.n_ple_parts, f"Loaded {loaded_cnt}/{self.n_ple_parts} PLE shards"
            print(f"[Qwen4-H20 PLE Ready] All {loaded_cnt} PLE shards preloaded into contiguous CPU RAM in {time.time()-t_ple:.1f}s (0 CephFS seeks forever!)", flush=True)
        else:
            # Fallback: stage the 33 PLE safetensor files onto local NVMe (`$RTP_SCRATCH_DIR`) if disk space permits
            scratch_base = Path(os.environ.get("RTP_SCRATCH_DIR", "/tmp/qwen4_h20_multibench_scratch")) / "ple_nvme"
            scratch_base.mkdir(parents=True, exist_ok=True)
            free_nvme_gb = shutil.disk_usage(str(scratch_base)).free / 1e9
            if free_nvme_gb >= ple_bytes_gb + 40.0:
                t_nv = time.time()
                uniq_files = sorted(set(self.ple_shard_by_pid.values()))

                def _copy_sf(sf: str) -> str:
                    dst = scratch_base / sf
                    if not dst.exists() or dst.stat().st_size != (self.root / sf).stat().st_size:
                        shutil.copyfile(str(self.root / sf), str(dst))
                    return sf

                with ThreadPoolExecutor(max_workers=8) as cp_pool:
                    list(cp_pool.map(_copy_sf, uniq_files))
                self.ple_local_root = scratch_base
                print(f"[Qwen4-H20 PLE NVMe] Staged {len(uniq_files)} PLE files to local NVMe in {time.time()-t_nv:.1f}s", flush=True)
            self.ple_cache_buf = torch.empty((ple_cache_capacity, self.ple_head_dim), dtype=torch.bfloat16)
            self.ple_pool = ThreadPoolExecutor(max_workers=16)

        eos_cfg = self.cfg["eos_token_id"]
        self.eos_id = int(eos_cfg[0] if isinstance(eos_cfg, list) else eos_cfg)
        self.ple_spec = {
            "ngram_size": int(self.cfg["ngram_size"]),
            "heads_per_ngram": int(self.cfg["heads_per_ngram"]),
            "eos_id": self.eos_id,
            "multipliers": _load_t("model.language_model.layers.1.ple.ple_embedding.layer_multipliers", torch.device("cpu"), torch.long),
            "head_sizes": _load_t("model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes", torch.device("cpu"), torch.long),
            "head_offsets": _load_t("model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets", torch.device("cpu"), torch.long),
        }

        self.inv_freq_by_dev = {
            dev: 1.0 / (self.rope_theta ** (torch.arange(0, self.rope_d, 2, device=dev, dtype=torch.float32) / self.rope_d))
            for dev in self.devices
        }

        layers_per_gpu = (self.num_layers + self.n_pipe - 1) // self.n_pipe

        def _load_one_layer(li: int) -> Dict[str, Any]:
            gpu_idx = min(self.n_pipe - 1, li // layers_per_gpu)
            slot_in_gpu = li - gpu_idx * layers_per_gpu
            dev = self.devices[gpu_idx]
            exp_on_vram = (slot_in_gpu < self.vram_expert_per_gpu)
            exp_dev = dev if exp_on_vram else torch.device("cpu")
            ltype = self.cfg["layer_types"][li]
            pfx = f"model.language_model.layers.{li}"

            def _hc(sub: str) -> Dict[str, Optional[torch.Tensor]]:
                return {
                    "norm": _load_t(f"{pfx}.{sub}.hc_norm.weight", dev, torch.float32),
                    "down": _load_t(f"{pfx}.{sub}.input_mix_weight_down.weight", dev, torch.bfloat16),
                    "up": _load_t(f"{pfx}.{sub}.input_mix_weight_up.weight", dev, torch.bfloat16),
                    "inj": _load_t(f"{pfx}.{sub}.block_inject_weight.weight", dev, torch.bfloat16),
                }

            gu_t = _load_t(f"{pfx}.mlp.experts.gate_up_proj", exp_dev, torch.bfloat16)
            dn_t = _load_t(f"{pfx}.mlp.experts.down_proj", exp_dev, torch.bfloat16)

            ld: Dict[str, Any] = {
                "idx": li,
                "dev": dev,
                "exp_on_vram": exp_on_vram,
                "type": ltype,
                "attn_hc": _hc("attn_hyper_connection"),
                "mlp_hc": _hc("mlp_hyper_connection"),
                "router_w": _load_t(f"{pfx}.mlp.gate.weight", dev, torch.bfloat16),
                "sh_gate": _load_t(f"{pfx}.mlp.shared_expert.gate_proj.weight", dev, torch.bfloat16),
                "sh_up": _load_t(f"{pfx}.mlp.shared_expert.up_proj.weight", dev, torch.bfloat16),
                "sh_down": _load_t(f"{pfx}.mlp.shared_expert.down_proj.weight", dev, torch.bfloat16),
                "sh_egate": _load_t(f"{pfx}.mlp.shared_expert_gate.weight", dev, torch.bfloat16),
                "exp_gate_up": gu_t,
                "exp_down": dn_t,
                "ple": None,
            }
            if li == 1:
                ld["ple"] = {
                    "key_proj": _load_t(f"{pfx}.ple.key_proj.weight", dev, torch.bfloat16),
                    "val_proj": _load_t(f"{pfx}.ple.value_proj.weight", dev, torch.bfloat16),
                    "norm_key": _load_t(f"{pfx}.ple.norm_key.weight", dev, torch.float32),
                    "norm_query": _load_t(f"{pfx}.ple.norm_query.weight", dev, torch.float32),
                    "norm_conv": _load_t(f"{pfx}.ple.norm_conv.weight", dev, torch.float32),
                    "conv1d": _load_t(f"{pfx}.ple.conv1d.weight", dev, torch.bfloat16),
                }
            if ltype == "linear_attention":
                ld["gdn"] = {
                    "qkv": _load_t(f"{pfx}.linear_attn.in_proj_qkv.weight", dev, torch.bfloat16),
                    "z": _load_t(f"{pfx}.linear_attn.in_proj_z.weight", dev, torch.bfloat16),
                    "b": _load_t(f"{pfx}.linear_attn.in_proj_b.weight", dev, torch.bfloat16),
                    "a": _load_t(f"{pfx}.linear_attn.in_proj_a.weight", dev, torch.bfloat16),
                    "out": _load_t(f"{pfx}.linear_attn.out_proj.weight", dev, torch.bfloat16),
                    "conv": _load_t(f"{pfx}.linear_attn.conv1d.weight", dev, torch.bfloat16),
                    "A_log": _load_t(f"{pfx}.linear_attn.A_log", dev, torch.float32),
                    "dt_bias": _load_t(f"{pfx}.linear_attn.dt_bias", dev, torch.float32),
                    "norm_w": _load_t(f"{pfx}.linear_attn.norm.weight", dev, torch.float32),
                }
            else:
                ld["attn"] = {
                    "q_proj": _load_t(f"{pfx}.self_attn.q_proj.weight", dev, torch.bfloat16),
                    "k_proj": _load_t(f"{pfx}.self_attn.k_proj.weight", dev, torch.bfloat16),
                    "v_proj": _load_t(f"{pfx}.self_attn.v_proj.weight", dev, torch.bfloat16),
                    "o_proj": _load_t(f"{pfx}.self_attn.o_proj.weight", dev, torch.bfloat16),
                    "q_norm": _load_t(f"{pfx}.self_attn.q_norm.weight", dev, torch.float32),
                    "k_norm": _load_t(f"{pfx}.self_attn.k_norm.weight", dev, torch.float32),
                    "iqk_proj": _load_t(f"{pfx}.self_attn.indexer.index_qk_proj.weight", dev, torch.bfloat16),
                    "iq_norm": _load_t(f"{pfx}.self_attn.indexer.q_layernorm.weight", dev, torch.float32),
                    "ik_norm": _load_t(f"{pfx}.self_attn.indexer.k_layernorm.weight", dev, torch.float32),
                }
            return ld

        # 8-thread concurrent safetensor reader over `/jizhicfs` cuts load time by ~4-5x!
        with ThreadPoolExecutor(max_workers=8) as load_pool:
            loaded = list(load_pool.map(_load_one_layer, range(self.num_layers)))

        self.layers = loaded
        self.qsa_layer_ids = [li for li, ld in enumerate(self.layers) if ld["type"] != "linear_attention"]
        if hasattr(self._tls, "handles"):
            self._tls.handles.clear()

        # Pre-allocate per-GPU static MoE `index_select` buffers (`max N=16` * `top_k=10` = `160` slots = `1.57 GB`/GPU)
        # so token-by-token decoding performs ZERO dynamic `33 GB/token` VRAM allocations!
        self.max_fast_moe_slots = 16 * self.top_k_exp
        self.moe_gu_buf = {}
        self.moe_dn_buf = {}
        for gpu_idx, dev in enumerate(self.devices):
            if self.vram_expert_per_gpu >= layers_per_gpu:
                self.moe_gu_buf[dev] = torch.empty((self.max_fast_moe_slots, self.d_exp * 2, self.d_model), dtype=torch.bfloat16, device=dev)
                self.moe_dn_buf[dev] = torch.empty((self.max_fast_moe_slots, self.d_model, self.d_exp), dtype=torch.bfloat16, device=dev)
            mem_gb = torch.cuda.memory_allocated(dev) / 1e9
            print(f"  [GPU {dev}] Layers {gpu_idx*layers_per_gpu:02d}..{min(self.num_layers, (gpu_idx+1)*layers_per_gpu)-1:02d} ready | VRAM allocated = {mem_gb:.2f} GB", flush=True)

        gc.collect()
        print(f"[Qwen4-35B-H20 Ready] All {self.num_layers} layers loaded across {self.n_pipe}x GPU(s) in {time.time()-t0:.1f}s! QSA layers={self.qsa_layer_ids}", flush=True)

    def _get_ple_thread_slice(self, pid: int):
        slices = getattr(self._tls, "ple_slices", None)
        if slices is None:
            slices = {}
            self._tls.ple_slices = slices
        if pid not in slices:
            fh = safe_open(str(self.ple_local_root / self.ple_shard_by_pid[pid]), framework="pt", device="cpu")
            # Keep file handle alive alongside slice on thread-local storage
            fhs = getattr(self._tls, "ple_fhs", None)
            if fhs is None:
                fhs = {}
                self._tls.ple_fhs = fhs
            fhs[pid] = fh
            slices[pid] = fh.get_slice(self.ple_key_by_pid[pid])
        return slices[pid]

    def warm_ple_global_ids(self, unique_gids: Iterable[int]) -> int:
        """No-op when full `102.4 GB` PLE table is resident in RAM; otherwise warms uncached rows."""
        if self.ple_full_table is not None:
            return 0
        assert self.ple_cache_buf is not None and self.ple_pool is not None
        misses = [g for g in unique_gids if g not in self.ple_id_to_slot]
        if not misses:
            return 0
        # Safety reset ONLY if capacity (3.5M rows = ~180 items) is ever exceeded
        if self.ple_next_slot + len(misses) > self.ple_cache_capacity:
            self.ple_id_to_slot.clear()
            self.ple_next_slot = 0
            misses = list(dict.fromkeys(unique_gids))

        by_pid: Dict[int, List[Tuple[int, int]]] = collections.defaultdict(list)
        base_slot = self.ple_next_slot
        for offset, g in enumerate(misses):
            slot = base_slot + offset
            self.ple_id_to_slot[g] = slot
            by_pid[g // self.ple_rows_per_part].append((g % self.ple_rows_per_part, slot))
        self.ple_next_slot += len(misses)

        def _fetch_shard(item: Tuple[int, List[Tuple[int, int]]]) -> None:
            pid, pairs = item
            pairs.sort(key=lambda x: x[0])  # Sequential disk order within shard!
            sl = self._get_ple_thread_slice(pid)
            buf = self.ple_cache_buf
            # Coalesce adjacent rows `(rr_start .. rr_end)` into single slice reads!
            n_p = len(pairs)
            i = 0
            while i < n_p:
                r0, s0 = pairs[i]
                j = i + 1
                while j < n_p and pairs[j][0] == pairs[j - 1][0] + 1:
                    j += 1
                r1 = pairs[j - 1][0] + 1
                chunk = sl[r0:r1].to(torch.bfloat16)
                if j - i == 1:
                    buf[s0] = chunk[0]
                else:
                    for k_idx in range(i, j):
                        buf[pairs[k_idx][1]] = chunk[pairs[k_idx][0] - r0]
                i = j

        if len(by_pid) == 1:
            for it in by_pid.items():
                _fetch_shard(it)
        else:
            list(self.ple_pool.map(_fetch_shard, by_pid.items()))
        return len(misses)

    def lookup_ple_embeddings(self, input_ids_2d: torch.Tensor, dev: torch.device) -> torch.Tensor:
        """Exact `BF16` PLE lookup (`[B, L]` -> `[B, L, 2560]`), backed by in-RAM full table (`0` disk I/O!)."""
        B, L = input_ids_2d.shape
        gids = compute_sequence_ngram_ids(input_ids_2d, self.ple_spec)  # [B, L, 16] on CPU
        if self.ple_full_table is not None:
            vecs = self.ple_full_table.index_select(0, gids.reshape(-1)).view(B, L, self.d_model)
            return vecs.to(device=dev, dtype=torch.bfloat16, non_blocking=True)
        assert self.ple_cache_buf is not None
        flat = gids.reshape(-1).tolist()
        id_map = self.ple_id_to_slot
        if any(g not in id_map for g in flat):
            self.warm_ple_global_ids(set(flat) - id_map.keys())
        slots = torch.tensor([id_map[g] for g in flat], dtype=torch.long)
        vecs = self.ple_cache_buf.index_select(0, slots).view(B, L, self.d_model)
        return vecs.to(device=dev, dtype=torch.bfloat16, non_blocking=True)

    def rms_1plus(self, x: torch.Tensor, w: torch.Tensor, group_size: Optional[int] = None) -> torch.Tensor:
        xf = x.float()
        if group_size is not None:
            xf = xf.reshape(*xf.shape[:-1], -1, group_size)
        out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        if group_size is not None:
            out = out.flatten(-2)
        return (out * (1.0 + w)).to(x.dtype)

    def get_cos_sin(self, seq_len: int, start_pos: int, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(start_pos, start_pos + seq_len, device=dev, dtype=torch.float32)
        fr = torch.outer(pos, self.inv_freq_by_dev[dev])
        emb = torch.cat([fr, fr], dim=-1)
        return emb.cos(), emb.sin()

    def apply_p_rope(self, z: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        rd = self.rope_d
        zr, zn = z[..., :rd], z[..., rd:]
        h2 = rd // 2
        rot_h = torch.cat([-zr[..., h2:], zr[..., :h2]], dim=-1)
        return torch.cat([(zr.float() * cos + rot_h.float() * sin).to(z.dtype), zn], dim=-1)

    def apply_p_rope_f32(self, z_f32: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """Exact `FP32` partial RoPE rotation (no intermediate BF16 truncation of centered residuals)."""
        rd = self.rope_d
        zr, zn = z_f32[..., :rd], z_f32[..., rd:]
        h2 = rd // 2
        rot_h = torch.cat([-zr[..., h2:], zr[..., :h2]], dim=-1)
        return torch.cat([zr * cos + rot_h * sin, zn], dim=-1)

    def apply_hc(self, hyper_x: torch.Tensor, hc: Dict[str, Optional[torch.Tensor]]):
        d = self.d_model
        hn = self.rms_1plus(hyper_x, hc["norm"], group_size=d)
        mw = F.silu(F.linear(hn, hc["down"]) / 4.0)
        mw = torch.sigmoid(F.linear(mw, hc["up"])).unflatten(-1, (self.hc_count, d))
        mixed = (mw * hn.unflatten(-1, (self.hc_count, d))).mean(dim=-2)
        if hc["inj"] is None:
            return mixed
        inj_w = 2.0 * torch.sigmoid(F.linear(hn, hc["inj"]).float() / 4.0).to(hyper_x.dtype)
        return mixed, hyper_x, inj_w

    def run_ple_layer1(
        self,
        hyper_x: torch.Tensor,
        ple_emb: torch.Tensor,
        ple: Dict[str, torch.Tensor],
        conv_tail: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        d = self.d_model
        kn = self.rms_1plus(F.linear(ple_emb, ple["key_proj"]), ple["norm_key"], group_size=d).unflatten(-1, (self.hc_count, d))
        val = F.linear(ple_emb, ple["val_proj"])
        qn = self.rms_1plus(hyper_x, ple["norm_query"], group_size=d).unflatten(-1, (self.hc_count, d))
        gate = (kn.float() * qn.float()).sum(dim=-1, keepdim=True) / math.sqrt(float(d))
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = (torch.sigmoid(gate).to(val.dtype) * val.unsqueeze(-2)).flatten(-2)
        gvn = self.rms_1plus(gv, ple["norm_conv"], group_size=d)

        gvn_t = gvn.transpose(1, 2)  # [B, 10240, L]
        if conv_tail is None:
            padded = F.pad(gvn_t, (9, 0))
        else:
            padded = torch.cat([conv_tail, gvn_t], dim=-1)
        new_tail = padded[:, :, -9:].detach()
        sc = F.silu(F.conv1d(padded, ple["conv1d"], bias=None, dilation=3, groups=self.d_hyper)).transpose(1, 2)
        return gv + sc.to(gv.dtype), new_tail

    def run_moe_mlp(self, x: torch.Tensor, ld: Dict[str, Any]) -> torch.Tensor:
        """Exact `512`-expert Top-10 MoE + Gated Shared Expert on CUDA (`x: [B, L, 2560]`),
        using pre-allocated per-GPU buffers during decode (`0` dynamic VRAM allocation!)."""
        B, L, D = x.shape
        N = B * L
        dev = ld["dev"]
        on_vram = ld["exp_on_vram"]
        xr = x.reshape(N, D)

        sh = F.linear(F.silu(F.linear(xr, ld["sh_gate"])) * F.linear(xr, ld["sh_up"]), ld["sh_down"])
        sh = torch.sigmoid(F.linear(xr, ld["sh_egate"])) * sh

        r_probs = F.softmax(F.linear(xr, ld["router_w"]).float(), dim=-1)
        top_w, top_i = torch.topk(r_probs, self.top_k_exp, dim=-1)  # [N, 10]
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True)).to(x.dtype)

        n_slots = N * self.top_k_exp
        if N <= 16:
            if on_vram and dev in self.moe_gu_buf and n_slots <= self.max_fast_moe_slots:
                fe = top_i.reshape(-1)
                gu_w = self.moe_gu_buf[dev][:n_slots]
                dn_w = self.moe_dn_buf[dev][:n_slots]
                torch.index_select(ld["exp_gate_up"], 0, fe, out=gu_w)
                torch.index_select(ld["exp_down"], 0, fe, out=dn_w)
            elif on_vram:
                fe = top_i.reshape(-1)
                gu_w = ld["exp_gate_up"].index_select(0, fe)
                dn_w = ld["exp_down"].index_select(0, fe)
            else:
                fe_cpu = top_i.reshape(-1).cpu()
                uniq_cpu, inv_cpu = torch.unique(fe_cpu, return_inverse=True)
                inv_gpu = inv_cpu.to(dev)
                gu_u = ld["exp_gate_up"].index_select(0, uniq_cpu).to(dev, non_blocking=True)
                dn_u = ld["exp_down"].index_select(0, uniq_cpu).to(dev, non_blocking=True)
                gu_w = gu_u.index_select(0, inv_gpu)
                dn_w = dn_u.index_select(0, inv_gpu)
            x_rep = xr.repeat_interleave(self.top_k_exp, dim=0).unsqueeze(1)
            gu_out = torch.bmm(x_rep, gu_w.transpose(1, 2))
            g_part, u_part = gu_out.chunk(2, dim=-1)
            act = F.silu(g_part) * u_part
            h_e = torch.bmm(act, dn_w.transpose(1, 2)).squeeze(1).view(N, self.top_k_exp, D)
            out_exp = (h_e * top_w.unsqueeze(-1)).sum(dim=1)
        else:
            out_exp = torch.zeros_like(xr)
            flat_e = top_i.reshape(-1)
            order = torch.argsort(flat_e)
            sorted_e = flat_e[order]
            tok_ord = torch.div(order, self.top_k_exp, rounding_mode="floor")
            w_ord = top_w.reshape(-1)[order].unsqueeze(-1)
            x_ord = xr.index_select(0, tok_ord)

            uniq_e, counts = torch.unique_consecutive(sorted_e, return_counts=True)
            u_list = uniq_e.tolist()
            c_list = counts.tolist()
            gu_all = ld["exp_gate_up"]
            dn_all = ld["exp_down"]
            cur = 0
            for e_id, cnt in zip(u_list, c_list):
                xe = x_ord[cur : cur + cnt]
                we = w_ord[cur : cur + cnt]
                gu_e = gu_all[e_id] if on_vram else gu_all[e_id].to(dev, non_blocking=True)
                dn_e = dn_all[e_id] if on_vram else dn_all[e_id].to(dev, non_blocking=True)
                gu = F.linear(xe, gu_e)
                gp, up = gu.chunk(2, dim=-1)
                he = F.linear(F.silu(gp) * up, dn_e)
                out_exp.index_add_(0, tok_ord[cur : cur + cnt], he * we)
                cur += cnt

        return (out_exp + sh).view(B, L, D)

    def encode_qsa_prefix_caches(self, ld: Dict[str, Any], x_pref: torch.Tensor) -> Dict[str, Any]:
        """Precomputes BOTH `raw` (Official QSA) and `zerotrain` (Exact Symmetric Closed-Form `ZeroTrain`,
        0 parameters, 0 hyperparameters, matching `zerotrain_closed_form.py`!) prefix index caches (`BF16` & `INT2`)."""
        dev = ld["dev"]
        at = ld["attn"]
        P = x_pref.shape[0]
        Ng = P // 4
        cos_all, sin_all = self.get_cos_sin(P, 0, dev)
        cos_g, sin_g = cos_all[: Ng * 4 : 4], sin_all[: Ng * 4 : 4]

        iqk = F.linear(x_pref[: Ng * 4], at["iqk_proj"])  # [P, 640]
        iq_pre, ik_pre = torch.split(iqk, [512, 128], dim=-1)

        # 1. Official Stock Raw QSA (`Mean(4) -> k_layernorm -> Group-0 RoPE`)
        ik_mean_raw = self.rms_1plus(ik_pre.view(Ng, 4, 128).float().mean(dim=1).to(x_pref.dtype), at["ik_norm"])
        k_raw_bf16 = self.apply_p_rope(ik_mean_raw, cos_g, sin_g).float()  # [Ng, 128]
        k_raw_int2 = self.apply_p_rope(quant_int2_per_vec(ik_mean_raw.float()).to(x_pref.dtype), cos_g, sin_g).float()

        # 2. Exact Symmetric Closed-Form `ZeroTrain` (Section 3, Eqs. 6-8; uniform locked prefix background `mu_q_pref` & `mu_k_pref`,
        # strictly causal for all generation steps `t >= P` and ZERO early-vs-late causal ramp bias across `[1 .. int_end-1]`)
        int_end = max(2, Ng - 3)
        q0 = self.rms_1plus(iq_pre.view(Ng * 4, 4, 128), at["iq_norm"]).float()
        q_int = q0[4 : int_end * 4] if int_end * 4 > 4 else q0
        mu_q_pref = q_int.mean(dim=0)  # [4, 128]
        q_tot_e32 = (q_int[..., :32].pow(2) + q_int[..., 32:64].pow(2)).mean(dim=0)
        q_mu_e32 = mu_q_pref[:, :32].pow(2) + mu_q_pref[:, 32:64].pow(2)
        wiener_q32 = (q_mu_e32 / (q_tot_e32 + 1e-8)).clamp(0.0, 1.0)
        wiener_q64 = torch.cat([wiener_q32, wiener_q32], dim=-1).contiguous()

        k_f = ik_mean_raw.float()                                           # [Ng, 128]
        mu_k_1d = k_f[1:].mean(dim=0) if Ng > 1 else k_f.mean(dim=0)        # [128] uniform across prefix candidates!
        mu_k_sum_init = k_f[1:].sum(dim=0) if Ng > 1 else k_f.sum(dim=0)
        mu_k_cnt_init = max(1, Ng - 1)
        mu_k = mu_k_1d.unsqueeze(0).expand_as(k_f)                          # [Ng, 128]

        half_span = max(1.0, float((Ng - 1) * 4) * 0.5)
        w64 = rotary_circular_variance_mask_halfsplit(self.inv_freq_by_dev[dev], half_span)  # [64]

        # Symmetric Pre-RoPE & Pre-Quantization Key Centering:
        # Remove multi-cycle helical rotary key mean `w64 * mu_k_1d[:64]` from BOTH `BF16` and `INT2`,
        # preserving `(1 - w64) * mu_k_1d[:64]` slow recency prior and `mu_k_1d[64:]` uniform NoPE ReLU operating point!
        dyn_k = k_f - mu_k
        mu_k_kept = torch.cat([(1.0 - w64) * mu_k_1d[:64], mu_k_1d[64:]], dim=-1).unsqueeze(0)  # [1, 128]

        k_zt_bf16 = self.apply_p_rope((dyn_k + mu_k_kept).to(x_pref.dtype), cos_g, sin_g).float()
        k_ropeonly_bf16 = torch.cat([k_zt_bf16[:, :64], k_raw_bf16[:, 64:]], dim=-1).contiguous()
        k_zt_int2 = self.apply_p_rope((quant_int2_per_vec(dyn_k) + mu_k_kept).to(x_pref.dtype), cos_g, sin_g).float()
        dc_nope = torch.einsum("hd,d->h", mu_q_pref[:, 64:], mu_k_1d[64:]).contiguous()          # [4] candidate-uniform scalar!

        return {
            "P": P,
            "Ng": Ng,
            "k_raw_bf16": k_raw_bf16,
            "k_raw_int2": k_raw_int2,
            "k_zt_bf16": k_zt_bf16,
            "k_ropeonly_bf16": k_ropeonly_bf16,
            "k_zt_int2": k_zt_int2,
            "mu_k_sum_init": mu_k_sum_init,
            "mu_k_cnt_init": mu_k_cnt_init,
            "dc_nope": dc_nope,                       # [4] uniform per-head NoPE ReLU baseline
            "w64": w64,                               # [64]
            "mu_q_pref": mu_q_pref,                   # [4, 128]
            "wiener_q64": wiener_q64,                 # [4, 64]
        }

    def score_qsa_arm(
        self,
        qn_i: torch.Tensor,
        x_dtype: torch.dtype,
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        qsa_cache: Dict[str, Any],
        qsa_mode: str,
        quant_mode: str,
        k_suf_raw_bf16: Optional[torch.Tensor] = None,
        k_suf_raw_int2: Optional[torch.Tensor] = None,
        k_suf_zt_bf16: Optional[torch.Tensor] = None,
        k_suf_zt_int2: Optional[torch.Tensor] = None,
        k_suf_ropeonly: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Scores full-stream `[0 .. Ng + N_suf)` 4-token groups for pre-projected `qn_i: [L_q, 4, 128]` float32."""
        def _cat(k_pref: torch.Tensor, k_s: Optional[torch.Tensor]) -> torch.Tensor:
            return torch.cat([k_pref, k_s], dim=0) if (k_s is not None and k_s.shape[0] > 0) else k_pref

        if qsa_mode == "raw":
            qr_stat = self.apply_p_rope(qn_i.to(x_dtype), cos_q[:, None, :], sin_q[:, None, :]).float()
            kg = _cat(qsa_cache["k_raw_bf16"], k_suf_raw_bf16) if quant_mode == "bf16" else _cat(qsa_cache["k_raw_int2"], k_suf_raw_int2)
            dots = torch.einsum("qhd,gd->qhg", qr_stat, kg) * (128.0 ** -0.5)
            return F.relu(dots).sum(dim=1)

        if qsa_mode == "zerotrain_wiener2d":
            mu_q = qsa_cache["mu_q_pref"].unsqueeze(0)
            q64 = qn_i[..., :64]
            m64 = mu_q[..., :64]
            qp = torch.stack([q64[..., :32], q64[..., 32:]], dim=-1)
            mp = torch.stack([m64[..., :32], m64[..., 32:]], dim=-1)
            dot = (qp * mp).sum(dim=-1)
            qn2 = qp.pow(2).sum(dim=-1)
            mn2 = mp.pow(2).sum(dim=-1)
            sin2_32 = (1.0 - dot.pow(2) / (qn2 * mn2 + 1e-8)).clamp(0.0, 1.0)
            ppos_32 = (dot / (mn2 + 1e-8)).clamp_min(0.0)
            g32 = torch.minimum(sin2_32, ppos_32)
            g64 = torch.cat([g32, g32], dim=-1)
            w64 = qsa_cache["w64"].view(1, 1, 64)
            wq64 = qsa_cache["wiener_q64"].unsqueeze(0)
            a64 = g64 * wq64 * w64.pow(2)
            qn_deb = qn_i.clone()
            qn_deb[..., :64] = q64 - a64 * m64
            qr_deb = self.apply_p_rope(qn_deb.to(x_dtype), cos_q[:, None, :], sin_q[:, None, :]).float()
            kg = _cat(qsa_cache["k_ropeonly_bf16"], k_suf_ropeonly)
            dots = torch.einsum("qhd,gd->qhg", qr_deb, kg) * (128.0 ** -0.5)
            return F.relu(dots).sum(dim=1)

        if qsa_mode == "zerotrain_key_only":
            qr_stat = self.apply_p_rope(qn_i.to(x_dtype), cos_q[:, None, :], sin_q[:, None, :]).float()
            kg = _cat(qsa_cache["k_ropeonly_bf16"], k_suf_ropeonly)
            dots = torch.einsum("qhd,gd->qhg", qr_stat, kg) * (128.0 ** -0.5)
            return F.relu(dots).sum(dim=1)

        if qsa_mode == "zerotrain_rope_only":
            mu_q = qsa_cache["mu_q_pref"].unsqueeze(0)
            alpha_r = non_overshooting_orth_gate(qn_i[..., :64], mu_q[..., :64])
            w64 = qsa_cache["w64"].view(1, 1, 64)
            qn_deb = qn_i.clone()
            qn_deb[..., :64] = qn_i[..., :64] - alpha_r * (mu_q[..., :64] * w64)
            qr_deb = self.apply_p_rope(qn_deb.to(x_dtype), cos_q[:, None, :], sin_q[:, None, :]).float()
            kg = _cat(qsa_cache["k_ropeonly_bf16"], k_suf_ropeonly)
            dots = torch.einsum("qhd,gd->qhg", qr_deb, kg) * (128.0 ** -0.5)
            return F.relu(dots).sum(dim=1)

        if qsa_mode == "zerotrain":
            mu_q = qsa_cache["mu_q_pref"].unsqueeze(0)                              # [1, 4, 128] locked prefix background mean
            alpha_r = non_overshooting_orth_gate(qn_i[..., :64], mu_q[..., :64])    # [L_q, 4, 1] (0 sign-flips!)
            gamma_n = non_overshooting_orth_gate(qn_i[..., 64:], mu_q[..., 64:])    # [L_q, 4, 1] (0 sign-flips, full strength!)
            w64 = qsa_cache["w64"].view(1, 1, 64)

            qn_deb = torch.empty_like(qn_i)
            qn_deb[..., :64] = qn_i[..., :64] - alpha_r * (mu_q[..., :64] * w64)
            qn_deb[..., 64:] = qn_i[..., 64:] - gamma_n * mu_q[..., 64:]
            qr_deb = self.apply_p_rope(qn_deb.to(x_dtype), cos_q[:, None, :], sin_q[:, None, :]).float()

            k_tot = _cat(qsa_cache["k_zt_bf16"], k_suf_zt_bf16) if quant_mode == "bf16" else _cat(qsa_cache["k_zt_int2"], k_suf_zt_int2)
            z = (torch.einsum("qhd,gd->qhg", qr_deb, k_tot) + gamma_n * qsa_cache["dc_nope"].view(1, 4, 1)) * (128.0 ** -0.5)
            return F.relu(z).sum(dim=1)

        raise ValueError(qsa_mode)

    @torch.inference_mode()
    def prefill_shared_prefix(self, prefix_ids: List[int]) -> List[Dict[str, Any]]:
        """Prefills `[0 .. P-1]` (`P` multiple of 64) ONCE across all 48 layers (`B = 1`),
        returning per-layer GDN recurrent states + Full-Attention KV & QSA prefix index caches!"""
        P = len(prefix_ids)
        assert P % 4 == 0, f"Prefix length {P} must be a multiple of 4"
        ids_2d = torch.tensor([prefix_ids], dtype=torch.long)
        x_emb = F.embedding(ids_2d.to(self.devices[0]), self.embed_w)  # [1, P, 2560] on cuda:0
        ple_emb_l1 = self.lookup_ple_embeddings(ids_2d, self.layers[1]["dev"])

        hyper_x = x_emb.repeat(1, 1, self.hc_count)
        del x_emb
        base_caches: List[Dict[str, Any]] = []

        for li, ld in enumerate(self.layers):
            dev = ld["dev"]
            if hyper_x.device != dev:
                hyper_x = hyper_x.to(dev)

            ple_tail = None
            if ld["ple"] is not None:
                ple_out, ple_tail = self.run_ple_layer1(hyper_x, ple_emb_l1, ld["ple"], conv_tail=None)
                hyper_x = hyper_x + ple_out
                del ple_out, ple_emb_l1

            x_in, hyper_orig, inj_w = self.apply_hc(hyper_x, ld["attn_hc"])

            if ld["type"] == "linear_attention":
                g = ld["gdn"]
                mq = F.linear(x_in, g["qkv"]).transpose(1, 2)
                conv_tail = mq[:, :, -3:].detach().clone()
                mout = F.silu(F.conv1d(F.pad(mq, (3, 0)), g["conv"], groups=g["conv"].shape[0])[:, :, :P]).transpose(1, 2)
                del mq
                dk_tot = self.lin_hk * self.lin_dk
                dv_tot = self.lin_hv * self.lin_dv
                qg, kg, vg = torch.split(mout, [dk_tot, dk_tot, dv_tot], dim=-1)
                qg = qg.reshape(1, P, self.lin_hk, self.lin_dk)
                kg = kg.reshape(1, P, self.lin_hk, self.lin_dk)
                vg = vg.reshape(1, P, self.lin_hv, self.lin_dv)
                beta = torch.sigmoid(F.linear(x_in, g["b"]).float())
                dec = -g["A_log"].exp() * F.softplus(F.linear(x_in, g["a"]).float() + g["dt_bias"])

                co, S_P = gdn_chunk_prefill(qg, kg, vg, g=dec, beta=beta, chunk_size=64, head_block=self.gdn_head_block)
                del mout, qg, kg, vg, beta, dec
                z = F.linear(x_in, g["z"]).view(1, P, self.lin_hv, self.lin_dv)
                cf = co.float().reshape(-1, self.lin_dv)
                del co
                cf = (cf * torch.rsqrt(cf.pow(2).mean(-1, keepdim=True) + self.eps)) * g["norm_w"] * torch.sigmoid(z.float().reshape(-1, self.lin_dv))
                del z
                attn_out = F.linear(cf.to(x_in.dtype).view(1, P, self.lin_hv * self.lin_dv), g["out"])
                del cf
                base_caches.append({"type": "gdn", "S": S_P.detach(), "conv": conv_tail, "ple_tail": ple_tail})
            else:
                at = ld["attn"]
                cos_p, sin_p = self.get_cos_sin(P, 0, dev)
                qr_raw, gate = torch.chunk(F.linear(x_in, at["q_proj"]).view(1, P, self.hq, self.d_head * 2), 2, dim=-1)
                qp = self.rms_1plus(qr_raw, at["q_norm"]).transpose(1, 2)  # [1, 24, P, 256]
                kp = self.rms_1plus(F.linear(x_in, at["k_proj"]).view(1, P, self.hkv, self.d_head), at["k_norm"]).transpose(1, 2)
                vp = F.linear(x_in, at["v_proj"]).view(1, P, self.hkv, self.d_head).transpose(1, 2)

                qr = self.apply_p_rope(qp, cos_p[None, None, :, :], sin_p[None, None, :, :])
                kr = self.apply_p_rope(kp, cos_p[None, None, :, :], sin_p[None, None, :, :])

                kr_rep = kr.repeat_interleave(self.gqa, dim=1)
                vp_rep = vp.repeat_interleave(self.gqa, dim=1)
                if P <= 8192:
                    ao = F.scaled_dot_product_attention(qr, kr_rep, vp_rep, is_causal=True)
                else:
                    ao_chunks = []
                    for c0 in range(0, P, 1024):
                        c1 = min(P, c0 + 1024)
                        q_c = qr[:, :, c0:c1, :]
                        k_c = kr_rep[:, :, :c1, :]
                        v_c = vp_rep[:, :, :c1, :]
                        r_idx = torch.arange(c0, c1, device=dev)[:, None]
                        c_idx = torch.arange(0, c1, device=dev)[None, :]
                        m_c = torch.where(c_idx <= r_idx, 0.0, float("-inf")).to(qr.dtype)
                        ao_chunks.append(F.scaled_dot_product_attention(q_c, k_c, v_c, attn_mask=m_c))
                    ao = torch.cat(ao_chunks, dim=2)
                del kr_rep, vp_rep
                ao_flat = ao.transpose(1, 2).contiguous().view(1, P, self.hq * self.d_head)
                del ao, qr, qp, kp
                attn_out = F.linear(ao_flat * torch.sigmoid(gate.reshape(1, P, self.hq * self.d_head)), at["o_proj"])
                del ao_flat, gate

                qsa_c = self.encode_qsa_prefix_caches(ld, x_in[0].detach())
                Ng = P // 4
                kr_c = kr.detach().contiguous()
                vp_c = vp.detach().contiguous()
                del kr, vp
                base_caches.append({
                    "type": "attn",
                    "P": P,
                    "Ng": Ng,
                    "kr": kr_c,
                    "vp": vp_c,
                    "kr_grp": kr_c[0, :, : Ng * 4, :].view(self.hkv, Ng, 4, self.d_head),
                    "vp_grp": vp_c[0, :, : Ng * 4, :].view(self.hkv, Ng, 4, self.d_head),
                    "qsa": qsa_c,
                    "ple_tail": ple_tail,
                })

            del x_in
            hyper_x = hyper_orig + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
            del hyper_orig, attn_out, inj_w
            x_mlp_in, hyper_orig2, inj_w2 = self.apply_hc(hyper_x, ld["mlp_hc"])
            mlp_out = self.run_moe_mlp(x_mlp_in, ld)
            del x_mlp_in
            hyper_x = hyper_orig2 + (mlp_out.unsqueeze(-2) * inj_w2.unsqueeze(-1)).flatten(-2)
            del hyper_orig2, mlp_out, inj_w2

        del hyper_x
        return base_caches

    @torch.inference_mode()
    def decode_arms_batched(
        self,
        prefix_ids: List[int],
        base_caches: List[Dict[str, Any]],
        query_ids: List[int],
        arm_specs: Sequence[Tuple[str, str, int, str]],
        cap: int = 6144,
        ev_token_spans: Optional[Sequence[Sequence[int]]] = None,
        progress_cb: Optional[Any] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Runs all `A` arms in one shared-prefix pass, dynamically shrinking the active batch as arms finish `<|im_end|>`!"""
        A = len(arm_specs)
        P = len(prefix_ids)
        L_q = len(query_ids)
        max_suf = L_q + cap + 16
        scale = self.d_head ** -0.5
        stop_ids = {248046, 248044}  # <|im_end|>, <|endoftext|>
        think_close_toks = set(self.tokenizer.encode("</think>", add_special_tokens=False).ids)

        Ng = P // 4
        ev_grp_set = set()
        if ev_token_spans:
            for a_t, b_t in ev_token_spans:
                for tok_i in range(max(4, a_t), min(P - 12, b_t)):
                    ev_grp_set.add(tok_i // 4)
        ev_grp_tensor_by_dev = {
            dev: torch.tensor(sorted(ev_grp_set), dtype=torch.long, device=dev)
            for dev in self.devices
        } if ev_grp_set else {}

        max_suf_groups = (max_suf // 4) + 2
        live: List[Dict[str, Any]] = []
        for li, bc in enumerate(base_caches):
            dev = self.layers[li]["dev"]
            pt = bc["ple_tail"].expand(A, -1, -1).clone() if bc["ple_tail"] is not None else None
            if bc["type"] == "gdn":
                live.append({
                    "type": "gdn",
                    "S": bc["S"].expand(A, -1, -1, -1).clone(),
                    "conv": bc["conv"].expand(A, -1, -1).clone(),
                    "ple_tail": pt,
                })
            else:
                qc = bc["qsa"]
                live.append({
                    "type": "attn",
                    "k_suf": torch.empty((A, self.hkv, max_suf, self.d_head), dtype=torch.bfloat16, device=dev),
                    "v_suf": torch.empty((A, self.hkv, max_suf, self.d_head), dtype=torch.bfloat16, device=dev),
                    "ik_suf_pre": torch.empty((A, max_suf, 128), dtype=torch.float32, device=dev),
                    "qsa_suf_raw_bf16": torch.empty((A, max_suf_groups, 128), dtype=torch.float32, device=dev),
                    "qsa_suf_raw_int2": torch.empty((A, max_suf_groups, 128), dtype=torch.float32, device=dev),
                    "qsa_suf_zt_bf16": torch.empty((A, max_suf_groups, 128), dtype=torch.float32, device=dev),
                    "qsa_suf_zt_int2": torch.empty((A, max_suf_groups, 128), dtype=torch.float32, device=dev),
                    "qsa_suf_ropeonly": torch.empty((A, max_suf_groups, 128), dtype=torch.float32, device=dev),
                    "mu_sum": qc["mu_k_sum_init"].unsqueeze(0).expand(A, -1).clone(),
                    "mu_cnt": int(qc["mu_k_cnt_init"]),
                    "suf_groups_built": 0,
                    "ple_tail": pt,
                })

        hist_2d = torch.tensor([prefix_ids[-2:]], dtype=torch.long).expand(A, -1).clone()
        cur_2d = torch.tensor([query_ids], dtype=torch.long).expand(A, -1).contiguous()
        suf_len = 0
        gen_ids: List[List[int]] = [[] for _ in range(A)]
        ended: List[Optional[str]] = [None] * A
        think_seen: List[bool] = [False] * A
        ev_recall_sum = [0.0] * A
        ev_recall_cnt = [0] * A
        last_prog_ts = time.time()

        for step in range(cap):
            active = [ai for ai in range(A) if ended[ai] is None]
            if not active:
                break
            B_act = len(active)
            all_active = (B_act == A)
            act_cpu = None if all_active else torch.tensor(active, dtype=torch.long)
            act_by_dev = {} if all_active else {dev: act_cpu.to(dev, non_blocking=True) for dev in self.devices}

            cur_act = cur_2d if all_active else cur_2d.index_select(0, act_cpu)
            hist_act = hist_2d if all_active else hist_2d.index_select(0, act_cpu)
            L_in = cur_act.shape[1]
            cur_pos = P + suf_len
            ple_win = torch.cat([hist_act, cur_act], dim=1)
            if all_active:
                hist_2d = ple_win[:, -2:].clone()
            else:
                hist_2d.index_copy_(0, act_cpu, ple_win[:, -2:])

            x_emb = F.embedding(cur_act.to(self.devices[0], non_blocking=True), self.embed_w)
            ple_emb_l1 = self.lookup_ple_embeddings(ple_win, self.layers[1]["dev"])[:, -L_in:, :]
            hyper_x = x_emb.repeat(1, 1, self.hc_count)
            sample_ev = bool(ev_grp_set) and (step == 0 or (step % 16 == 0))

            for li, ld in enumerate(self.layers):
                dev = ld["dev"]
                st = live[li]
                act_dev = None if all_active else act_by_dev[dev]
                if hyper_x.device != dev:
                    hyper_x = hyper_x.to(dev)

                if ld["ple"] is not None:
                    pt_in = st["ple_tail"] if all_active else st["ple_tail"].index_select(0, act_dev)
                    ple_out, pt_new = self.run_ple_layer1(hyper_x, ple_emb_l1, ld["ple"], conv_tail=pt_in)
                    if all_active:
                        st["ple_tail"] = pt_new
                    else:
                        st["ple_tail"].index_copy_(0, act_dev, pt_new)
                    hyper_x = hyper_x + ple_out

                x_in, hyper_orig, inj_w = self.apply_hc(hyper_x, ld["attn_hc"])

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
                    dk_tot = self.lin_hk * self.lin_dk
                    dv_tot = self.lin_hv * self.lin_dv
                    qg, kg, vg = torch.split(mout, [dk_tot, dk_tot, dv_tot], dim=-1)
                    rep = self.lin_hv // self.lin_hk
                    qg = l2norm(qg.view(B_act, L_in, self.lin_hk, self.lin_dk).repeat_interleave(rep, dim=2).transpose(1, 2).float()) * (self.lin_dk ** -0.5)
                    kg = l2norm(kg.view(B_act, L_in, self.lin_hk, self.lin_dk).repeat_interleave(rep, dim=2).transpose(1, 2).float())
                    vg = vg.view(B_act, L_in, self.lin_hv, self.lin_dv).transpose(1, 2).float()
                    z = F.linear(x_in, g["z"]).view(B_act, L_in, self.lin_hv, self.lin_dv)
                    beta = torch.sigmoid(F.linear(x_in, g["b"]).float()).transpose(1, 2)
                    dec = (-g["A_log"].exp() * F.softplus(F.linear(x_in, g["a"]).float() + g["dt_bias"])).transpose(1, 2)

                    S = st["S"] if all_active else st["S"].index_select(0, act_dev)
                    if L_in == 1:
                        S = S * dec[:, :, 0].exp()[..., None, None]
                        mem = torch.einsum("bhkv,bhk->bhv", S, kg[:, :, 0])
                        dlt = (vg[:, :, 0] - mem) * beta[:, :, 0].unsqueeze(-1)
                        S = S + kg[:, :, 0].unsqueeze(-1) * dlt.unsqueeze(-2)
                        out_1 = torch.einsum("bhkv,bhk->bhv", S, qg[:, :, 0]).unsqueeze(1)
                        cf = out_1.reshape(-1, self.lin_dv)
                    else:
                        outs = torch.empty_like(vg)
                        for ti in range(L_in):
                            S = S * dec[:, :, ti].exp()[..., None, None]
                            mem = torch.einsum("bhkv,bhk->bhv", S, kg[:, :, ti])
                            dlt = (vg[:, :, ti] - mem) * beta[:, :, ti].unsqueeze(-1)
                            S = S + kg[:, :, ti].unsqueeze(-1) * dlt.unsqueeze(-2)
                            outs[:, :, ti] = torch.einsum("bhkv,bhk->bhv", S, qg[:, :, ti])
                        cf = outs.transpose(1, 2).contiguous().reshape(-1, self.lin_dv)
                    if all_active:
                        st["S"] = S
                    else:
                        st["S"].index_copy_(0, act_dev, S)
                    cf = (cf * torch.rsqrt(cf.pow(2).mean(-1, keepdim=True) + self.eps)) * g["norm_w"] * torch.sigmoid(z.float().reshape(-1, self.lin_dv))
                    attn_out = F.linear(cf.to(x_in.dtype).view(B_act, L_in, self.lin_hv * self.lin_dv), g["out"])
                else:
                    at = ld["attn"]
                    bc = base_caches[li]
                    cos_s, sin_s = self.get_cos_sin(L_in, cur_pos, dev)
                    qr_raw, gate = torch.chunk(F.linear(x_in, at["q_proj"]).view(B_act, L_in, self.hq, self.d_head * 2), 2, dim=-1)
                    qp = self.rms_1plus(qr_raw, at["q_norm"]).transpose(1, 2)
                    kp = self.rms_1plus(F.linear(x_in, at["k_proj"]).view(B_act, L_in, self.hkv, self.d_head), at["k_norm"]).transpose(1, 2)
                    vp = F.linear(x_in, at["v_proj"]).view(B_act, L_in, self.hkv, self.d_head).transpose(1, 2)

                    qr = self.apply_p_rope(qp, cos_s[None, None, :, :], sin_s[None, None, :, :])
                    kr = self.apply_p_rope(kp, cos_s[None, None, :, :], sin_s[None, None, :, :])

                    if all_active:
                        st["k_suf"][:, :, suf_len : suf_len + L_in, :] = kr
                        st["v_suf"][:, :, suf_len : suf_len + L_in, :] = vp
                    else:
                        st["k_suf"][act_dev, :, suf_len : suf_len + L_in, :] = kr
                        st["v_suf"][act_dev, :, suf_len : suf_len + L_in, :] = vp
                    tot_suf = suf_len + L_in

                    iqk_all = F.linear(x_in, at["iqk_proj"])
                    iq_all, ik_all = torch.split(iqk_all, [512, 128], dim=-1)
                    qn_all = self.rms_1plus(iq_all.view(B_act, L_in, 4, 128), at["iq_norm"]).float()

                    if all_active:
                        st["ik_suf_pre"][:, suf_len : tot_suf, :] = ik_all.float()
                    else:
                        st["ik_suf_pre"][act_dev, suf_len : tot_suf, :] = ik_all.float()

                    # Append newly completed 4-token suffix groups into the dynamic QSA indexer cache (100% official full-stream QSA!)
                    new_suf_groups = tot_suf // 4
                    old_suf_groups = st["suf_groups_built"]
                    if new_suf_groups > old_suf_groups:
                        qc = bc["qsa"]
                        w64 = qc["w64"]
                        for sg in range(old_suf_groups, new_suf_groups):
                            s0, s1 = sg * 4, (sg + 1) * 4
                            ik_slice = st["ik_suf_pre"][:, s0:s1, :] if all_active else st["ik_suf_pre"][act_dev, s0:s1, :]
                            ik_grp_new = self.rms_1plus(ik_slice.mean(dim=1).to(x_in.dtype), at["ik_norm"]).float()
                            cos_g, sin_g = self.get_cos_sin(1, (Ng + sg) * 4, dev)
                            k_raw_bf16_new = self.apply_p_rope(ik_grp_new.to(x_in.dtype), cos_g, sin_g).float()
                            k_raw_int2_new = self.apply_p_rope(quant_int2_per_vec(ik_grp_new).to(x_in.dtype), cos_g, sin_g).float()

                            if all_active:
                                st["mu_sum"] = st["mu_sum"] + ik_grp_new
                                mu_cur = st["mu_sum"] / float(st["mu_cnt"] + 1)
                            else:
                                st["mu_sum"][act_dev] = st["mu_sum"][act_dev] + ik_grp_new
                                mu_cur = st["mu_sum"][act_dev] / float(st["mu_cnt"] + 1)
                            st["mu_cnt"] += 1

                            dyn_k_new = ik_grp_new - mu_cur
                            mu_kept_new = torch.cat([(1.0 - w64).unsqueeze(0) * mu_cur[:, :64], mu_cur[:, 64:]], dim=-1)
                            k_zt_bf16_new = self.apply_p_rope((dyn_k_new + mu_kept_new).to(x_in.dtype), cos_g, sin_g).float()
                            k_zt_int2_new = self.apply_p_rope((quant_int2_per_vec(dyn_k_new) + mu_kept_new).to(x_in.dtype), cos_g, sin_g).float()
                            k_ro_new = torch.cat([k_zt_bf16_new[:, :64], k_raw_bf16_new[:, 64:]], dim=-1)

                            if all_active:
                                st["qsa_suf_raw_bf16"][:, sg, :] = k_raw_bf16_new
                                st["qsa_suf_raw_int2"][:, sg, :] = k_raw_int2_new
                                st["qsa_suf_zt_bf16"][:, sg, :] = k_zt_bf16_new
                                st["qsa_suf_zt_int2"][:, sg, :] = k_zt_int2_new
                                st["qsa_suf_ropeonly"][:, sg, :] = k_ro_new
                            else:
                                st["qsa_suf_raw_bf16"][act_dev, sg, :] = k_raw_bf16_new
                                st["qsa_suf_raw_int2"][act_dev, sg, :] = k_raw_int2_new
                                st["qsa_suf_zt_bf16"][act_dev, sg, :] = k_zt_bf16_new
                                st["qsa_suf_zt_int2"][act_dev, sg, :] = k_zt_int2_new
                                st["qsa_suf_ropeonly"][act_dev, sg, :] = k_ro_new
                        st["suf_groups_built"] = new_suf_groups

                    suf_causal = None
                    if L_in > 1:
                        r_s = torch.arange(suf_len, tot_suf, device=dev)[:, None]
                        c_s = torch.arange(0, tot_suf, device=dev)[None, :]
                        suf_causal = torch.where(c_s <= r_s, 0.0, float("-inf")).to(torch.float32)

                    ao_arms = torch.empty((B_act, self.hkv, self.gqa, L_in, self.d_head), dtype=torch.bfloat16, device=dev)
                    ev_gt = ev_grp_tensor_by_dev.get(dev) if sample_ev else None

                    for bi, ai in enumerate(active):
                        _, qmode, bud, quant_m = arm_specs[ai]
                        qa_i = qr[bi].view(self.hkv, self.gqa, L_in, self.d_head)
                        ks_i = st["k_suf"][ai, :, :tot_suf, :]
                        vs_i = st["v_suf"][ai, :, :tot_suf, :]
                        T_end = P + tot_suf

                        if qmode == "dense" or T_end <= bud:
                            kp_sel = bc["kr"][0]
                            vp_sel = bc["vp"][0]
                            if ev_gt is not None:
                                ev_recall_sum[ai] += 1.0
                                ev_recall_cnt[ai] += 1
                            if L_in <= 64:
                                lg_p = torch.matmul(qa_i, kp_sel.unsqueeze(1).transpose(-1, -2)).float() * scale
                                lg_s = torch.matmul(qa_i, ks_i.unsqueeze(1).transpose(-1, -2)).float() * scale
                                if suf_causal is not None:
                                    lg_s = lg_s + suf_causal.view(1, 1, L_in, tot_suf)
                                pr = F.softmax(torch.cat([lg_p, lg_s], dim=-1), dim=-1).to(torch.bfloat16)
                                n_p = kp_sel.shape[1]
                                ao_arms[bi] = torch.matmul(pr[..., :n_p], vp_sel.unsqueeze(1)) + torch.matmul(pr[..., n_p:], vs_i.unsqueeze(1))
                            else:
                                for q0 in range(0, L_in, 64):
                                    q1 = min(L_in, q0 + 64)
                                    qa_sub = qa_i[:, :, q0:q1, :]
                                    lg_p = torch.matmul(qa_sub, kp_sel.unsqueeze(1).transpose(-1, -2)).float() * scale
                                    lg_s = torch.matmul(qa_sub, ks_i.unsqueeze(1).transpose(-1, -2)).float() * scale
                                    if suf_causal is not None:
                                        lg_s = lg_s + suf_causal[q0:q1, :].view(1, 1, q1 - q0, tot_suf)
                                    pr = F.softmax(torch.cat([lg_p, lg_s], dim=-1), dim=-1).to(torch.bfloat16)
                                    n_p = kp_sel.shape[1]
                                    ao_arms[bi, :, :, q0:q1, :] = torch.matmul(pr[..., :n_p], vp_sel.unsqueeze(1)) + torch.matmul(pr[..., n_p:], vs_i.unsqueeze(1))
                        else:
                            # Official HF `select_compression_indices(scores, attention_mask, budget, group_size=4)`:
                            #   - `own_group = q_pos // 4` unconditionally keeps `[own_group * 4 .. q_pos]` (`1..4` causal tokens)
                            #   - `k_prior = max(1, (bud - 4) // 4)` strictly earlier complete groups `[0 .. own_group - 1]`
                            #     compete purely via `topk(k_prior)` across BOTH prefix `[0 .. Ng-1]` AND generated suffix `[Ng .. own_group-1]`!
                            n_sg = st["suf_groups_built"]
                            sc_g = self.score_qsa_arm(
                                qn_all[bi],
                                x_in.dtype,
                                cos_s,
                                sin_s,
                                bc["qsa"],
                                qmode,
                                quant_m,
                                k_suf_raw_bf16=st["qsa_suf_raw_bf16"][ai, :n_sg],
                                k_suf_raw_int2=st["qsa_suf_raw_int2"][ai, :n_sg],
                                k_suf_zt_bf16=st["qsa_suf_zt_bf16"][ai, :n_sg],
                                k_suf_zt_int2=st["qsa_suf_zt_int2"][ai, :n_sg],
                                k_suf_ropeonly=st["qsa_suf_ropeonly"][ai, :n_sg],
                            )
                            k_prior = max(1, (bud - 4) // 4)

                            def _attend_full_stream_row(qi: int, record_ev: bool) -> torch.Tensor:
                                q_pos_i = cur_pos + qi
                                T_cur_i = q_pos_i + 1
                                own_grp = q_pos_i // 4
                                qa_q = qa_i[:, :, qi : qi + 1, :]
                                if own_grp <= k_prior:
                                    if record_ev and ev_gt is not None:
                                        ev_recall_sum[ai] += 1.0
                                        ev_recall_cnt[ai] += 1
                                    kp_all = bc["kr"][0]
                                    vp_all = bc["vp"][0]
                                    s_end = qi + 1 if L_in > 1 else tot_suf
                                    lg_p = torch.matmul(qa_q, kp_all.unsqueeze(1).transpose(-1, -2)).float() * scale
                                    lg_s = torch.matmul(qa_q, ks_i[:, :s_end, :].unsqueeze(1).transpose(-1, -2)).float() * scale
                                    pr = F.softmax(torch.cat([lg_p, lg_s], dim=-1), dim=-1).to(torch.bfloat16)
                                    n_p = kp_all.shape[1]
                                    return torch.matmul(pr[..., :n_p], vp_all.unsqueeze(1)) + torch.matmul(pr[..., n_p:], vs_i[:, :s_end, :].unsqueeze(1))

                                sel_g = sc_g[qi, :own_grp].topk(k_prior, dim=-1).indices.sort().values
                                pref_mask = sel_g < Ng
                                sel_pref_g = sel_g[pref_mask]
                                sel_suf_g = sel_g[~pref_mask] - Ng
                                if record_ev and ev_gt is not None:
                                    ev_recall_sum[ai] += (
                                        float(torch.isin(ev_gt, sel_pref_g).float().mean().item()) if sel_pref_g.numel() > 0 else 0.0
                                    )
                                    ev_recall_cnt[ai] += 1

                                kp_parts = []
                                vp_parts = []
                                if sel_pref_g.numel() > 0:
                                    kp_parts.append(bc["kr_grp"].index_select(1, sel_pref_g).reshape(self.hkv, -1, self.d_head))
                                    vp_parts.append(bc["vp_grp"].index_select(1, sel_pref_g).reshape(self.hkv, -1, self.d_head))

                                own_suf_start = own_grp * 4 - P
                                suf_end_pos = T_cur_i - P
                                own_suf_toks = torch.arange(own_suf_start, suf_end_pos, device=dev, dtype=torch.long)
                                if sel_suf_g.numel() > 0:
                                    suf_prior_toks = (sel_suf_g.unsqueeze(-1) * 4 + torch.arange(4, device=dev)).reshape(-1)
                                    suf_tok_idx = torch.cat([suf_prior_toks, own_suf_toks], dim=0)
                                else:
                                    suf_tok_idx = own_suf_toks
                                kp_parts.append(st["k_suf"][ai].index_select(1, suf_tok_idx))
                                vp_parts.append(st["v_suf"][ai].index_select(1, suf_tok_idx))

                                kp_cat = torch.cat(kp_parts, dim=1) if len(kp_parts) > 1 else kp_parts[0]
                                vp_cat = torch.cat(vp_parts, dim=1) if len(vp_parts) > 1 else vp_parts[0]
                                lg = torch.matmul(qa_q, kp_cat.unsqueeze(1).transpose(-1, -2)).float() * scale
                                pr = F.softmax(lg, dim=-1).to(torch.bfloat16)
                                return torch.matmul(pr, vp_cat.unsqueeze(1))

                            if L_in == 1:
                                ao_arms[bi] = _attend_full_stream_row(0, record_ev=True)
                            else:
                                for qi in range(L_in):
                                    ao_arms[bi, :, :, qi : qi + 1, :] = _attend_full_stream_row(qi, record_ev=(qi == L_in - 1))

                    ao_flat = ao_arms.permute(0, 3, 1, 2, 4).contiguous().view(B_act, L_in, self.hq * self.d_head)
                    attn_out = F.linear(ao_flat * torch.sigmoid(gate.reshape(B_act, L_in, self.hq * self.d_head)), at["o_proj"])

                hyper_x = hyper_orig + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)
                x_mlp_in, hyper_orig2, inj_w2 = self.apply_hc(hyper_x, ld["mlp_hc"])
                mlp_out = self.run_moe_mlp(x_mlp_in, ld)
                hyper_x = hyper_orig2 + (mlp_out.unsqueeze(-2) * inj_w2.unsqueeze(-1)).flatten(-2)

            last_h = self.apply_hc(hyper_x[:, -1:, :], self.final_hc)
            logits_last = F.linear(last_h[:, 0, :], self.lm_head_w).float()
            if not logits_last.isfinite().all():
                raise FloatingPointError(f"Non-finite LM logits at decode step {step}")
            nxt_ids = logits_last.argmax(dim=-1)
            nxt_list = nxt_ids.cpu().tolist()

            nxt_full = [0] * A
            for bi, ai in enumerate(active):
                tid = int(nxt_list[bi])
                if tid in think_close_toks:
                    think_seen[ai] = True
                nxt_full[ai] = tid
                if tid in stop_ids:
                    ended[ai] = "eos"
                else:
                    gen_ids[ai].append(tid)

            suf_len += L_in
            if all(e is not None for e in ended):
                break
            cur_2d = torch.tensor(nxt_full, dtype=torch.long).view(A, 1)

            if progress_cb is not None and (step + 1) % 192 == 0 and (time.time() - last_prog_ts) >= 25.0:
                last_prog_ts = time.time()
                progress_cb(step + 1, cap, sum(e is None for e in ended))

        out: Dict[str, Dict[str, Any]] = {}
        for ai, (aname, _, _, _) in enumerate(arm_specs):
            g_i = gen_ids[ai]
            end_reason = ended[ai] or "limit"
            raw_txt = self.tokenizer.decode(g_i, skip_special_tokens=False)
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


def render_qwen4_open_think_prompt(tok: Tokenizer, row: Dict[str, Any], effort: str = "high") -> Tuple[List[int], List[int], List[List[int]]]:
    """Exact Qwen4 (`chat_template.jinja`) rendering (`Reasoning effort is set to {effort}.` + `<think>`)."""
    eff = "high" if effort == "medium" else effort
    left = f"<|im_start|>system\nReasoning effort is set to {eff}.<|im_end|>\n<|im_start|>user\n"
    right = "<|im_end|>\n<|im_start|>assistant\n<think>"

    q_str = row["question"].strip() + TASK_INSTRUCTIONS[row["kind"]]
    ctx = row["context"]

    left_ids = tok.encode(left, add_special_tokens=False).ids
    ctx_enc = tok.encode(ctx, add_special_tokens=False)
    ctx_ids = ctx_enc.ids
    ctx_offsets = ctx_enc.offsets
    sep_q_ids = tok.encode("\n\n" + q_str + right, add_special_tokens=False).ids

    # 49,152-token max prefix so 100% of `44.6K`-token `openai_graphwalks` & `38.8K` `docmath`/`lveval` fit with ZERO mid-graph truncation!
    max_ctx = 49152 - len(left_ids)
    was_truncated = False
    if len(ctx_ids) > max_ctx:
        was_truncated = True
        half = max_ctx // 2
        ctx_ids = ctx_ids[:half] + ctx_ids[-(max_ctx - half) :]

    raw_pref = left_ids + ctx_ids
    P_aligned = (len(raw_pref) // 64) * 64
    prefix_ids = raw_pref[:P_aligned]
    query_ids = raw_pref[P_aligned:] + sep_q_ids

    ev_spans = []
    char_spans = row.get("meta", {}).get("evidence_char_spans") or []
    if char_spans and len(ctx) > 0 and not was_truncated and ctx_offsets:
        hlen = len(left_ids)
        ends = [off[1] for off in ctx_offsets]
        starts = [off[0] for off in ctx_offsets]
        n_tok = len(ctx_offsets)
        for a, b in char_spans:
            a_c = max(0, int(a))
            b_c = max(a_c + 1, int(b))
            i0 = min(n_tok - 1, bisect.bisect_right(ends, a_c))
            i1 = max(i0 + 1, bisect.bisect_left(starts, b_c))
            t0 = min(P_aligned - 1, hlen + i0)
            t1 = min(P_aligned, max(t0 + 1, hlen + i1))
            ev_spans.append([t0, t1])

    return prefix_ids, query_ids, ev_spans


def build_ruler_24k_8hop_vt_rows(n_items: int = 30, target_tokens: int = 24576) -> List[Dict[str, Any]]:
    """Zero-parametric-memory `~24K` 8-hop variable tracking suite (`numeric` kind) with 18 distractor 5-hop chains (`99` variable assignments, exceeding GDN rank-128 state memorization!)."""
    prose_lines = []
    lv_p = HERE / "data" / "lveval_multihop.jsonl"
    if lv_p.exists():
        for i, line in enumerate(open(lv_p, encoding="utf-8")):
            if i >= 14:
                break
            obj = json.loads(line)
            prose_lines.extend([p.strip() for p in obj["context"].split("\n") if 80 < len(p.strip()) < 400])
    if not prose_lines:
        prose_lines = ["The distributed ledger records periodic state synchronization checkpoints across regional clusters."] * 400

    rows = []
    tags = ["ALPHA", "BETA", "GAMMA", "DELTA", "SIGMA", "OMEGA", "KAPPA", "THETA", "LAMBDA", "EPSILON"]
    for idx in range(n_items):
        rng = random.Random(20261225 + idx)
        used_names = set()

        def _fresh_chain(k_len: int) -> List[str]:
            out_v = []
            while len(out_v) < k_len:
                cand = f"REG_{rng.choice(tags)}_{rng.randint(100, 999)}"
                if cand not in used_names:
                    used_names.add(cand)
                    out_v.append(cand)
            return out_v

        var_names = _fresh_chain(9)
        secret_val = rng.randint(1000, 9999)

        stmts = [(0, f"[Audit Entry] Variable {var_names[0]} = {secret_val}.")]
        for hop in range(1, 9):
            stmts.append((hop, f"[Audit Entry] Variable {var_names[hop]} = {var_names[hop-1]}."))
        # 18 isomorphic `REG_*` distractor chains (`18 * 5 = 90` distractor assignments -> `99` total `REG_*` assignments!)
        for _ in range(18):
            dv = _fresh_chain(5)
            dval = rng.randint(1000, 9999)
            stmts.append((-1, f"[Audit Entry] Variable {dv[0]} = {dval}."))
            for h in range(1, 5):
                stmts.append((-1, f"[Audit Entry] Variable {dv[h]} = {dv[h-1]}."))

        rng.shuffle(stmts)
        chunks = []
        ev_char_spans = []
        cur_char = 0
        p_cursor = (idx * 53) % len(prose_lines)
        per_gap_chars = max(240, (target_tokens * 3 - 5500) // (len(stmts) + 1))
        for hop_tag, st in stmts:
            buf = []
            c_acc = 0
            while c_acc < per_gap_chars:
                pl = prose_lines[p_cursor % len(prose_lines)]
                p_cursor += 1
                buf.append(pl)
                c_acc += len(pl) + 1
            filler = "\n".join(buf) + "\n"
            chunks.append(filler)
            cur_char += len(filler)
            if hop_tag >= 0:
                ev_char_spans.append([cur_char, cur_char + len(st)])
            chunks.append(st + "\n")
            cur_char += len(st) + 1
        ctx_text = "".join(chunks)
        rows.append({
            "id": f"ruler_vt24k_8hop_{idx:03d}",
            "suite": "ruler_24k_8hop_vt",
            "kind": "numeric",
            "context": ctx_text,
            "question": f"Trace the chain of variable assignments in the audit archive above. What is the exact 4-digit integer value assigned to `{var_names[8]}`?",
            "answer": str(secret_val),
            "answers": [str(secret_val)],
            "probe": True,
            "meta": {"evidence_char_spans": ev_char_spans},
        })
    return rows


def build_multibench_work_queue(items_per_real_suite: int = 25, vt_items: int = 25, num_shards: int = 1) -> List[Dict[str, Any]]:
    """Builds a stratified, zero-truncation round-robin queue across 5 distinct `16K–45K` benchmarks:
      - Uses deterministic seeded sampling (`probe=True` items first) instead of extreme descending length sorting.
      - On `openai_graphwalks` (`44.5K` tokens), prioritizes `parents` + tractable `1..8 hop BFS` ahead of `13..20 hop`
        unbounded BFS items where even unpruned `Dense` exceeds 6,144 CoT tokens.
      - Strict 5-suite round-robin so every block of 5 items forms a balanced 5-benchmark snapshot."""
    per_suite: List[List[Dict[str, Any]]] = []
    for s_idx, s_name in enumerate(("longcode_repo_qa", "docmath_complong", "lveval_multihop", "openai_graphwalks")):
        p = HERE / "data" / f"{s_name}.jsonl"
        all_rows = [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]
        rng = random.Random(20261226 + s_idx * 97)
        if s_name == "openai_graphwalks":
            tract_probe = [r for r in all_rows if r.get("probe") and int(r.get("meta", {}).get("hops", 1)) <= 8]
            tract_rest = [r for r in all_rows if (not r.get("probe")) and int(r.get("meta", {}).get("hops", 1)) <= 8]
            deep_all = [r for r in all_rows if int(r.get("meta", {}).get("hops", 1)) > 8]
            rng.shuffle(tract_probe)
            rng.shuffle(tract_rest)
            rng.shuffle(deep_all)
            ordered = tract_probe + tract_rest + deep_all
        else:
            probe_rows = [r for r in all_rows if r.get("probe")]
            rest_rows = [r for r in all_rows if not r.get("probe")]
            rng.shuffle(probe_rows)
            rng.shuffle(rest_rows)
            ordered = probe_rows + rest_rows
        per_suite.append(ordered[:items_per_real_suite])

    per_suite.append(build_ruler_24k_8hop_vt_rows(n_items=vt_items, target_tokens=24576))

    if num_shards <= 1:
        rr: List[Dict[str, Any]] = []
        max_l = max(len(sl) for sl in per_suite)
        for pos in range(max_l):
            for sl in per_suite:
                if pos < len(sl):
                    rr.append(sl[pos])
        return rr

    # Split each suite evenly across shards (`sl[sh :: num_shards]` has matched descending context lengths!),
    # run strict 5-suite round-robin inside each shard, then interleave shard queues so `all_rows[sh :: num_shards]` is exact!
    shard_queues: List[List[Dict[str, Any]]] = [[] for _ in range(num_shards)]
    for sh in range(num_shards):
        sh_suites = [sl[sh::num_shards] for sl in per_suite]
        max_sh = max((len(x) for x in sh_suites), default=0)
        for pos in range(max_sh):
            for sub_sl in sh_suites:
                if pos < len(sub_sl):
                    shard_queues[sh].append(sub_sl[pos])

    interleaved: List[Dict[str, Any]] = []
    max_q = max((len(q) for q in shard_queues), default=0)
    for idx in range(max_q):
        for sh in range(num_shards):
            if idx < len(shard_queues[sh]):
                interleaved.append(shard_queues[sh][idx])
    return interleaved


def summarize_qwen4_records(records: List[Dict[str, Any]], shard_id: int, num_shards: int, total_target: int, t_start: float) -> Dict[str, Any]:
    arm_names = list(dict.fromkeys([a[0] for a in ALL_ARMS] + [a[0] for a in ROPE_ONLY_ARMS] + [a[0] for a in KEY_ONLY_ARMS] + [a[0] for a in WIENER2D_ONLY_ARMS] + [a[0] for a in FACTORY_3ARM_CSA_ARMS]))

    def _agg(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {}
        out: Dict[str, Any] = {"n": len(sub), "arms": {}, "paired": {}}
        for a in arm_names:
            sa = [r["arms"][a] for r in sub if a in r["arms"]]
            if not sa:
                continue
            closed_toks = [x["tokens"] for x in sa if x["think_closed"]]
            ev_vals = [x["evidence_recall_pct"] for x in sa if x.get("evidence_recall_pct") is not None]
            out["arms"][a] = {
                "score": round(float(np.mean([x["score"] for x in sa])), 2),
                "em_pct": round(float(np.mean([x["em"] for x in sa])), 2),
                "closed_pct": round(float(np.mean([100.0 * int(x["think_closed"]) for x in sa])), 2),
                "overthink_trapped_pct": round(float(np.mean([100.0 * int(x["overthink_trapped"]) for x in sa])), 2),
                "mean_tokens_all": round(float(np.mean([x["tokens"] for x in sa])), 1),
                "mean_tokens_closed": round(float(np.mean(closed_toks)), 1) if closed_toks else 0.0,
                "mean_doubt_count": round(float(np.mean([x["doubt_count"] for x in sa])), 2),
                "mean_rep8_loops": round(float(np.mean([x["rep8_loops"] for x in sa])), 2),
                "mean_prefix_recopy5": round(float(np.mean([x["prefix_recopy5"] for x in sa])), 2),
                "mean_evidence_recall_pct": round(float(np.mean(ev_vals)), 2) if ev_vals else None,
            }

        pairs = [
            ("bf16_2048", "bf16_raw_2048", "bf16_zerotrain_2048"),
            ("csa4to1_vs_raw_2048", "bf16_raw_2048", "bf16_csa4to1_zt_2048"),
            ("csa4to1_vs_zt_2048", "bf16_zerotrain_2048", "bf16_csa4to1_zt_2048"),
            ("bf16_512", "bf16_raw_512", "bf16_zerotrain_512"),
            ("int2_2048", "int2_raw_2048", "int2_zerotrain_2048"),
        ]
        for tag, ba, na in pairs:
            if ba not in out["arms"] or na not in out["arms"]:
                continue
            both_closed = [r for r in sub if r["arms"][ba]["think_closed"] and r["arms"][na]["think_closed"]]
            out["paired"][tag] = {
                "score": paired_bootstrap_ci([r["arms"][ba]["score"] for r in sub], [r["arms"][na]["score"] for r in sub]),
                "mcnemar_em_p": round(exact_mcnemar_pvalue([1 if r["arms"][ba]["em"] == 100 else 0 for r in sub], [1 if r["arms"][na]["em"] == 100 else 0 for r in sub]), 6),
                "wins_score": sum(1 for r in sub if r["arms"][na]["score"] > r["arms"][ba]["score"] + 1e-6),
                "losses_score": sum(1 for r in sub if r["arms"][na]["score"] < r["arms"][ba]["score"] - 1e-6),
                "tokens_all": paired_bootstrap_ci([float(r["arms"][ba]["tokens"]) for r in sub], [float(r["arms"][na]["tokens"]) for r in sub]),
                "tokens_both_closed": paired_bootstrap_ci(
                    [float(r["arms"][ba]["tokens"]) for r in both_closed],
                    [float(r["arms"][na]["tokens"]) for r in both_closed],
                ),
            }
        return out

    overall = _agg(records)
    suites = sorted(set(r["suite"] for r in records))
    by_suite = {s: _agg([r for r in records if r["suite"] == s]) for s in suites}

    flat_metrics: Dict[str, float] = {"completed": float(len(records))}
    for a, d in overall.get("arms", {}).items():
        flat_metrics[f"{a}_score"] = d["score"]
        flat_metrics[f"{a}_tokens"] = d["mean_tokens_all"]
        if d.get("mean_evidence_recall_pct") is not None:
            flat_metrics[f"{a}_ev_recall"] = d["mean_evidence_recall_pct"]

    return {
        "model": "Qwen4-35B-A3B (40L Native QSA + GDN + 256E MoE + PLE, 1-GPU Unquantized BF16, cap=8000)",
        "shard_id": shard_id,
        "num_shards": num_shards,
        "completed": len(records),
        "total_target": total_target,
        "elapsed_hours": round((time.time() - t_start) / 3600.0, 2),
        "overall": overall,
        "by_suite": by_suite,
        "flat_metrics": flat_metrics,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--cap", type=int, default=8000, help="Generous <think>+answer generation cap (default 8000)")
    ap.add_argument("--items-per-suite", type=int, default=25)
    ap.add_argument("--vt-items", type=int, default=25)
    ap.add_argument("--effort", type=str, default="high", choices=["low", "medium", "high", "xhigh"])
    ap.add_argument("--variant", type=str, default="factory_qsa_2048", choices=["factory_qsa_2048", "factory_3arm_csa_2048", "factory_csa_only_2048", "full", "rope_only", "key_only", "key_only_2arm", "wiener2d_only"])
    ap.add_argument("--target-ids-file", type=str, default="", help="Optional JSON list of target item IDs to evaluate")
    ap.add_argument("--out-dir", type=str, default="./outputs")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = NativeQwen4PipelineEngine(args.model_dir)
    n_real = 4 if args.quick else args.items_per_suite
    n_vt = 4 if args.quick else args.vt_items
    all_rows = build_multibench_work_queue(items_per_real_suite=n_real, vt_items=n_vt, num_shards=args.num_shards)
    if args.target_ids_file:
        t_ids = set(json.loads(Path(args.target_ids_file).read_text(encoding="utf-8")))
        all_rows = [r for r in all_rows if r["id"] in t_ids]
    my_rows = all_rows[args.shard_id :: args.num_shards]

    if args.variant == "factory_qsa_2048":
        active_arms = KEY_ONLY_2ARM_ARMS
        tag_pfx = "qwen4_35b_multibench_factory_qsa_2048_cap8000"
    elif args.variant == "factory_3arm_csa_2048":
        active_arms = FACTORY_3ARM_CSA_ARMS
        tag_pfx = "qwen4_35b_multibench_factory_3arm_csa_2048_cap8000"
    elif args.variant == "factory_csa_only_2048":
        active_arms = FACTORY_CSA_ONLY_ARMS
        tag_pfx = "qwen4_35b_multibench_factory_csa_only_2048_cap8000"
    elif args.variant == "wiener2d_only":
        active_arms = WIENER2D_ONLY_ARMS
        tag_pfx = "qwen4_35b_multibench_wiener2d_cap8000"
    elif args.variant == "key_only_2arm":
        active_arms = KEY_ONLY_2ARM_ARMS
        tag_pfx = "qwen4_35b_multibench_fullstream_ko2_cap8000"
    elif args.variant == "key_only":
        active_arms = KEY_ONLY_ARMS
        tag_pfx = "qwen4_35b_multibench_keyonly_cap8000"
    elif args.variant == "rope_only":
        active_arms = ROPE_ONLY_ARMS
        tag_pfx = "qwen4_35b_multibench_ropeonly_cap8000"
    else:
        active_arms = ALL_ARMS
        tag_pfx = "qwen4_35b_multibench_cap8000"
    shard_jsonl = out_dir / f"{tag_pfx}_shard{args.shard_id}of{args.num_shards}.jsonl"
    capped_jsonl = out_dir / f"capped_gen_ids_{tag_pfx}_shard{args.shard_id}of{args.num_shards}.jsonl"
    summary_json = out_dir / f"{tag_pfx}_shard{args.shard_id}of{args.num_shards}_summary.json"

    records: List[Dict[str, Any]] = []
    done_ids = set()
    if shard_jsonl.exists():
        for line in open(shard_jsonl, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                records.append(r)
                done_ids.add(r["id"])

    pending_rows = [r for r in my_rows if r["id"] not in done_ids]
    print(f"[Qwen4-H20 Worker s{args.shard_id}/{args.num_shards}] Queue={len(my_rows)} items across 5 benchmarks (cap={args.cap}, pending={len(pending_rows)}, full_ple_in_ram={engine.ple_full_table is not None})!", flush=True)
    update_rtp_progress(len(records), len(my_rows), t_start, "Qwen4 48L + PLE ready, starting 5-benchmark decode")

    PLE_CHUNK = 10
    for idx_p, row in enumerate(pending_rows):
        if engine.ple_full_table is None and idx_p % PLE_CHUNK == 0:
            t_w = time.time()
            warm_gids = set()
            for r_sub in pending_rows[idx_p : idx_p + PLE_CHUNK]:
                p_sub, q_sub, _ = render_qwen4_open_think_prompt(engine.tokenizer, r_sub, effort=args.effort)
                full_t = torch.tensor([p_sub + q_sub], dtype=torch.long)
                g_sub = compute_sequence_ngram_ids(full_t, engine.ple_spec)
                warm_gids.update(g_sub.reshape(-1).tolist())
            n_fetched = engine.warm_ple_global_ids(warm_gids)
            print(f"  [PLE Warmup items {idx_p+1}..{min(len(pending_rows), idx_p+PLE_CHUNK)}] {n_fetched} new 3-gram rows cached in {time.time()-t_w:.1f}s (total cached={len(engine.ple_id_to_slot)})", flush=True)

        t0 = time.time()
        prefix_ids, query_ids, ev_spans = render_qwen4_open_think_prompt(engine.tokenizer, row, effort=args.effort)

        def _intra_prog(cur_step: int, tot_cap: int, n_act: int) -> None:
            update_rtp_progress(
                len(records),
                len(my_rows),
                t_start,
                f"[{len(records)+1}/{len(my_rows)}] {row['id']} step {cur_step}/{tot_cap} ({n_act} active arms)",
            )

        if args.variant in ("factory_qsa_2048", "factory_3arm_csa_2048", "factory_csa_only_2048"):
            from factory_qsa_long_runner import run_factory_qsa_long_item

            full_prompt_ids = prefix_ids + query_ids
            update_rtp_progress(len(records), len(my_rows), t_start, f"[{len(records)+1}/{len(my_rows)}] factory-QSA prefilling {row['id']} (P={len(full_prompt_ids)})")
            raw_outs = run_factory_qsa_long_item(
                eng=engine,
                gdn_chunk_fn=gdn_chunk_prefill,
                l2norm_fn=l2norm,
                prompt_ids=full_prompt_ids,
                arm_specs=[(a[0], a[1], a[2]) for a in active_arms],
                cap=args.cap,
                ev_token_spans=ev_spans,
                progress_cb=_intra_prog,
            )
            t_pref = 0.0
        else:
            update_rtp_progress(len(records), len(my_rows), t_start, f"[{len(records)+1}/{len(my_rows)}] prefilling {row['id']} (P={len(prefix_ids)})")
            base_caches = engine.prefill_shared_prefix(prefix_ids)
            t_pref = time.time() - t0
            raw_outs = engine.decode_arms_batched(
                prefix_ids=prefix_ids,
                base_caches=base_caches,
                query_ids=query_ids,
                arm_specs=active_arms,
                cap=args.cap,
                ev_token_spans=ev_spans,
                progress_cb=_intra_prog,
            )
            del base_caches
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        rec: Dict[str, Any] = {
            "id": row["id"],
            "suite": row["suite"],
            "kind": row["kind"],
            "prefix_len": len(prefix_ids),
            "query_len": len(query_ids),
            "prefill_sec": round(t_pref, 2),
            "total_sec": round(time.time() - t0, 2),
            "answer_gold": str(row.get("answer", "")),
            "arms": {},
        }
        capped_bundle: Dict[str, List[int]] = {}
        for aname, _, _, _ in active_arms:
            ro = raw_outs[aname]
            if ro.get("gen_ids") is not None:
                capped_bundle[aname] = ro["gen_ids"]
            graded = grade_prediction(row, ro["raw_text"], ro["tokens"], ro["capped"], open_think=True)
            cot_part = ro["raw_text"].split("</think>")[0]
            rep8, rec5 = count_rep8_and_recopy5(cot_part, row["context"][:24000])
            rec["arms"][aname] = {
                **graded,
                "end_reason": ro["end_reason"],
                "evidence_recall_pct": ro["evidence_recall_pct"],
                "rep8_loops": rep8,
                "prefix_recopy5": rec5,
                "cot_tail": cot_part[-280:],
            }
        del raw_outs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if capped_bundle:
            with open(capped_jsonl, "a", encoding="utf-8") as fc:
                fc.write(json.dumps({"id": row["id"], "suite": row["suite"], "cap": args.cap, "capped_gen_ids": capped_bundle}, ensure_ascii=False) + "\n")
                fc.flush()

        records.append(rec)
        done_ids.add(row["id"])
        with open(shard_jsonl, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()

        sum_payload = summarize_qwen4_records(records, args.shard_id, args.num_shards, len(my_rows), t_start)
        summary_json.write_text(json.dumps(sum_payload, indent=2, ensure_ascii=False))
        update_rtp_progress(len(records), len(my_rows), t_start, f"{row['id']} ({row['suite']}) done")

        a = rec["arms"]
        if "bf16_raw_2048" not in a:
            arm_msg = " | ".join(f"{k}={v['score']:.0f}({v['tokens']}t)" for k, v in a.items())
            print(
                f"[Qwen4({args.variant}) s{args.shard_id}/{args.num_shards} | {len(records)}/{len(my_rows)} | {row['suite']}::{row['id']} | P={len(prefix_ids)} | {time.time()-t0:.1f}s] {arm_msg}",
                flush=True,
            )
            continue
        ev_str = ""
        if a["bf16_raw_2048"].get("evidence_recall_pct") is not None:
            csa_ev = f"/CSA:{a['bf16_csa4to1_zt_2048']['evidence_recall_pct']:.0f}%" if "bf16_csa4to1_zt_2048" in a and a["bf16_csa4to1_zt_2048"].get("evidence_recall_pct") is not None else ""
            ro_ev = f"/RO:{a['bf16_ropeonly_2048']['evidence_recall_pct']:.0f}%" if "bf16_ropeonly_2048" in a and a["bf16_ropeonly_2048"].get("evidence_recall_pct") is not None else ""
            ev_str = f" | Ev2048:{a['bf16_raw_2048']['evidence_recall_pct']:.0f}%->{a['bf16_zerotrain_2048']['evidence_recall_pct']:.0f}%{csa_ev}{ro_ev}"
        d_str = f"D={a['dense']['score']:.0f}({a['dense']['tokens']}t) | " if "dense" in a else ""
        csa_str = f" -> CSA2048:{a['bf16_csa4to1_zt_2048']['score']:.0f}({a['bf16_csa4to1_zt_2048']['tokens']}t)" if "bf16_csa4to1_zt_2048" in a else ""
        ro_str = f" | RO2048: {a['bf16_ropeonly_2048']['score']:.0f}({a['bf16_ropeonly_2048']['tokens']}t)" if "bf16_ropeonly_2048" in a else ""
        s512_str = f" | 512: {a['bf16_raw_512']['score']:.0f}({a['bf16_raw_512']['tokens']}t)->{a['bf16_zerotrain_512']['score']:.0f}({a['bf16_zerotrain_512']['tokens']}t)" if "bf16_raw_512" in a else ""
        i2_str = f" | INT2: {a['int2_raw_2048']['score']:.0f}({a['int2_raw_2048']['tokens']}t)->{a['int2_zerotrain_2048']['score']:.0f}({a['int2_zerotrain_2048']['tokens']}t)" if "int2_raw_2048" in a else ""
        print(
            f"[Qwen4({args.variant}) s{args.shard_id}/{args.num_shards} | {len(records)}/{len(my_rows)} | {row['suite']}::{row['id']} | P={len(prefix_ids)} | {time.time()-t0:.1f}s (pref={t_pref:.1f}s)] "
            f"{d_str}2048: {a['bf16_raw_2048']['score']:.0f}({a['bf16_raw_2048']['tokens']}t)->{a['bf16_zerotrain_2048']['score']:.0f}({a['bf16_zerotrain_2048']['tokens']}t){csa_str}{ro_str}{s512_str}{i2_str}{ev_str}",
            flush=True,
        )

    final_sum = summarize_qwen4_records(records, args.shard_id, args.num_shards, len(my_rows), t_start)
    summary_json.write_text(json.dumps(final_sum, indent=2, ensure_ascii=False))
    write_rtp_report(args.shard_id, args.num_shards, final_sum, f"outputs/{shard_jsonl.name}")
    print(f"=== [DONE] Qwen4 Multi-Bench shard {args.shard_id}/{args.num_shards}: {len(records)} items written ===", flush=True)


if __name__ == "__main__":
    main()

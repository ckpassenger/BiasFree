#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Zero-Download HTTP Byte-Range Parameter & Numerical Forensics Across 2025-2026 Frontier Models:
  1. deepseek-ai/DeepSeek-V3.2      (685B: Pure Non-Pooling FP8 DSA Lightning Indexer + LayerNorm w/ bias)
  2. deepseek-ai/DeepSeek-V4.1-Flash(763B: FP4 + RMSNorm DSA Indexer + Softmax-Gated Compressor)
  3. tencent/Hy4-flash              (220B: Hunyuan Gated 4-Token Compressed DSA Indexer + Intra-Group APE)
  4. zai-org/GLM-5.3-Flash          (321B: GLM 4-Token Softmax-Gated DSA Indexer + KDA Linear Attention)
  5. Qwen/Qwen4-35B-A3B             (35B-A3B: Qwen4 Mean4->RMSNorm->PartialRoPE QSA Indexer + 30L GDN + 256E Router)

Uses exact safetensors 8-byte header + HTTP Range slicing (<50 MB total network traffic!).
"""
from __future__ import annotations
import os

import concurrent.futures
import json
import math
import struct
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

OUT_DIR = Path(os.environ.get("BIASFREE_OUT_DIR", str(Path(__file__).resolve().parent)))
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "results_step1_frontier_weight_forensics.json"

HOSTS = ["https://hf-mirror.com", "https://huggingface.co"]
_HEADER_CACHE: dict[tuple[str, str], tuple[int, dict]] = {}
_INDEX_CACHE: dict[str, dict] = {}


def fetch_bytes(path: str, byte_range: tuple[int, int] | None = None, retries: int = 5) -> bytes:
    last_err = None
    for att in range(retries):
        host = HOSTS[att % len(HOSTS)]
        try:
            hdrs = {"User-Agent": "Mozilla/5.0"}
            if byte_range is not None:
                hdrs["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
            req = urllib.request.Request(f"{host}/{path}", headers=hdrs)
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read()
                if byte_range is not None and len(data) != (byte_range[1] - byte_range[0] + 1):
                    raise IOError(f"Short range read: {len(data)}")
                return data
        except Exception as e:
            last_err = e
            time.sleep(0.5 * (att + 1))
    raise RuntimeError(f"Failed fetching {path}: {last_err}")


def get_weight_map(repo: str) -> dict[str, str]:
    if repo not in _INDEX_CACHE:
        raw = fetch_bytes(f"{repo}/raw/main/model.safetensors.index.json")
        _INDEX_CACHE[repo] = json.loads(raw.decode("utf-8"))["weight_map"]
    return _INDEX_CACHE[repo]


def get_shard_header(repo: str, shard: str) -> tuple[int, dict]:
    key = (repo, shard)
    if key not in _HEADER_CACHE:
        b8 = fetch_bytes(f"{repo}/resolve/main/{shard}", (0, 7))
        hlen = struct.unpack("<Q", b8)[0]
        hb = fetch_bytes(f"{repo}/resolve/main/{shard}", (8, 8 + hlen - 1))
        _HEADER_CACHE[key] = (8 + hlen, json.loads(hb.decode("utf-8")))
    return _HEADER_CACHE[key]


DTYPE_MAP = {
    "F32": (torch.float32, 4),
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "F8_E4M3": (torch.float8_e4m3fn, 1),
    "U8": (torch.uint8, 1),
    "I8": (torch.int8, 1),
}


def fetch_tensor(repo: str, tensor_name: str) -> torch.Tensor:
    wmap = get_weight_map(repo)
    if tensor_name not in wmap:
        raise KeyError(f"{tensor_name} not in {repo}")
    shard = wmap[tensor_name]
    data_base, hdr = get_shard_header(repo, shard)
    meta = hdr[tensor_name]
    s_off, e_off = meta["data_offsets"]
    raw = fetch_bytes(f"{repo}/resolve/main/{shard}", (data_base + s_off, data_base + e_off - 1))
    dt_str = meta["dtype"]
    shape = meta["shape"]
    if dt_str in DTYPE_MAP:
        dt, _ = DTYPE_MAP[dt_str]
        t = torch.frombuffer(bytearray(raw), dtype=dt).reshape(shape)
        return t.float()
    raise ValueError(f"Unsupported dtype {dt_str} for {tensor_name}")


def dequant_fp8_block(w_fp8: torch.Tensor, s_inv: torch.Tensor, blk: int = 128) -> torch.Tensor:
    M, N = w_fp8.shape
    if s_inv.dtype == torch.uint8:
        # ue8m0 exponent format: 2^(exp - 127)
        scale = torch.pow(2.0, s_inv.float() - 127.0)
    else:
        scale = s_inv.float()
    # Expand block scales to match (M, N)
    bm = M // scale.shape[0]
    bn = N // scale.shape[1]
    scale_full = scale.repeat_interleave(bm, dim=0).repeat_interleave(bn, dim=1)
    return w_fp8 * scale_full[:M, :N]


def top1_sv_share(w: torch.Tensor) -> float:
    s = torch.linalg.svdvals(w.float())
    return float((s[0] ** 2) / (s.pow(2).sum() + 1e-12) * 100.0)


def router_nullspace_stats(w: torch.Tensor) -> dict:
    """Audit E x d bias-free Softmax router weight matrix W_r."""
    E, d = w.shape
    w_bar = w.mean(dim=0, keepdim=True)  # 1 x d
    null_energy = float((E * w_bar.pow(2).sum()) / (w.pow(2).sum() + 1e-12) * 100.0)
    w_perp = w - w_bar
    # Pairwise expert cosine before & after removing mean row
    wn_raw = torch.nn.functional.normalize(w, dim=-1)
    cos_raw = wn_raw @ wn_raw.T
    off_raw = float((cos_raw.sum() - E) / (E * (E - 1)))

    wn_perp = torch.nn.functional.normalize(w_perp, dim=-1)
    cos_perp = wn_perp @ wn_perp.T
    off_perp = float((cos_perp.sum() - E) / (E * (E - 1)))

    return {
        "E": E,
        "d": d,
        "isotropic_floor_pct": round(100.0 / E, 4),
        "nullspace_share_pct": round(null_energy, 2),
        "nullspace_over_floor_x": round(null_energy / (100.0 / E), 2),
        "top1_sv_raw_pct": round(top1_sv_share(w), 2),
        "top1_sv_perp_pct": round(top1_sv_share(w_perp), 2),
        "expert_cos_raw": round(off_raw, 5),
        "expert_cos_perp": round(off_perp, 5),
        "simplex_etf_bound": round(-1.0 / (E - 1), 5),
    }


def audit_deepseek_v32() -> dict:
    repo = "deepseek-ai/DeepSeek-V3.2"
    print(f"\n=== [1/5] Auditing {repo} ===", flush=True)
    layers = [0, 15, 30, 55]
    rows = []
    for li in layers:
        pfx = f"model.layers.{li}.self_attn.indexer"
        kb = fetch_tensor(repo, f"{pfx}.k_norm.bias")
        kw = fetch_tensor(repo, f"{pfx}.k_norm.weight")
        wp = fetch_tensor(repo, f"{pfx}.weights_proj.weight")
        wk_q = fetch_tensor(repo, f"{pfx}.wk.weight")
        wk_s = fetch_tensor(repo, f"{pfx}.wk.weight_scale_inv")
        wk = dequant_fp8_block(wk_q, wk_s)

        # Notice: LayerNorm zeros 1_d, then multiplies by kw and adds kb!
        # Check how much static offset kb injects relative to kw, and split nope vs rope!
        kb_rope_rms = float(kb[:64].pow(2).mean().sqrt())
        kb_nope_rms = float(kb[64:].pow(2).mean().sqrt())
        kw_rms = float(kw.pow(2).mean().sqrt())
        # Check weights_proj row cosine & sign symmetry
        wp_mean_cos = float(((torch.nn.functional.normalize(wp, dim=-1) @ torch.nn.functional.normalize(wp, dim=-1).T).sum() - wp.shape[0]) / (wp.shape[0] * (wp.shape[0] - 1)))

        row = {
            "layer": li,
            "k_norm_bias_rms": round(float(kb.pow(2).mean().sqrt()), 4),
            "k_norm_bias_max_abs": round(float(kb.abs().max()), 4),
            "k_norm_bias_rope_vs_nope_rms": [round(kb_rope_rms, 4), round(kb_nope_rms, 4)],
            "k_norm_weight_rms": round(kw_rms, 4),
            "bias_to_weight_rms_ratio": round(float(kb.pow(2).mean().sqrt()) / (kw_rms + 1e-8), 4),
            "wk_top1_sv_pct": round(top1_sv_share(wk), 2),
            "weights_proj_head_cos": round(wp_mean_cos, 4),
        }
        print(f"  L{li:02d}: {row}", flush=True)
        rows.append(row)
    return {"repo": repo, "indexer_layers": rows}


def audit_deepseek_v41() -> dict:
    repo = "deepseek-ai/DeepSeek-V4.1-Flash"
    print(f"\n=== [2/5] Auditing {repo} ===", flush=True)
    wmap = get_weight_map(repo)
    # KV source layers from config: [2, 8, 14, 20]
    layers = [2, 8, 14, 20]
    rows = []
    for li in layers:
        pfx = f"layers.{li}.attn"
        kn = fetch_tensor(repo, f"{pfx}.indexer.k_norm.weight")
        wk = fetch_tensor(repo, f"{pfx}.indexer.wk.weight")
        wp = fetch_tensor(repo, f"{pfx}.indexer.weights_proj.weight")
        sink = fetch_tensor(repo, f"{pfx}.attn_sink")
        has_bias = f"{pfx}.indexer.k_norm.bias" in wmap
        comp_ratio = 2 if f"{pfx}.compressor.wgate.weight" in wmap else 1
        row = {
            "layer": li,
            "compress_ratio": comp_ratio,
            "k_norm_has_bias": has_bias,
            "k_norm_rms": round(float(kn.pow(2).mean().sqrt()), 4),
            "k_norm_max_over_min": round(float(kn.abs().max() / (kn.abs().min() + 1e-6)), 2),
            "wk_top1_sv_pct": round(top1_sv_share(wk), 2),
            "weights_proj_head_cos": round(float(((torch.nn.functional.normalize(wp, dim=-1) @ torch.nn.functional.normalize(wp, dim=-1).T).sum() - wp.shape[0]) / (wp.shape[0] * (wp.shape[0] - 1))), 4),
            "learned_attn_sink_mean_max": [round(float(sink.mean()), 3), round(float(sink.max()), 3)],
        }
        if comp_ratio > 1:
            wg = fetch_tensor(repo, f"{pfx}.compressor.wgate.weight")
            row["compressor_wgate_top1_sv_pct"] = round(top1_sv_share(wg), 2)
        print(f"  L{li:02d}: {row}", flush=True)
        rows.append(row)
    return {"repo": repo, "indexer_layers": rows}


def audit_hy4_flash() -> dict:
    repo = "tencent/Hy4-flash"
    print(f"\n=== [3/5] Auditing {repo} ===", flush=True)
    wmap = get_weight_map(repo)
    dsa_layers = sorted({int(k.split(".")[2]) for k in wmap if ".compressed_indexer." in k and k.startswith("model.layers.")})
    print(f"  Found compressed_indexer at layers: {dsa_layers}", flush=True)
    pick = [dsa_layers[0], dsa_layers[len(dsa_layers)//2], dsa_layers[-1]] if len(dsa_layers) >= 3 else dsa_layers
    rows = []
    for li in pick:
        pfx = f"model.layers.{li}.self_attn.compressed_indexer"
        ape = fetch_tensor(repo, f"{pfx}.intra_group_ape")  # shape [4, 128] or similar
        tkn = fetch_tensor(repo, f"{pfx}.token_key_norm.weight")
        kn = fetch_tensor(repo, f"{pfx}.key_norm.weight")
        hw = fetch_tensor(repo, f"{pfx}.head_weight_projection.weight")
        sink = fetch_tensor(repo, f"model.layers.{li}.self_attn.learnable_sink_param")
        # Softmax of intra_group_ape alone (the static prior across the 4 intra-block positions!)
        ape_f = ape.reshape(4, -1)
        static_gate_prior = torch.softmax(ape_f, dim=0).mean(dim=-1).tolist()
        row = {
            "layer": li,
            "ape_shape": list(ape.shape),
            "static_intra_group_4slot_prior": [round(x, 4) for x in static_gate_prior],
            "token_key_norm_has_bias": f"{pfx}.token_key_norm.bias" in wmap,
            "post_pool_key_norm_has_bias": f"{pfx}.key_norm.bias" in wmap,
            "token_key_norm_max_over_median": round(float(tkn.abs().max() / (tkn.abs().median() + 1e-6)), 2),
            "post_pool_key_norm_max_over_median": round(float(kn.abs().max() / (kn.abs().median() + 1e-6)), 2),
            "head_weight_proj_cos": round(float(((torch.nn.functional.normalize(hw, dim=-1) @ torch.nn.functional.normalize(hw, dim=-1).T).sum() - hw.shape[0]) / (hw.shape[0] * (hw.shape[0] - 1))), 4),
            "learnable_sink_mean_max": [round(float(sink.mean()), 3), round(float(sink.max()), 3)],
        }
        print(f"  L{li:02d}: {row}", flush=True)
        rows.append(row)
    return {"repo": repo, "dsa_layers_all": dsa_layers, "audited_layers": rows}


def audit_glm53_flash() -> dict:
    repo = "zai-org/GLM-5.3-Flash"
    print(f"\n=== [4/5] Auditing {repo} ===", flush=True)
    # Full DSA layers: [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43]
    dsa_pick = [3, 19, 39]
    dsa_rows = []
    for li in dsa_pick:
        pfx = f"model.language_model.layers.{li}.self_attn.indexer"
        kb = fetch_tensor(repo, f"{pfx}.k_norm.bias")
        kw = fetch_tensor(repo, f"{pfx}.k_norm.weight")
        ape = fetch_tensor(repo, f"{pfx}.index_kpool_compress_ape")  # [4, 128]
        wp = fetch_tensor(repo, f"{pfx}.weights_proj.weight")
        prior_4slot = torch.softmax(ape, dim=0).mean(dim=-1).tolist()
        row = {
            "layer": li,
            "k_norm_bias_rms": round(float(kb.pow(2).mean().sqrt()), 4),
            "k_norm_weight_rms": round(float(kw.pow(2).mean().sqrt()), 4),
            "bias_to_weight_rms_ratio": round(float(kb.pow(2).mean().sqrt() / (kw.pow(2).mean().sqrt() + 1e-8)), 4),
            "static_kpool4_slot_prior": [round(x, 4) for x in prior_4slot],
            "weights_proj_head_cos": round(float(((torch.nn.functional.normalize(wp, dim=-1) @ torch.nn.functional.normalize(wp, dim=-1).T).sum() - wp.shape[0]) / (wp.shape[0] * (wp.shape[0] - 1))), 4),
        }
        print(f"  DSA L{li:02d}: {row}", flush=True)
        dsa_rows.append(row)

    # Also audit KDA Linear Attention short_conv (kernel=4) at layers [0, 18, 40]
    kda_rows = []
    for li in [0, 18, 40]:
        pfx = f"model.language_model.layers.{li}.self_attn"
        kc = fetch_tensor(repo, f"{pfx}.k_conv1d.weight").squeeze()  # [D, 4]
        qc = fetch_tensor(repo, f"{pfx}.q_conv1d.weight").squeeze()
        vc = fetch_tensor(repo, f"{pfx}.v_conv1d.weight").squeeze()
        # Taps ordered [t-3, t-2, t-1, t]: DC gain = |sum_tau w_tau| / ||w||_2
        row = {
            "layer": li,
            "k_conv_tap_rms_t3_to_t0": [round(float(kc[:, j].pow(2).mean().sqrt()), 4) for j in range(4)],
            "q_conv_tap_rms_t3_to_t0": [round(float(qc[:, j].pow(2).mean().sqrt()), 4) for j in range(4)],
            "v_conv_tap_rms_t3_to_t0": [round(float(vc[:, j].pow(2).mean().sqrt()), 4) for j in range(4)],
            "k_conv_dc_sum_mean_abs": round(float(kc.sum(dim=-1).abs().mean()), 4),
        }
        print(f"  KDA L{li:02d}: {row}", flush=True)
        kda_rows.append(row)
    return {"repo": repo, "dsa_indexer": dsa_rows, "kda_linear_attn": kda_rows}


def audit_qwen4_35b() -> dict:
    repo = "Qwen/Qwen4-35B-A3B"
    print(f"\n=== [5/5] Auditing {repo} (QSA Indexer + 30L GDN + 256E MoE Router + HyperConnection) ===", flush=True)
    wmap = get_weight_map(repo)
    qsa_layers = sorted({int(k.split(".")[3]) for k in wmap if ".self_attn.indexer." in k and k.startswith("model.language_model.layers.")})
    gdn_layers = sorted({int(k.split(".")[3]) for k in wmap if ".linear_attn." in k and k.startswith("model.language_model.layers.")})
    print(f"  QSA full_attn layers ({len(qsa_layers)}): {qsa_layers}", flush=True)
    print(f"  GDN linear_attn layers ({len(gdn_layers)}): {gdn_layers[:6]}..{gdn_layers[-3:]}", flush=True)

    # 1. QSA Indexer audit across early/mid/late full_attn layers
    qsa_rows = []
    for li in [qsa_layers[0], qsa_layers[len(qsa_layers)//2], qsa_layers[-1]]:
        pfx = f"model.language_model.layers.{li}.self_attn"
        qk_w = fetch_tensor(repo, f"{pfx}.indexer.index_qk_proj.weight")  # [(4+1)*128 = 640, 2048]
        qn = fetch_tensor(repo, f"{pfx}.indexer.q_layernorm.weight")     # [128]
        kn = fetch_tensor(repo, f"{pfx}.indexer.k_layernorm.weight")     # [128]
        wq, wk = qk_w[:512], qk_w[512:]
        # Cosine alignment between Q-head projection rows and single KV-head projection rows!
        # Remember QSA computes ReLU(q_h · k_bar) with NO learned head weights!
        # Let's check direct row-subspace alignment Tr(W_q_h W_k^T) on the 96 unrotated NoPE dims!
        wq_heads = wq.view(4, 128, -1)
        # Note partial_rotary_factor = 0.25 -> first 32 dims rotated, last 96 dims NoPE!
        nope_dot_per_head = []
        for h in range(4):
            # Expected inner product on isotropic x ~ N(0, I) before RMSNorm: Tr(W_q_h[32:]^T W_k[32:])
            c = float((wq_heads[h, 32:] * wk[32:]).sum())
            nope_dot_per_head.append(round(c, 3))
        row = {
            "layer": li,
            "q_norm_rope32_vs_nope96_rms": [round(float(qn[:32].pow(2).mean().sqrt()), 3), round(float(qn[32:].pow(2).mean().sqrt()), 3)],
            "k_norm_rope32_vs_nope96_rms": [round(float(kn[:32].pow(2).mean().sqrt()), 3), round(float(kn[32:].pow(2).mean().sqrt()), 3)],
            "k_norm_max_over_median": round(float(kn.abs().max() / (kn.abs().median() + 1e-6)), 2),
            "wk_top1_sv_pct": round(top1_sv_share(wk), 2),
            "wq_wk_nope96_trace_per_head": nope_dot_per_head,
        }
        print(f"  QSA L{li:02d}: {row}", flush=True)
        qsa_rows.append(row)

    # 2. GDN Linear Attention audit across early/mid/late layers
    gdn_rows = []
    for li in [0, 1, 2, 18, 38]:
        pfx = f"model.language_model.layers.{li}.linear_attn"
        conv = fetch_tensor(repo, f"{pfx}.conv1d.weight").squeeze()  # [conv_dim=8192, 4] (key=2048, q=2048, v=4096)
        # Split q, k, v conv weights (key_dim=2048, value_dim=4096 -> q=2048, k=2048, v=4096)
        qc, kc, vc = conv[:2048], conv[2048:4096], conv[4096:]
        # DC gain ratio: |sum_{tau=0..3} w_tau|^2 / (4 * sum_tau w_tau^2) (0.25 = white noise, 1.0 = pure 4-tok boxcar low-pass!)
        def dc_amp(c):
            return float(c.sum(dim=-1).pow(2).mean() / (c.pow(2).sum(dim=-1).mean() + 1e-12))
        row = {
            "layer": li,
            "q_conv_taps_rms": [round(float(qc[:, j].pow(2).mean().sqrt()), 4) for j in range(4)],
            "k_conv_taps_rms": [round(float(kc[:, j].pow(2).mean().sqrt()), 4) for j in range(4)],
            "v_conv_taps_rms": [round(float(vc[:, j].pow(2).mean().sqrt()), 4) for j in range(4)],
            "k_conv_dc_power_gain_vs_var": round(dc_amp(kc), 3),
            "v_conv_dc_power_gain_vs_var": round(dc_amp(vc), 3),
        }
        print(f"  GDN L{li:02d}: {row}", flush=True)
        gdn_rows.append(row)

    # 3. 256-Expert Bias-Free Softmax Router Nullspace Audit!
    router_rows = []
    for li in [0, 10, 20, 30, 39]:
        wr = fetch_tensor(repo, f"model.language_model.layers.{li}.mlp.gate.weight")
        st = router_nullspace_stats(wr)
        st["layer"] = li
        print(f"  MoE Router L{li:02d}: nullspace={st['nullspace_share_pct']}% (vs floor {st['isotropic_floor_pct']}%, {st['nullspace_over_floor_x']}x!) | cos {st['expert_cos_raw']} -> {st['expert_cos_perp']} (ETF={st['simplex_etf_bound']})", flush=True)
        router_rows.append(st)

    return {
        "repo": repo,
        "qsa_indexer": qsa_rows,
        "gdn_linear_attn": gdn_rows,
        "moe_256_router": router_rows,
    }


def main():
    t0 = time.time()
    res = {
        "deepseek_v32": audit_deepseek_v32(),
        "deepseek_v41_flash": audit_deepseek_v41(),
        "tencent_hy4_flash": audit_hy4_flash(),
        "zhipu_glm53_flash": audit_glm53_flash(),
        "qwen4_35b_a3b": audit_qwen4_35b(),
        "elapsed_sec": 0.0,
    }
    res["elapsed_sec"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(f"\n[DONE] Saved -> {OUT_JSON} in {res['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()

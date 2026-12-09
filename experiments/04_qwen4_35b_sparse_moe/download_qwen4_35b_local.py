#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Resumable multi-threaded downloader for local 40-layer Qwen4-35B-A3B evaluation.

Downloads:
  1. Official config, index, and unquantized BF16 `self_attn` (including `QSAIndexer`),
     `mlp.gate` (40 routers), `ple` non-table weights, and `norm` tensors from `Qwen/Qwen4-35B-A3B`.
  2. Core LM and 4-bit routed expert shards (`oq4e_shard3_nonple` + `model-00004..00007`) from
     `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (note: routed expert weights use 4-bit `oQ4e` affine packing).
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import struct
import time
import urllib.request
from pathlib import Path

import torch
from safetensors.torch import save_file

ROOT = Path(os.environ.get("BIASFREE_WORK_DIR", str(Path(__file__).resolve().parents[2])))
CACHE_DIR = ROOT / "hybrid_9page_experiments" / "qwen4_35b_local_cache"
HOSTS = ["https://huggingface.co", "https://hf-mirror.com"]

DTYPE_MAP = {
    "F32": torch.float32,
    "F64": torch.float64,
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "U32": torch.uint32,
    "I32": torch.int32,
    "I64": torch.int64,
    "U64": torch.int64,
    "U8": torch.uint8,
    "I8": torch.int8,
    "BOOL": torch.bool,
}


def fetch_range(repo: str, filename: str, start: int | None = None, end: int | None = None, retries: int = 8) -> bytes:
    last_err = None
    for att in range(retries):
        host = HOSTS[att % len(HOSTS)]
        try:
            hdrs = {"User-Agent": "Mozilla/5.0"}
            if start is not None and end is not None:
                hdrs["Range"] = f"bytes={start}-{end}"
            req = urllib.request.Request(f"{host}/{repo}/resolve/main/{filename}", headers=hdrs)
            with urllib.request.urlopen(req, timeout=35) as resp:
                data = resp.read()
                if start is not None and end is not None and len(data) != (end - start + 1):
                    raise IOError(f"Short read {len(data)} != {end - start + 1}")
                return data
        except Exception as e:
            last_err = e
            time.sleep(0.8 * ((att % 4) + 1))
    raise RuntimeError(f"Failed {repo}/{filename} [{start}-{end}]: {last_err}")


def get_remote_size_and_header(repo: str, filename: str) -> tuple[int, int, dict]:
    for host in HOSTS:
        try:
            req = urllib.request.Request(
                f"{host}/{repo}/resolve/main/{filename}",
                headers={"Range": "bytes=0-7", "User-Agent": "Mozilla/5.0"},
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                cr = resp.headers.get("Content-Range", "")
                tot = int(cr.split("/")[-1])
                hlen = struct.unpack("<Q", resp.read())[0]
            hb = fetch_range(repo, filename, 8, 8 + hlen - 1)
            return tot, 8 + hlen, json.loads(hb.decode("utf-8"))
        except Exception:
            continue
    raise RuntimeError(f"Cannot inspect header {repo}/{filename}")


def download_full_shard_parallel(repo: str, filename: str, dest: Path, n_workers: int = 16, chunk_mb: int = 8) -> None:
    tot, _, _ = get_remote_size_and_header(repo, filename)
    if dest.exists() and dest.stat().st_size == tot:
        print(f"[Skip] {filename} already complete ({tot/1e9:.2f} GB)", flush=True)
        return

    part = dest.with_suffix(".part")
    done_f = dest.with_suffix(".done.json")
    csz = chunk_mb * 1024 * 1024
    n_chunks = (tot + csz - 1) // csz

    done: set[int] = set()
    if part.exists() and part.stat().st_size == tot and done_f.exists():
        done = set(json.loads(done_f.read_text()))
    else:
        with open(part, "wb") as f:
            f.truncate(tot)
        done_f.write_text("[]")

    todo = [i for i in range(n_chunks) if i not in done]
    print(f"[Download] {filename}: {tot/1e9:.2f} GB ({len(todo)}/{n_chunks} chunks left)...", flush=True)
    t0 = time.time()
    fetched = 0

    def _job(idx: int) -> tuple[int, bytes]:
        s = idx * csz
        e = min(tot - 1, (idx + 1) * csz - 1)
        return idx, fetch_range(repo, filename, s, e)

    with open(part, "r+b") as f_out:
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = {ex.submit(_job, i): i for i in todo}
            for cnt, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                idx, buf = fut.result()
                f_out.seek(idx * csz)
                f_out.write(buf)
                done.add(idx)
                fetched += len(buf)
                if cnt % 40 == 0 or cnt == len(todo):
                    f_out.flush()
                    done_f.write_text(json.dumps(sorted(done)))
                    dt = max(1e-3, time.time() - t0)
                    print(
                        f"  [{filename}] {len(done)}/{n_chunks} ({len(done)*100.0/n_chunks:.1f}%) | {fetched/1e6/dt:.1f} MB/s",
                        flush=True,
                    )
    part.rename(dest)
    if done_f.exists():
        done_f.unlink()


def download_filtered_safetensors(repo: str, shards: list[str], keep_fn, dest: Path, label: str) -> None:
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"[Skip] {dest.name} already complete ({dest.stat().st_size/1e6:.1f} MB)", flush=True)
        return
    tasks = []
    for sh in shards:
        _, base, hdr = get_remote_size_and_header(repo, sh)
        for k, meta in hdr.items():
            if k != "__metadata__" and keep_fn(k):
                tasks.append((sh, k, base, meta))

    tensors: dict[str, torch.Tensor] = {}

    def _pull(item):
        sh, k, base, meta = item
        s_off, e_off = meta["data_offsets"]
        raw = fetch_range(repo, sh, base + s_off, base + e_off - 1)
        dt_s = meta["dtype"]
        dt = torch.int32 if dt_s == "U32" else DTYPE_MAP[dt_s]
        return k, torch.frombuffer(bytearray(raw), dtype=dt).reshape(meta["shape"]).clone()

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for k, t in ex.map(_pull, tasks):
            tensors[k] = t

    save_file(tensors, str(dest))
    print(f"[Saved] {dest.name} ({dest.stat().st_size/1e6:.1f} MB)", flush=True)


def prepare_text_tokenizer(cache_dir: Path) -> None:
    """Install Qwen4's published fast tokenizer for the text-only benchmark prompts."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    config_path = cache_dir / "tokenizer_config.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    if config.get("tokenizer_class") == "PreTrainedTokenizerFast" and (cache_dir / "tokenizer.json").is_file():
        return
    repo = "Qwen/Qwen4-35B-A3B"
    config = json.loads(fetch_range(repo, "tokenizer-compat/tokenizer_config.json"))
    # Transformers 4.x uses this name for the generic fast tokenizer backend.
    config["tokenizer_class"] = "PreTrainedTokenizerFast"
    for filename in ("tokenizer.json", "chat_template.jinja"):
        target = cache_dir / filename
        temporary = target.with_suffix(target.suffix + ".part")
        temporary.write_bytes(fetch_range(repo, f"tokenizer-compat/{filename}"))
        temporary.replace(target)
    temporary = config_path.with_suffix(".json.part")
    temporary.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    temporary.replace(config_path)


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    prepare_text_tokenizer(CACHE_DIR)
    for fn in ("config.json", "model.safetensors.index.json"):
        p = CACHE_DIR / f"official_{fn}"
        if not p.exists():
            p.write_bytes(fetch_range("Qwen/Qwen4-35B-A3B", fn, retries=2))
    for fn, out_fn in (("config.json", "oq4e_config.json"), ("model.safetensors.index.json", "oq4e_index.json")):
        p = CACHE_DIR / out_fn
        if not p.exists():
            p.write_bytes(fetch_range("mlx-community/Qwen4-35B-A3B-oQ4e-mtp", fn))

    off_idx = json.loads((CACHE_DIR / "official_model.safetensors.index.json").read_text())["weight_map"]
    want_off = lambda k: k.startswith("model.language_model.") and (
        ".self_attn." in k
        or ".mlp.gate." in k
        or (".ple." in k and "ngram_embedding" not in k)
        or k.endswith("norm.weight")
        or ".linear_attn.conv1d." in k
        or ".linear_attn.A_log" in k
        or ".linear_attn.dt_bias" in k
        or ".linear_attn.norm." in k
    )
    rel_off_shards = sorted(set(sh for k, sh in off_idx.items() if want_off(k)))
    download_filtered_safetensors(
        "Qwen/Qwen4-35B-A3B",
        rel_off_shards,
        want_off,
        CACHE_DIR / "official_bf16_attn_qsa_router_ple.safetensors",
        "Official BF16 QSA+Attn+Router",
    )
    for sh_num in range(1, 8):
        sh_name = f"model-0000{sh_num}-of-00007.safetensors"
        download_full_shard_parallel("mlx-community/Qwen4-35B-A3B-oQ4e-mtp", sh_name, CACHE_DIR / sh_name)


if __name__ == "__main__":
    main()

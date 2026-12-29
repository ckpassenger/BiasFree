#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RTP v3 Packager, 4-Shard Single-GPU H20 Submitter, Live Queue Dashboard, Downloader & Aggregator
for `Qwen4-35B-A3B` Short-to-Medium (`0K–8K`) Non-Regression & Math Reasoning Guardrail Suite (`N = 200`).
Never prints RTP_API_KEY_V3.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SUITE_DIR = Path(__file__).resolve().parent
BASE_URL = "http://21.196.188.177:8080/api/v1"
MANIFEST_PATH = SUITE_DIR / "submitted_guardrail_0k8k_manifest.json"


def get_batch_specs(num_shards: int = 4, cap: int = 12288) -> List[Tuple[str, str, str, str]]:
    return [
        (
            f"q4_gr_s{s}",
            f"qwen4_35b_factory_qsa_0k8k_2048_1gpu_s{s}of{num_shards}",
            f"bash run_guardrail.sh {s} {num_shards} {cap} high",
            f"Qwen4-35B-A3B 100% Factory-Aligned Prefill+Decode QSA 0K-8K (AIME24/25 + MATH500 + GSM8K + LB2K-8K) Shard {s}/{num_shards}",
        )
        for s in range(num_shards)
    ]


def read_api_key(name: str = "RTP_API_KEY_V3") -> str:
    if os.environ.get(name):
        return os.environ[name].strip()
    for p in (Path("/Users/passengerck/Documents/recformer/.env"), Path.home() / ".dsh" / ".env"):
        if p.exists():
            for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                m = re.match(r"^\s*(?:export\s+)?" + re.escape(name) + r"\s*=\s*(.+)$", line)
                if m:
                    v = m.group(1).strip().strip('"').strip("'").split(" #")[0].strip()
                    if v:
                        return v
    cred = Path.home() / ".dsh" / ".credentials.yaml"
    if cred.exists():
        in_refs = False
        for line in cred.read_text(encoding="utf-8", errors="ignore").splitlines():
            if re.match(r"^refs:\s*$", line):
                in_refs = True
                continue
            if in_refs and re.match(r"^\S", line):
                break
            if in_refs:
                m = re.match(r"^\s+" + re.escape(name) + r":\s*(.+)$", line)
                if m:
                    v = m.group(1).strip().strip('"').strip("'")
                    if v and not v.startswith("#"):
                        return v
    raise RuntimeError(f"Could not locate {name}")


def api_json(path: str, method: str = "GET", key: str = "") -> Any:
    req = urllib.request.Request(BASE_URL + path, headers={"X-API-Key": key}, method=method)
    with urllib.request.urlopen(req, timeout=60) as r:
        raw = r.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else None


def api_bytes(path: str, key: str) -> bytes:
    req = urllib.request.Request(BASE_URL + path, headers={"X-API-Key": key})
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.read()


def pack_tarball(out_tar: Path) -> Path:
    cmd = [
        "tar", "-czf", str(out_tar),
        "--exclude=__pycache__",
        "--exclude=*.pyc",
        "--exclude=*.tar.gz",
        "--exclude=outputs",
        "--exclude=.DS_Store",
        "--exclude=submitted_*.json",
        "-C", str(SUITE_DIR), ".",
    ]
    subprocess.run(cmd, check=True)
    sz = out_tar.stat().st_size
    assert sz < 256 * 1024 * 1024, f"Tarball exceeds 256 MiB: {sz / 1e6:.2f} MB"
    print(f"[Pack Guardrail 0K-8K Suite] {out_tar} ({sz / (1024*1024):.2f} MiB < 256 MiB limit)")
    return out_tar


def submit_job(
    name: str,
    command: str,
    gpu_count: int,
    key: str,
    tar_path: Optional[Path] = None,
    clone_from_job_id: Optional[str] = None,
    max_runtime_seconds: int = 43200,
) -> Dict[str, Any]:
    spec: Dict[str, Any] = {
        "name": name,
        "command": command,
        "gpu_count": gpu_count,
        "gpu_model": "H20",
        "capabilities": ["gpu"],
        "project": "biasfree-qwen4-35b-guardrail-0k8k",
        "priority": 100,
        "smoke": False,
        "max_runtime_seconds": max_runtime_seconds,
    }
    if clone_from_job_id:
        spec["clone_from_job_id"] = clone_from_job_id

    curl_cmd = [
        "curl", "-sS", "-w", "\n%{http_code}", "-X", "POST", f"{BASE_URL}/jobs",
        "-H", f"X-API-Key: {key}",
        "--form-string", f"spec={json.dumps(spec)}",
    ]
    if tar_path is not None and not clone_from_job_id:
        curl_cmd.extend(["-F", f"file=@{tar_path}"])

    res = subprocess.run(curl_cmd, check=True, capture_output=True, text=True)
    out_lines = res.stdout.strip().rsplit("\n", 1)
    body_txt = out_lines[0] if len(out_lines) == 2 else res.stdout
    code = out_lines[1] if len(out_lines) == 2 else "?"
    if code not in ("200", "201"):
        raise RuntimeError(f"Submit failed HTTP {code}: {body_txt[:500]}")
    return json.loads(body_txt)


def print_queue_dashboard(key: str) -> List[Dict[str, Any]]:
    ov = api_json("/overview", key=key)
    cl = ov.get("cluster", {})
    me = api_json("/auth/me", key=key)
    print(f"\n=== Cluster | Workers: {cl.get('online_workers')}/{cl.get('total_workers')} | GPUs Busy/Free: {cl.get('busy_gpus')}/{cl.get('free_gpus')} ===")
    print(f"=== User `{me.get('username')}` | Used/Quota: {me.get('used_gpus')}/{me.get('quota_gpus')} | Borrowed: {me.get('borrowed_gpus')} | Queued: {me.get('queued_jobs')} ===\n")

    statuses = []
    if MANIFEST_PATH.exists():
        m = json.loads(MANIFEST_PATH.read_text())
        for b in m.get("batches", []):
            j = api_json(f"/jobs/{b['id']}", key=key)
            cur = j.get("current_run") or {}
            sm = cur.get("summary_metrics") or {}
            prog = f" [{sm.get('step')}/{sm.get('total_steps')}: {sm.get('message', '')}]" if sm.get("total_steps") else ""
            note = ""
            if cur.get("worker_name"):
                note = f"{cur['worker_name'][-18:]} gpus={cur.get('gpu_indexes')} borrowed={cur.get('borrowed')}{prog}"
            elif j.get("pending_message"):
                note = str(j["pending_message"])[:65]
            print(f"{b['batch']:<9} | {b['id']:<18} | {str(j.get('status')):<10} | QPos={str(j.get('queue_position') or '-'):<4} | {str(j.get('pending_reason') or '-'):<16} | {note}")
            statuses.append(j)
    return statuses


def summarize_downloaded(out_dir: Path) -> None:
    from run_qwen4_guardrail_worker import summarize_guardrail_records
    by_id: Dict[str, dict] = {}
    for p in sorted(out_dir.glob("qwen4_35b_guardrail_0k8k_shard*.jsonl")):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                by_id[r["id"]] = r
    records = list(by_id.values())
    if not records:
        return
    summary = summarize_guardrail_records(records, 0, 1, 200, 0.0)
    (out_dir / "QWEN4_GUARDRAIL_0K8K_SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    md = [
        f"# `Qwen4-35B-A3B` 100% Factory-Aligned (`BF16 + B = 2048`, Prefill+Decode Dynamic QSA, 0-Hyperparam) `0K–8K` Report (`N = {len(records)}`)",
        "",
        "## 1. Per-Benchmark Breakdown (`Stock@2048` vs. `ZeroTrain@2048`)",
        "",
        "| Suite | N | Mean Prompt | ExactId@2048 | Stock@2048 | **ZeroTrain@2048** | Delta [95% CI] | Wins/Losses/Ties | Gen Tok (`Stock → ZT`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s, sb in sorted(summary["by_suite"].items()):
        a = sb["arms"]
        ps = sb["paired"]["bf16_2048"]
        md.append(
            f"| `{s}` | {sb['n']} | {sb['mean_prompt_len']:.0f} | {sb['bitwise_exact_2048_pct']:.1f}% | "
            f"{a['bf16_raw_2048']['score']:.2f} | **{a['bf16_zerotrain_2048']['score']:.2f}** | "
            f"`{ps['score']['delta']:+.2f}` `{ps['score']['ci95']}` | "
            f"`{ps['wins']}W/{ps['losses']}L/{ps['ties']}T` | "
            f"`{a['bf16_raw_2048']['mean_tokens']:.0f} → {a['bf16_zerotrain_2048']['mean_tokens']:.0f}` |"
        )
    ov = summary["overall"]
    ao = ov["arms"]
    po = ov["paired"]["bf16_2048"]
    md.append(
        f"| **ALL 6 SUITES** | **{ov['n']}** | **{ov['mean_prompt_len']:.0f}** | **{ov['bitwise_exact_2048_pct']:.1f}%** | "
        f"**{ao['bf16_raw_2048']['score']:.2f}** | **{ao['bf16_zerotrain_2048']['score']:.2f}** | "
        f"**`{po['score']['delta']:+.2f}` `{po['score']['ci95']}`** | "
        f"**`{po['wins']}W/{po['losses']}L/{po['ties']}T`** | "
        f"**`{ao['bf16_raw_2048']['mean_tokens']:.0f} → {ao['bf16_zerotrain_2048']['mean_tokens']:.0f}`** |"
    )

    md.extend([
        "",
        "## 2. Stratified by Total Sequence Length (`Prompt + Generated CoT`) under `B = 2048`",
        "",
        "| Total Sequence Length Bucket | N | Bitwise Identical (%) | Stock@2048 | **ZeroTrain@2048** | Delta [95% CI] | Mean Gen Tok (`Stock→ZT`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for bk, bb in sorted(summary["by_total_len_bucket"].items()):
        ab = bb["arms"]
        pb = bb["paired"]["bf16_2048"]["score"]
        md.append(
            f"| `{bk}` | {bb['n']} | {bb['bitwise_exact_2048_pct']:.1f}% | "
            f"{ab['bf16_raw_2048']['score']:.2f} | **{ab['bf16_zerotrain_2048']['score']:.2f}** | "
            f"`{pb['delta']:+.2f}` `{pb['ci95']}` | "
            f"`{ab['bf16_raw_2048']['mean_tokens']:.0f} → {ab['bf16_zerotrain_2048']['mean_tokens']:.0f}` |"
        )

    rep_p = out_dir / "QWEN4_GUARDRAIL_0K8K_REPORT.md"
    rep_p.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Aggregated] {rep_p} (N={len(records)})\n" + "\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["pack", "submit", "queue", "logs", "download", "cancel"])
    ap.add_argument("--shards", type=int, default=4)
    ap.add_argument("--cap", type=int, default=12288)
    ap.add_argument("--gpus", type=int, default=1)
    ap.add_argument("--max-runtime", type=int, default=43200)
    ap.add_argument("--batch", type=str, default="q4_gr_s0")
    args = ap.parse_args()

    key = read_api_key()
    specs = get_batch_specs(num_shards=args.shards, cap=args.cap)
    tar_p = Path("/tmp/qwen4_h20_guardrail_0k8k_suite.tar.gz")

    if args.action == "pack":
        pack_tarball(tar_p)
    elif args.action == "submit":
        subprocess.run(["chmod", "+x", str(SUITE_DIR / "run_guardrail.sh")], check=True)
        pack_tarball(tar_p)
        seed_jid: Optional[str] = None
        batches = []
        for bkey, name, cmd, desc in specs:
            if seed_jid is None:
                j = submit_job(name=name, command=cmd, gpu_count=args.gpus, key=key, tar_path=tar_p, max_runtime_seconds=args.max_runtime)
                seed_jid = j["id"]
            else:
                j = submit_job(name=name, command=cmd, gpu_count=args.gpus, key=key, clone_from_job_id=seed_jid, max_runtime_seconds=args.max_runtime)
            batches.append({"batch": bkey, "id": j["id"], "name": name, "desc": desc})
            print(f"[Submitted {bkey}] id={j['id']} status={j.get('status')} reason={j.get('pending_reason')}")
        MANIFEST_PATH.write_text(json.dumps({"batches": batches}, indent=2, ensure_ascii=False))
        print_queue_dashboard(key)
    elif args.action == "queue":
        print_queue_dashboard(key)
    elif args.action == "logs":
        m = json.loads(MANIFEST_PATH.read_text())
        for b in m.get("batches", []):
            if b["batch"] == args.batch:
                j = api_json(f"/jobs/{b['id']}", key=key)
                rid = (j.get("current_run") or {}).get("id")
                if not rid:
                    runs = api_json(f"/jobs/{b['id']}/runs", key=key)
                    rid = runs[0]["id"] if runs else None
                if rid:
                    txt = api_bytes(f"/jobs/{b['id']}/runs/{rid}/logs/download", key=key).decode("utf-8", errors="replace")
                    print(txt[-6000:])
    elif args.action == "download":
        out_dir = SUITE_DIR / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        m = json.loads(MANIFEST_PATH.read_text())
        for b in m.get("batches", []):
            jid = b["id"]
            j = api_json(f"/jobs/{jid}", key=key)
            st = j.get("status")
            print(f"[{b['batch']}] id={jid} status={st}")
            if st not in ("succeeded", "running"):
                continue
            try:
                out_tree = api_json(f"/jobs/{jid}/files/tree?path=outputs", key=key)
                items = out_tree.get("entries", []) if isinstance(out_tree, dict) else (out_tree or [])
                for ent in items:
                    fname = ent.get("name") or ent.get("path", "").split("/")[-1]
                    if fname.endswith((".json", ".jsonl", ".md")):
                        raw = api_bytes(f"/jobs/{jid}/files/download?path=outputs/{fname}", key=key)
                        (out_dir / fname).write_bytes(raw)
                        print(f"  -> Downloaded {fname} ({len(raw)/1e3:.1f} KB)")
            except Exception as e:
                print(f"  (files not ready yet for {jid}: {e})")
        summarize_downloaded(out_dir)
    elif args.action == "cancel":
        m = json.loads(MANIFEST_PATH.read_text())
        for b in m.get("batches", []):
            try:
                res = api_json(f"/jobs/{b['id']}/kill", method="POST", key=key)
                print(f"[Killed {b['batch']}] id={b['id']} -> {res}")
            except Exception as e:
                print(f"[Kill skipped {b['batch']}] {e}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Submitter, Queue Monitor & Downloader for:
  1. 4 Shards of Stacked Stage-1 (4->1 CSA) + Stage-2 (ZeroTrain) (`--mode csa_only`, `bf16_csa4to1_zt_2048`)
     across the full `N = 200` 100%-factory-aligned `0K–8K` suite (`q4_csa_s0..3`), paired 1-to-1 with `q4_gr_s0..3`.
  2. 2 Shards of 100%-Factory-Aligned Long-Context (`19K–81K`) 3-Arm Confirmation (`factory_3arm_csa_2048`:
     `Stock@2048` vs `Stage-2 ZeroTrain@2048` vs `Stacked CSA-4to1 + ZeroTrain@2048`) across all 9 long-context benchmarks
     (`59` stratified round-robin items: `32` across MultiBench `19K–45K` + `27` across Stock2048 Ultra-Long `36K–81K`).

Pinned to non-taiji H20 worker `cadc9c77-e1f9-496f-b249-68edae9eabc9` (`7f61340c4-launcher`) with `priority=10` (`< 54`)
so user's 4-GPU `pcvr_v6f_*` taiji training jobs are never preempted or delayed.
Never prints RTP_API_KEY_V3.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import submit_guardrail_h20 as base

ROOT_DIR = Path(__file__).resolve().parent.parent
GUARDRAIL_DIR = ROOT_DIR / "Qwen4_H20_ShortMed_Guardrail_Suite"
MULTIBENCH_DIR = ROOT_DIR / "Qwen4_H20_MultiBench_Suite"
STOCK2048_DIR = ROOT_DIR / "Qwen4_H20_Stock2048_LongSuite"
MANIFEST_CSA_LONG = GUARDRAIL_DIR / "submitted_csa4to1_and_factory_long_manifest.json"
NON_TAIJI_H20_WORKER_ID = "cadc9c77-e1f9-496f-b249-68edae9eabc9"


def pack_dir_tarball(src_dir: Path, out_tar: Path) -> Path:
    cmd = [
        "tar", "-czf", str(out_tar),
        "--exclude=__pycache__",
        "--exclude=*.pyc",
        "--exclude=*.tar.gz",
        "--exclude=outputs*",
        "--exclude=.DS_Store",
        "--exclude=submitted_*.json",
        "-C", str(src_dir), ".",
    ]
    subprocess.run(cmd, check=True)
    sz = out_tar.stat().st_size
    assert sz < 256 * 1024 * 1024, f"Tarball exceeds 256 MiB: {sz / 1e6:.2f} MB"
    print(f"[Packed] {src_dir.name} -> {out_tar} ({sz / (1024 * 1024):.2f} MiB)")
    return out_tar


def submit_pinned_h20_job(
    name: str,
    command: str,
    key: str,
    tar_path: Optional[Path] = None,
    clone_from_job_id: Optional[str] = None,
    priority: int = 10,
    target_worker_id: str = NON_TAIJI_H20_WORKER_ID,
) -> Dict[str, Any]:
    spec: Dict[str, Any] = {
        "name": name,
        "command": command,
        "gpu_count": 1,
        "gpu_model": "H20",
        "capabilities": ["gpu"],
        "target_worker_id": target_worker_id,
        "project": "biasfree-qwen4-35b-factory-csa4to1",
        "priority": priority,
        "smoke": False,
        "max_runtime_seconds": 43200,
    }
    if clone_from_job_id:
        spec["clone_from_job_id"] = clone_from_job_id

    curl_cmd = [
        "curl", "-sS", "-w", "\n%{http_code}", "-X", "POST", f"{base.BASE_URL}/jobs",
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


def print_status(key: str) -> List[Dict[str, Any]]:
    if not MANIFEST_CSA_LONG.exists():
        print("No CSA+Long manifest yet.")
        return []
    m = json.loads(MANIFEST_CSA_LONG.read_text(encoding="utf-8"))
    out = []
    print("\n=== Stacked CSA-4to1 (0K-8K) + Factory-Aligned 3-Arm Long-Context (19K-81K) Jobs ===")
    for b in m.get("batches", []):
        j = base.api_json(f"/jobs/{b['id']}", key=key)
        cur = j.get("current_run") or {}
        sm = cur.get("summary_metrics") or {}
        prog = f" [{sm.get('step')}/{sm.get('total_steps')}: {sm.get('message', '')}]" if sm.get("total_steps") else ""
        note = ""
        if cur.get("worker_name"):
            note = f"{cur['worker_name'][-18:]} gpus={cur.get('gpu_indexes')} borrowed={cur.get('borrowed')}{prog}"
        elif j.get("pending_message"):
            note = str(j["pending_message"])[:65]
        print(f"{b['batch']:<14} | {b['id']:<18} | {str(j.get('status')):<10} | QPos={str(j.get('queue_position') or '-'):<4} | {str(j.get('pending_reason') or '-'):<16} | {note}")
        out.append(j)
    return out


def download_all(key: str) -> None:
    if not MANIFEST_CSA_LONG.exists():
        return
    m = json.loads(MANIFEST_CSA_LONG.read_text(encoding="utf-8"))
    out_gr = GUARDRAIL_DIR / "outputs"
    out_mb = MULTIBENCH_DIR / "outputs_factory_3arm_csa"
    out_st = STOCK2048_DIR / "outputs_factory_3arm_csa"
    out_gr.mkdir(parents=True, exist_ok=True)
    out_mb.mkdir(parents=True, exist_ok=True)
    out_st.mkdir(parents=True, exist_ok=True)

    for b in m.get("batches", []):
        jid = b["id"]
        j = base.api_json(f"/jobs/{jid}", key=key)
        st = j.get("status")
        dest = out_gr if b["kind"].startswith("guardrail") else (out_mb if b["kind"] == "multibench_3arm" else out_st)
        print(f"[{b['batch']}] id={jid} status={st}")
        try:
            tree = base.api_json(f"/jobs/{jid}/files/tree?path=outputs", key=key)
            entries = tree.get("entries", tree) if isinstance(tree, dict) else tree
            for ent in (entries or []):
                fname = ent.get("name", "")
                if fname.endswith(".jsonl") or fname.endswith(".json"):
                    raw = base.api_bytes(f"/jobs/{jid}/files/download?path=outputs/{fname}", key=key)
                    (dest / fname).write_bytes(raw)
                    print(f"  -> Downloaded {fname} ({len(raw)/1024:.1f} KB) to {dest.name}/")
        except Exception as e:
            print(f"  (outputs not ready yet: {e})")

    # Build paired 3-way 0K-8K comparison (Stock@2048 vs ZeroTrain@2048 vs StackedCSA4to1+ZeroTrain@2048)
    raw_zt_by_id: Dict[str, dict] = {}
    for p in sorted(out_gr.glob("qwen4_35b_guardrail_0k8k_shard*.jsonl")):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                raw_zt_by_id[r["id"]] = r

    csa_by_id: Dict[str, dict] = {}
    for p in sorted(out_gr.glob("qwen4_35b_guardrail_csa4to1_only_shard*.jsonl")):
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                csa_by_id[r["id"]] = r

    merged = []
    for iid, r0 in raw_zt_by_id.items():
        if iid in csa_by_id and "bf16_csa4to1_zt_2048" in csa_by_id[iid].get("arms", {}):
            rc = json.loads(json.dumps(r0))
            rc["arms"]["bf16_csa4to1_zt_2048"] = csa_by_id[iid]["arms"]["bf16_csa4to1_zt_2048"]
            merged.append(rc)

    if merged:
        from run_qwen4_guardrail_worker import summarize_guardrail_records
        s3 = summarize_guardrail_records(merged, 0, 1, len(merged), 0.0)
        (out_gr / "QWEN4_GUARDRAIL_0K8K_3ARM_CSA_SUMMARY.json").write_text(json.dumps(s3, indent=2, ensure_ascii=False))
        print(f"\n=== Paired 3-Arm 0K-8K Summary (N_paired = {len(merged)}) ===")
        for sname, sb in sorted(s3["by_suite"].items()):
            a = sb["arms"]
            print(
                f"  {sname:<20} (N={sb['n']:2d}): Stock={a['bf16_raw_2048']['score']:6.2f} ({a['bf16_raw_2048']['mean_tokens']:.0f}t) "
                f"| Stage2_ZT={a['bf16_zerotrain_2048']['score']:6.2f} ({a['bf16_zerotrain_2048']['mean_tokens']:.0f}t) "
                f"| StackedCSA+ZT={a['bf16_csa4to1_zt_2048']['score']:6.2f} ({a['bf16_csa4to1_zt_2048']['mean_tokens']:.0f}t)"
            )
        ao = s3["overall"]["arms"]
        print(
            f"  {'ALL PAIRED':<20} (N={s3['overall']['n']:2d}): Stock={ao['bf16_raw_2048']['score']:6.2f} ({ao['bf16_raw_2048']['mean_tokens']:.0f}t) "
            f"| Stage2_ZT={ao['bf16_zerotrain_2048']['score']:6.2f} ({ao['bf16_zerotrain_2048']['mean_tokens']:.0f}t) "
            f"| StackedCSA+ZT={ao['bf16_csa4to1_zt_2048']['score']:6.2f} ({ao['bf16_csa4to1_zt_2048']['mean_tokens']:.0f}t)"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["submit", "queue", "download"])
    args = ap.parse_args()

    key = base.read_api_key()
    if args.action == "submit":
        for sh in (GUARDRAIL_DIR / "run_guardrail.sh", MULTIBENCH_DIR / "run_job.sh", STOCK2048_DIR / "run_stock2048.sh"):
            subprocess.run(["chmod", "+x", str(sh)], check=True)

        tar_gr = pack_dir_tarball(GUARDRAIL_DIR, Path("/tmp/qwen4_guardrail_csa4to1.tar.gz"))
        tar_mb = pack_dir_tarball(MULTIBENCH_DIR, Path("/tmp/qwen4_multibench_factory_3arm_csa.tar.gz"))
        tar_st = pack_dir_tarball(STOCK2048_DIR, Path("/tmp/qwen4_stock2048_factory_3arm_csa.tar.gz"))

        batches = []
        seed_gr: Optional[str] = None
        for s in range(4):
            cmd = f"bash run_guardrail.sh {s} 4 12288 high csa_only all"
            name = f"qwen4_35b_factory_csa4to1_0k8k_1gpu_s{s}of4"
            if seed_gr is None:
                j = submit_pinned_h20_job(name=name, command=cmd, key=key, tar_path=tar_gr, priority=10)
                seed_gr = j["id"]
            else:
                j = submit_pinned_h20_job(name=name, command=cmd, key=key, clone_from_job_id=seed_gr, priority=10)
            batches.append({"batch": f"q4_csa_s{s}", "kind": "guardrail_csa", "id": j["id"], "name": name})
            print(f"[Submitted q4_csa_s{s}] id={j['id']} status={j.get('status')} reason={j.get('pending_reason')}")

        j_rb = submit_pinned_h20_job(
            name="qwen4_35b_factory_3arm_csa_repobench2k8k_1gpu",
            command="bash run_guardrail.sh 0 1 12288 high 3arm_csa lb_repobench_2k8k",
            key=key,
            clone_from_job_id=seed_gr,
            priority=10,
        )
        batches.append({"batch": "q4_rb28_3arm", "kind": "guardrail_3arm_rb", "id": j_rb["id"], "name": j_rb["name"]})
        print(f"[Submitted q4_rb28_3arm] id={j_rb['id']} status={j_rb.get('status')} reason={j_rb.get('pending_reason')}")

        j_mb = submit_pinned_h20_job(
            name="qwen4_35b_factory_3arm_csa_multibench_19k45k_1gpu",
            command="bash run_job.sh 0 4 8000 high factory_3arm_csa_2048",
            key=key,
            tar_path=tar_mb,
            priority=10,
        )
        batches.append({"batch": "q4_mb_3arm", "kind": "multibench_3arm", "id": j_mb["id"], "name": j_mb["name"]})
        print(f"[Submitted q4_mb_3arm] id={j_mb['id']} status={j_mb.get('status')} reason={j_mb.get('pending_reason')}")

        j_st = submit_pinned_h20_job(
            name="qwen4_35b_factory_3arm_csa_stock2048_36k81k_1gpu",
            command="bash run_stock2048.sh 0 3 8000 high factory_3arm_csa_2048",
            key=key,
            tar_path=tar_st,
            priority=10,
        )
        batches.append({"batch": "q4_st_3arm", "kind": "stock2048_3arm", "id": j_st["id"], "name": j_st["name"]})
        print(f"[Submitted q4_st_3arm] id={j_st['id']} status={j_st.get('status')} reason={j_st.get('pending_reason')}")

        MANIFEST_CSA_LONG.write_text(json.dumps({"batches": batches}, indent=2, ensure_ascii=False))
        print_status(key)
    elif args.action == "queue":
        base.print_queue_dashboard(key)
        print_status(key)
    elif args.action == "download":
        download_all(key)


if __name__ == "__main__":
    main()

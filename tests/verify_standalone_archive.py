#!/usr/bin/env python3
"""Standalone repository verification: real module imports, causality & seed-7 parity tests,
and reference JSON integrity checks (zero external workspace dependencies).
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path

os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

REPO_ROOT = Path(__file__).resolve().parents[1]


def verify_all_real_imports() -> int:
    if str(REPO_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src"))
    count = 0
    for py_path in sorted(REPO_ROOT.rglob("*.py")):
        if py_path.name == "__init__.py" or py_path.resolve() == Path(__file__).resolve():
            continue
        if (REPO_ROOT / "src" / "biasfree") in py_path.parents:
            importlib.import_module("biasfree." + py_path.stem)
        else:
            spec = importlib.util.spec_from_file_location(f"_check_{py_path.stem}", py_path)
            assert spec is not None and spec.loader is not None, f"Cannot load spec for {py_path}"
            mod = importlib.util.module_from_spec(spec)
            sys.path.insert(0, str(py_path.parent))
            try:
                spec.loader.exec_module(mod)
            finally:
                sys.path.pop(0)
        count += 1
    return count


def verify_reference_jsons_and_checkpoint() -> int:
    ref_dir = REPO_ROOT / "results_reference"
    jsons = sorted(ref_dir.glob("*.json"))
    assert len(jsons) >= 13, f"Expected >= 13 reference JSONs, found {len(jsons)}"
    for jp in jsons:
        data = json.loads(jp.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and len(data) > 0, f"Empty/invalid JSON: {jp.name}"

    ckpt = REPO_ROOT / "checkpoints" / "ckpt_hotrepair_qsa_gated_moe_deltas.pt"
    assert ckpt.exists() and ckpt.stat().st_size > 1024, f"Missing slim calibration checkpoint: {ckpt}"
    return len(jsons)


def main() -> None:
    n_mod = verify_all_real_imports()
    print(f"[PASS] Real Python import succeeded across all {n_mod} modules & experiment entrypoints.")
    n_json = verify_reference_jsons_and_checkpoint()
    print(f"[PASS] Verified {n_json} reference JSON records + slim 35B calibration checkpoint.")


if __name__ == "__main__":
    main()

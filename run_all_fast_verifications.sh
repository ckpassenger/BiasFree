#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="${REPO_DIR}/src:${PYTHONPATH:-}"
export TRANSFORMERS_NO_TF=1
export USE_TF=0

echo "=== [1/2] Running unit, strict train-mode prefix causality & seed-7 regression tests ==="
python3 "${REPO_DIR}/tests/test_boundary_modules.py"

echo "=== [2/2] Running real Python import & reference artifact verification across all modules ==="
python3 "${REPO_DIR}/tests/verify_standalone_archive.py"

echo "=== [ALL FAST VERIFICATIONS PASSED] ==="

# Is Bias-Free Architecture Really Free? — Open-Source Library & Reproduction Suite

Official PyTorch implementation and standalone reproduction suite for **_Is Bias-Free Architecture Really Free?_**:
- **Core Boundary Calibration Library (`src/biasfree/`)**: Self-contained PyTorch modules implementing external interface calibrations (`Eqs. 6–9`) and strictly causal post-RMSNorm running centering (`RunningCenterRMSNorm`) without modifying pretrained backbone or expert weights.
- **Authoritative Unified Indexer (`UnbundledOverlapSparseIndexer`)**: Strictly prefix-causal stride-4 indexer (left-only padded 8-tap convex pooling + frozen training-corpus reference means with causal cumulative fallback; `0.0` future-token leakage at interior position `128`, `0.0` parity discrepancy vs. `UltraCompactGeometricQSA`, and `0/32` Top-1 / Top-8 mismatches across `bf16`, `fp4`, `int2` verified against `tests/fixtures/indexer_seed7_regression.pt`).
- **Slim 35B Interface Calibration Checkpoint (`checkpoints/ckpt_hotrepair_qsa_gated_moe_deltas.pt`, ~256 KB; SHA-256 `e91eacf8...b328`)**: Contains all calibrated QSA head-space scalars (`695` trainable scalars/layer + `1,065` frozen training-corpus reference-mean and tap-init buffer scalars; plus `577` trainable scalars/layer for the uncentered architecture control) and truncation-gated post-attention + router deltas (`273` trainable scalars/layer: `16` head scale deltas, `256` router biases, `1` gate threshold; `968` trainable scalars/layer combined) for 40-layer `Qwen4-35B-A3B`.
- **Two-Stage Calibration Provenance & Official Metrics (`results_reference/`)**: Complete Stage~1 (`train_ultracompact_geometric_qsa.py`, 20 passages = 16 train / 4 val, `100.1s`) and Stage~2 (`calibrate_and_verify_gated_moe.py`, 9 disjoint 3,840-token passages = 6 train / 3 val, `1362.0s` extraction + `67.2s` fit) provenance (`calibration_provenance.json`, raw logs in `results_reference/logs/`), alongside official SQuAD normalized Exact Match (`em_pct`) and token-level `F1` across all 35B QA evaluations.

> **Terminology & Simulation Scope**: Low-bit index modes (`fp4`, `int2`) implement Hadamard + UE8M0 **index fake quantization** (returning dequantized floating-point tensors to isolate numerical grid fidelity), and sparse KV percentages denote **visible prefix token budgets** (unmasked prefix tokens visible to attention; the local `Qwen4-35B-A3B` engine executes unquantized `BF16` attention/indexers/routers with `4-bit oQ4e` routed expert weights).

---

## Repository Structure

```text
BiasFree_OpenSource_Code/
├── checkpoints/
│   └── ckpt_hotrepair_qsa_gated_moe_deltas.pt                # Slim 35B calibration deltas (~256 KB)
├── src/biasfree/
│   ├── __init__.py
│   ├── boundary_calibration.py                               # Authoritative operators (Eqs. 6–9 & Causal EMA)
│   ├── data_and_metrics.py                                   # Offline multi-domain corpus loader & Gini helper
│   └── quantization.py                                       # Walsh-Hadamard + UE8M0 FP4 / INT2 fake quantizers
├── experiments/
│   ├── 01_internal_offset_and_context/
│   │   ├── exp1_synthetic_zero_prior_and_module_knockout.py  # Sec. 2.1, Table 1 & App. Table 4 (SwiGLU Gate vs Up + 3 controls)
│   │   ├── exp2_scaling_audit_and_olmoe_7b_context_surgery.py# Sec. 2.2–2.3, App. Tables 5 & 7 (B=1 & causal prefix surgery)
│   │   └── exp3_pretraining_offset_emergence.py              # Sec. 1 emergence dynamics
│   ├── 02_passage_retrieval_beir/
│   │   └── run_beir_zero_train_retrieval.py                  # Sec. 3.1 & 4.1, Table 2 & App. Table 10 (Disjoint 2x2 + OOD + BM25/PCA)
│   ├── 03_frontier_weight_forensics/
│   │   └── audit_frontier_sparse_and_moe.py                  # Sec. 3.1–3.2 & App. Table 6 (HTTP byte-range Safetensors audit)
│   ├── 04_qwen4_35b_sparse_moe/
│   │   ├── download_qwen4_35b_local.py                       # Downloads/prepares local Qwen4-35B-A3B cache & oQ4e shards
│   │   ├── qwen4_local_engine.py                             # 40-layer Qwen4-35B-A3B local inference engine
│   │   ├── qwen4_eval_helpers.py                             # Chunked 8K prefill & free CoT decode helpers
│   │   ├── build_hard_large_n_benchmarks.py                  # Disjoint calibration corpus, paired bootstrap & exact McNemar
│   │   ├── train_ultracompact_geometric_qsa.py               # Sec. 4.1 (Eq. 7) QSA calibration (subclasses UnbundledOverlapSparseIndexer)
│   │   ├── calibrate_joint_qsa_and_moe_4k.py                 # Joint self-supervised 4K calibration
│   │   ├── calibrate_and_verify_gated_moe.py                 # Sec. 4.1 (Eq. 8) & App. Table 11 truncation-gated calibration
│   │   ├── run_qwen4_clean_2x2_and_locked_mask.py            # Unified 35B 2x2 factorial, 24-item locked-mask & 4-prefix RULER VT-8
│   │   ├── eval_ruler_multihop_tracking.py                   # Multi-step variable & state tracking
│   │   ├── eval_long_context_and_badcases.py                 # 4.6K multi-suite evaluation & HTML_126 case trace
│   │   ├── eval_public_qa_and_lowbit.py                      # Public MuSiQue / HotpotQA / SWDE / FDA evaluation
│   │   └── eval_general_mmlu_humaneval.py                    # MMLU-Pro subset & HumanEval teacher-forced NLL/Acc
│   ├── 05_adaptation_and_pretraining/
│   │   ├── run_continual_router_adaptation.py                # Sec. 5.1 (Eq. 9) standardized 30-step router adaptation
│   │   ├── run_from_scratch_norm_5way.py                     # Sec. 5.1 deduplicated causal-EMA factorial + leak-free mask control
│   │   └── run_from_scratch_csa_moe_2x2.py                   # Toy trajectory & Adam update alignment verification
│   └── 06_extended_interfaces/
│       └── run_posthoc_kv_and_early_exit.py                  # Sec. 5.2 & App. Tables 8–9a (Centered Page KV & Early-Exit)
├── results_reference/                                        # Complete JSON outputs backing all paper tables & paired tests
├── tests/
│   ├── fixtures/indexer_seed7_regression.pt                  # Seed-7 golden scores & Top-1/Top-8 across bf16/fp4/int2
│   ├── test_boundary_modules.py                              # Unit, train-mode prefix causality & seed-7 regression tests
│   └── verify_standalone_archive.py                          # Real Python import check across all modules + clean-archive audit
├── requirements.txt
└── run_all_fast_verifications.sh
```

---

## Quick Verification (Zero External Downloads, `<10s` on CPU)

```bash
pip install -r requirements.txt

# Runs all unit tests, .train() prefix-causality checks, seed-7 3-bitwidth regression tests,
# and real Python import verification across all 28 modules & experiment scripts:
bash run_all_fast_verifications.sh
```

---

## Models, Tokenizers, Datasets & Cache Preparation

Set `BIASFREE_WORK_DIR` to a directory containing `hybrid_9page_experiments/` (defaults to the repository root or its parent directory):

1. **Pretrained Backbones (`410M`–`7B`)**:
   - `EleutherAI/pythia-70m`, `EleutherAI/pythia-410m`, `EleutherAI/pythia-1.4b`
   - `ibm-granite/granite-3.1-1b-a400m-instruct` (cached under `hybrid_9page_experiments/moe_dc_study/granite_3_1_1b_a400m`; also provides the offline BPE tokenizer for `run_from_scratch_norm_5way.py`)
   - `Qwen/Qwen2.5-1.5B`, `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen3-1.7B`
   - `allenai/OLMoE-1B-7B-0924`
2. **40-Layer `Qwen4-35B-A3B` Local Cache & Tokenizer**:
   - Prepare local shards via `python3 experiments/04_qwen4_35b_sparse_moe/download_qwen4_35b_local.py` (downloads BF16 dense/attention/indexer/router weights from `Qwen/Qwen4-35B-A3B`, all 7 packed `oQ4e` expert shards `model-00001..00007-of-00007.safetensors` from `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`, and Qwen4’s official fast-tokenizer compatibility files for text-only prompts into `hybrid_9page_experiments/qwen4_35b_local_cache/`).
   - Pre-calibrated interface deltas are already bundled in `checkpoints/ckpt_hotrepair_qsa_gated_moe_deltas.pt` with exact provenance in `results_reference/calibration_provenance.json`.
3. **Public Benchmark Caches (`hybrid_9page_experiments/public_benchmarks_cache/`)**:
   - BEIR corpora are read from `hybrid_9page_experiments/norm_theory_local_suite/beir_nfcorpus/` and `hybrid_9page_experiments/norm_theory_local_suite/beir_scifact/`.
   - Parquet benchmarks (`squad.parquet`, `hotpot.parquet`, `musique.parquet`, `swde.parquet`, `fda.parquet`, `mmlu_pro.parquet`, `humaneval.parquet`, `math500.parquet`) cached from official HuggingFace datasets (`rajpurkar/squad`, `hotpotqa/hotpot_qa`, `dgslibisey/MuSiQue`, `hazyresearch/evaporate`, `TIGER-Lab/MMLU-Pro`, `openai/openai_humaneval`, `HuggingFaceH4/MATH-500`).

---

## Reproducing Every Experimental Suite

```bash
export TRANSFORMERS_NO_TF=1 USE_TF=0

# 1. Frontier Safetensors forensics (HTTP byte-range reads, <50 MB traffic)
python3 experiments/03_frontier_weight_forensics/audit_frontier_sparse_and_moe.py

# 2. Internal module-isolated knockouts + 3 causal controls & B=1 7B OLMoE surgery
python3 experiments/01_internal_offset_and_context/exp1_synthetic_zero_prior_and_module_knockout.py
python3 experiments/01_internal_offset_and_context/exp2_scaling_audit_and_olmoe_7b_context_surgery.py

# 3. Disjoint BEIR 2x2 factorial, external SQuAD OOD transfer, BM25 & PCA whitening
python3 experiments/02_passage_retrieval_beir/run_beir_zero_train_retrieval.py

# 4. Standardized 30-step router adaptation & deduplicated causal-EMA pretraining
python3 experiments/05_adaptation_and_pretraining/run_continual_router_adaptation.py
python3 experiments/05_adaptation_and_pretraining/run_from_scratch_csa_moe_2x2.py
python3 experiments/05_adaptation_and_pretraining/run_from_scratch_norm_5way.py

# 5. Unified 35B 2x2 factorial, fixed 24-item locked-mask dissection & 4-prefix RULER VT-8
python3 experiments/04_qwen4_35b_sparse_moe/run_qwen4_clean_2x2_and_locked_mask.py
```

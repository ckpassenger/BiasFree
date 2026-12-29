# Is Bias-Free Architecture Really Free? — Official Code, Weight Audits & ZeroTrain Suite

[![arXiv](https://img.shields.io/badge/arXiv-2612.14224-b31b1b.svg)](https://arxiv.org/abs/2612.14224)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official PyTorch implementation, three-level Safetensors structural audits, directional counterfactuals, and 205-item native 40-layer `Qwen4-35B-A3B` evaluation suite for **_Is Bias-Free Architecture Really Free?_** ([arXiv:2612.14224](https://arxiv.org/abs/2612.14224)).

---

## Highlights & Core Modules

Modern Transformers omit additive bias parameters (`bias=False`) and cross-token centering, yet retain a shared cross-token activation mean $x_t = \mu + \delta x_t$ with a sharp **functional duality**: classical single-bank Softmax cancels key means while passing value means to calibrate feed-forward gates, and frozen sparse selectors co-adapt to unrotated (`NoPE`) and low-frequency mean priors to anchor structural context. Newer computational interfaces, however, turn other components of this shared mean into failure modes—inducing distance-periodic blind zones and step-by-step evidence flickering inside rotary Top-$B$ selectors, while exposing virtual attention sinks, dual-bank Softmax, `QK-Norm`, low-bit linear states, and steep routing or memory gates to common-mode drift.

- **Parameter-Free Closed-Form `ZeroTrain` Projections (`src/biasfree/zerotrain.py`)**:
  - `ZeroTrainRotaryKeyProjector` & `FullStreamZeroTrainQSAIndexer` (**Eqs. 6–7**, default selector operator): Attenuates multi-cycle rotary key-mean waves via the zero-hyperparameter discrete Dirichlet mask $w_m^*(N_{\mathrm{cand}})$ while leaving query probes and unrotated (`NoPE`) structural anchors untouched—**zero learned parameters, zero query-time overhead, and zero historical KV re-encoding**.
  - `StackedCSA4to1ZeroTrainQSAIndexer`: Two-stage zero-hyperparameter `4->1` CSA/QSA compression + rotary wave repair combining dense-anchored empirical Jensen `4->1` lost-variance restoration ($\Delta\sigma_{4\to 1}^2 = \mathbb{E}[\mathrm{ms}(u_{4g+r}) - \mathrm{ms}(\bar{u}_g)] \ge 0$ inside `k_layernorm`'s denominator, eliminating `4:1` DC cone inflation and low-variance indentation-filler blocks with zero phase perturbation) ahead of **Eqs. 6–7**.
  - `score_space_trend_projection` (**Eq. 8**): Post-scoring linear-trend projection $s' = s - (I - P_X)f$.
  - `SubspaceRouterProjector` (**Eq. 5**) & `AnchorLockedEntrance` (**Eq. 9**): Nullspace-preserving router drift cancellation $\tilde{x}_t = x_t - A^\dagger A\Delta\mu_t$ and side-branch anchor mean/variance locking.
  - `SinkAndDualBankEqualizer`: Scalar key-to-sink readout restoration and dual-bank local/distant Softmax offset equalization (**Eq. 4**).
- **Three-Level Frontier Audit & Counterfactual Suite (`experiments/03_frontier_weight_forensics/`)**:
  - **Level 1 (Weight-Only Audits)**: Direct Safetensors audits across 8 checkpoints from 5 frontier families (`Qwen3.8-2.4T`, `Qwen4-Exp`, `Qwen4-35B`, `HY4-78L`, `HY4-Flash`, `DeepSeek-V4.1-Flash`, `GLM-5.4`, `Kimi-K3.1-Pro`) measuring $\mathcal{S}_{\mathrm{router}} = \sigma_{\max}(P W_r)$, explicit pre-`RoPE` bias kernels, `Conv1d` DC gain $|H(0)|$, virtual-sink logits, and stream-controller singular spectra.
  - **Level 2 (Isolated Real-Weight Counterfactuals)**: Four-direction normalized-drift sweeps ($\rho = \|\Delta\mu\|_2 / \mathrm{RMS}(\delta x)$ along `Dominant`, `Orthogonal`, `Random`, and `Empirical` axes), 4-bit `GDN`/`KDA` linear-state streaming, virtual-sink/dual-bank phase diagrams, and `Engram`/`PLE`/`mHC`/`iHC`/`AttnRes` gate evaluations.
- **Native 40-Layer `BF16` `Qwen4-35B-A3B` 100%-Factory-Aligned End-to-End Suite (`experiments/07_qwen4_35b_zerotrain_205_e2e/`, `N = 405` items across 15 benchmarks from `0K` to `81K`)**:
  - Evaluates unmodified official `Qwen4-35B-A3B` (`BF16`, `mamba_ssm_dtype=FP32`, `indexer_budget=2048`, `indexer_compress_ratio=4`, dynamic Prefill+Decode QSA for `pos >= 2048`, zero artificial `force_close_at`, zero hyperparameters) across **6 short/medium & reasoning benchmarks (`0K–8K`, `N = 200`)** and **9 long/ultra-long benchmarks (`19K–81K`, `N = 205`)**:
    - **Short-Sequence Guardrail (`T_cur <= 2,048`, `N = 92`)**: **`100.0%` bitwise token-identical** to stock `Qwen4-35B` (`92.39% -> 92.39% -> 92.39%`, zero QSA activation, zero regression).
    - **`0K–8K` Reasoning & Medium-Context Suite (`N = 200`: `AIME 24/25`, `MATH-500 Hard`, `GSM8K`, `2WikiMQA 2K–8K`, `Qasper 2K–8K`, `RepoBench 2K–8K`)**: Stacked `Jensen-CSA + ZeroTrain@2048` lifts overall score `78.06% -> 79.11% (+1.05)` while reducing mean generation length `2,358 -> 2,151` tok (`-8.8%`; `AIME 24/25`: `78.33% -> 80.00%`, `MATH-500 Hard`: `87.50% -> 90.00%`, and `T_cur > 4,096` long-CoT regime: `56.75% -> 60.50% [+3.75]`).
    - **`19K–81K` Long & Ultra-Long Suite (`N = 205` across 9 benchmarks; `36K–81K` Ultra-Long `N = 80`)**: Under 100%-factory Prefill+Decode dynamic QSA, pure rotary-key `ZeroTrain@2048` (**Eqs. 6–7**) lifts combined `19K–81K` score `72.40% -> 73.33% (+0.93)` while cutting generation length (`19K–45K`: `1,231 -> 1,165` tok; `36K–81K`: `1,544 -> 1,414` tok, `-8.4%`), and on `36K–81K` ultra-long tasks (`RULER-80K`, `MuSiQue-64K`, `LongBench-v2 64K`, `RepoBench-P Long`) `ZeroTrain@2048` and `Stacked Jensen-CSA + ZeroTrain@2048` improve accuracy from `70.17%` (EM `62.50%`) to **`72.89% (+2.72)`** and **`73.31% (+3.14, EM 66.25% [+3.75])`** (`MuSiQue-64K`: `53.61% -> 62.84% / 63.34% [+9.73]`; `RepoBench-P Long`: `57.08% -> 58.73% / 59.90% [+2.83]`).
    - **Grand Total (`0K–81K`, `N = 405` across all 15 benchmarks)**: Both parameter-free operators outperform stock `Qwen4-35B@2048` overall (`75.20% -> 75.47%` for `Stage-2 ZeroTrain` with `-6.4%` fewer tokens; `75.33%` for `Stacked Jensen-CSA + ZeroTrain` with `-3.7%` fewer tokens; see `results_reference/qwen4_all_15bench_n405_factory_3arm_master_summary.json`).
- **Calibrated Boundary Operators & Pretraining Controls (`src/biasfree/boundary_calibration.py`, `experiments/01–06`)**:
  - Module-isolated mean knockouts (including Value-channel bias transmission), BEIR centered passage pooling, Quest page-KV routing, cross-layer speculative alignment, and `RunningCenterRMSNorm` pretraining controls.

---

## Repository Structure

```text
BiasFree/
├── src/biasfree/
│   ├── __init__.py
│   ├── zerotrain.py                                          # Parameter-free closed-form ZeroTrain projections (Eqs. 5–9)
│   ├── boundary_calibration.py                               # Calibrated boundary & causal-EMA pretraining modules
│   ├── data_and_metrics.py                                   # Multi-domain corpus loader & evaluation metrics
│   └── quantization.py                                       # Walsh-Hadamard + UE8M0 FP4 / INT2 quantizers
├── experiments/
│   ├── 01_internal_offset_and_context/                       # Module-isolated mean knockouts (Table 5) & OLMoE-7B surgery
│   ├── 02_passage_retrieval_beir/                            # Zero-training BEIR passage pooling recovery (Table 6)
│   ├── 03_frontier_weight_forensics/
│   │   ├── audit_frontier_sparse_and_moe.py                  # HTTP byte-range Safetensors structural forensics
│   │   └── build_verified_3level_revision_data.py            # Complete Level 1–3 audits, 4-direction rho curves & Table 2
│   ├── 04_qwen4_35b_sparse_moe/                              # Local Qwen4-35B engine & calibrated head-space baselines
│   ├── 05_adaptation_and_pretraining/                        # Continual router adaptation & causal-EMA pretraining
│   ├── 06_extended_interfaces/                               # Page-centroid KV routing & early-exit speculative alignment
│   └── 07_qwen4_35b_zerotrain_205_e2e/
│       ├── guardrail_0k_to_8k_suite/                         # 100% factory-QSA 0K–8K suite (AIME 24/25, MATH-500, GSM8K, LongBench 2K–8K)
│       ├── stock2048_ultra_long_suite/                       # 40K–81K suite (RULER-80K, MuSiQue-64K, LongBench-v2, RepoBench-P)
│       └── multibench_suite/                                 # 19K–45K suite (GraphWalks, LVEval, DocMath, RULER-23K, LongCodeQA)
├── results_reference/
│   ├── qwen4_all_15bench_n405_factory_3arm_master_summary.json # 405-item 15-benchmark 100%-factory-aligned 3-arm master summary
│   ├── qwen4_0k8k_n200_factory_3arm_summary.json             # 0K–8K (N=200) Stock vs ZeroTrain vs Jensen-CSA+ZeroTrain
│   ├── qwen4_19k45k_n125_factory_3arm_summary.json           # 19K–45K (N=125) 100%-factory Prefill+Decode QSA 3-arm summary
│   ├── qwen4_36k81k_n80_factory_3arm_summary.json            # 36K–81K (N=80) 100%-factory Prefill+Decode QSA 3-arm summary
│   ├── results_verified_3level_and_zerotrain.json            # Verified Level 1–3 measurements backing Tables 1–2, 4, 7–13
│   ├── results_qwen4_35b_205items_all_variants.json          # Per-item 205-task scores & lengths across 5 ZeroTrain ablations
│   └── qwen4_35b_e2e_205/                                    # Detailed suite summary JSONs & Markdown reports
├── checkpoints/                                              # Reference slim 35B head-space calibration deltas
├── tests/
│   ├── test_boundary_modules.py                              # Unit, strict prefix-causality & ZeroTrain operator tests
│   └── verify_standalone_archive.py                          # Real Python import & reference JSON integrity check
├── requirements.txt
└── run_all_fast_verifications.sh
```

---

## Quick Verification (`<10s` on CPU, Zero External Downloads)

```bash
pip install -r requirements.txt
bash run_all_fast_verifications.sh
```

---

## Reproducing the Paper's Core Experiments

```bash
export TRANSFORMERS_NO_TF=1 USE_TF=0

# 1. Level 1–3 weight audits, 4-direction MoE sweeps, and 1,120-block rotary-key ZeroTrain ablations (Tables 1, 2, 4)
python3 experiments/03_frontier_weight_forensics/build_verified_3level_revision_data.py

# 2. Native 40-layer BF16 Qwen4-35B-A3B 100% factory-aligned QSA reasoning (single 96GB/141GB GPU)
# ZT_VARIANT supports: factory_qsa_2048 (default Eqs. 6–7), factory_3arm_csa_2048 (adds Stacked CSA 4->1 + ZeroTrain), wiener2d_only, rope_only, full
QWEN4_MODEL_DIR=/path/to/Qwen4-35B-A3B \
  bash experiments/07_qwen4_35b_zerotrain_205_e2e/guardrail_0k_to_8k_suite/run_guardrail.sh

QWEN4_MODEL_DIR=/path/to/Qwen4-35B-A3B ZT_VARIANT=factory_qsa_2048 \
  bash experiments/07_qwen4_35b_zerotrain_205_e2e/stock2048_ultra_long_suite/run_stock2048.sh

QWEN4_MODEL_DIR=/path/to/Qwen4-35B-A3B ZT_VARIANT=factory_qsa_2048 \
  bash experiments/07_qwen4_35b_zerotrain_205_e2e/multibench_suite/run_job.sh

# 3. Module-isolated mean knockouts, BEIR pooling, and auxiliary controls (Appendix A & B)
python3 experiments/01_internal_offset_and_context/exp1_synthetic_zero_prior_and_module_knockout.py
python3 experiments/02_passage_retrieval_beir/run_beir_zero_train_retrieval.py
python3 experiments/06_extended_interfaces/run_posthoc_kv_and_early_exit.py
```

---

## Citation

```bibtex
@article{cheng2026biasfree,
  title={Is Bias-Free Architecture Really Free?},
  author={Cheng, Ke and Xu, Xin and Li, Bohao and Zhong, Zhisheng and Liu, Yue and Zhang, Jun and Chang, Heng},
  journal={arXiv preprint arXiv:2612.14224},
  year={2026}
}
```

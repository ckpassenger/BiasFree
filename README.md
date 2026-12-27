# Is Bias-Free Architecture Really Free? — Official Code, Weight Audits & ZeroTrain Suite

[![arXiv](https://img.shields.io/badge/arXiv-2612.14224-b31b1b.svg)](https://arxiv.org/abs/2612.14224)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official PyTorch implementation, three-level Safetensors structural audits, directional counterfactuals, and 205-item native 40-layer `Qwen4-35B-A3B` evaluation suite for **_Is Bias-Free Architecture Really Free?_** ([arXiv:2612.14224](https://arxiv.org/abs/2612.14224)).

---

## Highlights & Core Modules

Modern Transformers omit additive bias parameters (`bias=False`) and cross-token centering, yet retain a shared cross-token activation mean $x_t = \mu + \delta x_t$ with a sharp **functional duality**: classical single-bank Softmax cancels key means while passing value means to calibrate feed-forward gates, and frozen sparse selectors co-adapt to unrotated (`NoPE`) and low-frequency mean priors to anchor structural context. Newer computational interfaces, however, turn other components of this shared mean into failure modes—inducing distance-periodic blind zones and step-by-step evidence flickering inside rotary Top-$B$ selectors, while exposing virtual attention sinks, dual-bank Softmax, `QK-Norm`, low-bit linear states, and steep routing or memory gates to common-mode drift.

- **Parameter-Free Closed-Form `ZeroTrain` Projections (`src/biasfree/zerotrain.py`)**:
  - `ZeroTrainRotaryKeyProjector` (**Eq. 7**, default selector operator): Attenuates multi-cycle rotary key-mean waves once at KV-cache insertion via the least-squares stable-rotary mask $w_m^*(P) = 1 - \operatorname{sinc}^2(\omega_m P)$ (and discrete Dirichlet kernel, **Eq. 6**) while leaving query probes and unrotated (`NoPE`) structural anchors untouched—**zero learned parameters, zero query-time overhead, and zero historical KV re-encoding**.
  - `score_space_trend_projection` (**Eq. 8**): Post-scoring linear-trend projection $s' = s - (I - P_X)f$.
  - `SubspaceRouterProjector` (**Eq. 5**) & `AnchorLockedEntrance` (**Eq. 9**): Nullspace-preserving router drift cancellation $\tilde{x}_t = x_t - A^\dagger A\Delta\mu_t$ and side-branch anchor mean/variance locking.
  - `SinkAndDualBankEqualizer`: Scalar key-to-sink readout restoration and dual-bank local/distant Softmax offset equalization (**Eq. 4**).
- **Three-Level Frontier Audit & Counterfactual Suite (`experiments/03_frontier_weight_forensics/`)**:
  - **Level 1 (Weight-Only Audits)**: Direct Safetensors audits across 8 checkpoints from 5 frontier families (`Qwen3.8-2.4T`, `Qwen4-Exp`, `Qwen4-35B`, `HY4-78L`, `HY4-Flash`, `DeepSeek-V4.1-Flash`, `GLM-5.4`, `Kimi-K3.1-Pro`) measuring $\mathcal{S}_{\mathrm{router}} = \sigma_{\max}(P W_r)$, explicit pre-`RoPE` bias kernels, `Conv1d` DC gain $|H(0)|$, virtual-sink logits, and stream-controller singular spectra.
  - **Level 2 (Isolated Real-Weight Counterfactuals)**: Four-direction normalized-drift sweeps ($\rho = \|\Delta\mu\|_2 / \mathrm{RMS}(\delta x)$ along `Dominant`, `Orthogonal`, `Random`, and `Empirical` axes), 4-bit `GDN`/`KDA` linear-state streaming, virtual-sink/dual-bank phase diagrams, and `Engram`/`PLE`/`mHC`/`iHC`/`AttnRes` gate evaluations.
- **Native 40-Layer `BF16` `Qwen4-35B-A3B` End-to-End Reasoning Suite (`experiments/07_qwen4_35b_zerotrain_205_e2e/`)**:
  - Paired greedy decoding (`B = 2048`, generation cap `8,000` tokens) across **9 long-context benchmarks (`N = 205` items, `19K–81K` prompt tokens)**: `RULER-80K` 8-Hop VT, `MuSiQue-64K` 4-Hop QA, `LongBench-v2`, `OpenAI GraphWalks` 44K BFS, `LVEval` Multi-Hop, `RULER-23K` 8-Hop VT, `RepoBench-P`, `DocMath-CompLong`, and `LongCodeQA`.
  - Pure rotary-key **ZeroTrain** lifts overall full-budget score (`73.62% -> 74.92%`), tight-budget completion (`@1536: 65.49% -> 66.92%`, `@2048: 68.62% -> 70.62%`), and shortens both mean (`1,517 -> 1,462` tok) and median (`876 -> 821` tok) generation traces, alongside controlled 5-way `Query/Key` & `RoPE/NoPE` ablations (`results_reference/results_qwen4_35b_205items_all_variants.json`).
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
│       ├── stock2048_ultra_long_suite/                       # 40K–81K suite (RULER-80K, MuSiQue-64K, LongBench-v2, RepoBench-P)
│       └── multibench_suite/                                 # 19K–45K suite (GraphWalks, LVEval, DocMath, RULER-23K, LongCodeQA)
├── results_reference/
│   ├── results_verified_3level_and_zerotrain.json            # Verified Level 1–3 measurements backing Tables 1–2, 4, 7–13
│   ├── results_qwen4_35b_205items_all_variants.json          # Per-item 205-task scores & lengths across all 5 ZeroTrain variants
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

# 2. Native 40-layer BF16 Qwen4-35B-A3B end-to-end reasoning (Table 3 & Appendix Table 14; single 96GB/141GB GPU)
# ZT_VARIANT supports: key_only (default Eq. 7), wiener2d_only, rope_only, full_4slice
QWEN4_MODEL_DIR=/path/to/Qwen4-35B-A3B ZT_VARIANT=key_only \
  bash experiments/07_qwen4_35b_zerotrain_205_e2e/stock2048_ultra_long_suite/run_stock2048.sh

QWEN4_MODEL_DIR=/path/to/Qwen4-35B-A3B ZT_VARIANT=key_only \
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

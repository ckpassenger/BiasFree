# H20 Single-GPU Native 40-Layer `Qwen4-35B-A3B` (key_only) 5-Benchmark `<think>` (`cap=8000`) Report (`N = 125`)

| Benchmark | N | Raw@2048 | **KeyOnly@2048** | **RoPEOnly@2048** | Closed `<think>` Tok (`Raw → KeyOnly → RoPEOnly`) |
|---|---:|---:|---:|---:|---:|
| `docmath_complong` | 25 | 60.00 | **60.00** | **52.00** | `1040 → 923 → 935` |
| `longcode_repo_qa` | 25 | 72.00 | **72.00** | **72.00** | `781 → 687 → 892` |
| `lveval_multihop` | 25 | 60.88 | **61.02** | **57.05** | `1277 → 851 → 1380` |
| `openai_graphwalks` | 25 | 79.76 | **82.03** | **81.66** | `2274 → 2249 → 2252` |
| `ruler_24k_8hop_vt` | 25 | 100.00 | **100.00** | **100.00** | `1088 → 1043 → 1246` |
| **POOLED 5-SUITE** | **125** | **74.53** | **75.01** | **72.54** | **`1292 → 1151 → 1341`** |

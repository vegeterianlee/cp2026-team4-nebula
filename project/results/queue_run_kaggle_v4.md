# Queue run (run_queue.py), Kaggle T4 x2, 2026-12-07

torch 2.11.0+cu130, sklearn 1.6.1. 41 jobs, all rc=0. Raw output: `project/kaggle_out/v4/` (not committed).

## A. Baseline reproduction (paper split, BCE, 2,116 steps)
- Same seed is deterministic on Kaggle: `baseline_rep` seed 1763 = run 1 exactly (0.4508 / 0.4026 / 0.4720).
- Seeds 1-10 (30 folds): test TPR@1e-3 = 0.4391 ± 0.1020. Per-seed means 0.371-0.497.
- Colab run 2 (0.4937, seed 1763) is inside this range (1 of 10 seeds is at or above it).
  The Colab vs Kaggle gap at the same seed comes from the environment (torch version / GPU kernels), not from train.py.

## B. Tuning on grouped val (seeds 1-2, 6 folds each, val TPR@1e-3)
| config | val TPR@1e-3 |
|---|---|
| BCE | 0.469 |
| λ=0.1 m=0.5 / 1 / 2 | 0.514 / **0.605** / 0.515 |
| λ=0.3 m=0.5 / 1 / 2 | 0.571 / 0.458 / 0.486 |
| λ=1 m=0.5 / 1 / 2 | 0.553 / 0.548 / 0.537 |
Picked λ=0.1, m=1. 8 of 9 grid points beat BCE on val; the picked value is the max of 9 noisy means, so it is optimistic.

## C. Final test comparison (paper split, seeds 1-10, 30 paired folds)
| | TPR@1e-4 | TPR@1e-3 | TPR@1e-2 | AUC | F1 |
|---|---|---|---|---|---|
| BCE | 0.212±0.093 | 0.439±0.102 | 0.726±0.043 | 0.950±0.008 | 0.897±0.014 |
| BCE + top-push (λ=0.1, m=1) | 0.210±0.103 | 0.459±0.068 | 0.730±0.055 | 0.953±0.008 | 0.899±0.013 |

Paired TPR@1e-3: +0.0202, 95% CI [-0.0143, +0.0547] -> **not significant**. Wins 16/30 folds, 6/10 seeds.
Fold-to-fold std drops from 0.102 to 0.068.

## Cost
Throughput 1,764 (BCE) vs 1,706 (top-push) samples/s on T4 (-3.3%); peak memory 1,115 MiB for both.

## Extra significance checks (same 30 pairs)
paired t p=0.24, Wilcoxon p=0.52, seed-level (10 pairs) t p=0.18, 3-fold ensemble per seed 0.515 -> 0.534 (p=0.35).
TPR@1e-4 p=0.92, TPR@1e-2 p=0.71, AUC +0.0025 (p=0.09). Variance (Levene) p=0.12.
Diff sd 0.092 -> about 164 pairs (55 seeds) needed to detect +0.02 at 80% power.

## Why the gain is small (analysis/, no extra training)
**H1 "the batch max targets FPR ~3%, not 0.1%": not supported.** Benign per batch = 31.5, so the batch max is near the
top 3.1% of benign. But the gain is at low FPR, not at 3% (`analysis/fpr_profile.py`):

| FPR | val diff | test diff [95% CI] |
|---|---|---|
| 0.1% | +0.012 | +0.020 [-0.014, +0.055] |
| 0.3% | +0.005 | +0.019 [-0.003, +0.041] |
| 1% | +0.001 | +0.003 |
| 3% | +0.000 | +0.005 |
| 10% | +0.000 | +0.005 |

Val TPR at FPR 3% is already 0.985. The term is active: ~5% of malware per batch sit inside the margin and it is ~22%
of the loss (`analysis/hinge_activity.py`), so it lifts a few hard malware samples.

**H3 "test false alarms are not learnable from train": supported** (`analysis/top_false_positives.py`).
- The 8 top benign (= FPR 1e-3 on 8,003) over 30 runs are only 73 distinct samples; 12 appear in 10+ runs.
- Baseline and rank loss share the same recurring ones (2457, 5531, 5888, 3711, 3741, ...).
- 0% of them have a 512-token prefix seen in train, vs 7.2% of all test benign. All are `report_clean`.
- Missed malware at FPR 1e-3: 5% prefix-seen-in-train, vs 17% of detected malware.
Limit: "seen" = exact 512-token prefix match; near duplicates are not counted.

Conclusion: low-FPR FoM is set by a few dozen benign samples new in April 2022, so a training-loss change has
limited reach; drift handling is the more promising direction.

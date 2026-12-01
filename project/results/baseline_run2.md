# Baseline run 2 — logit scoring + fixed step budget, Colab T4 (2026-11-25)

Same setup as run 1 (paper settings, nebula 1343ae1, 3-fold CV seed 1763, batch 96, AdamW 2.5e-4, wd 1e-2, clip 0.5),
with two changes:
1. Scores are raw logits (run 1 used float32 sigmoid, which saturates to exactly 1.0).
2. Two training budgets on the same folds: `steps_2116` (paper Table 7 training batches) and `time_5min` (5 min/fold on T4).

Models, test logits and the JSON summary are in Drive: `MyDrive/Master/dataset/nebula_data/baseline_v2/`.

## Test set (mean ± std over 3 folds)
| | TPR@1e-3 | TPR@1e-2 | AUC | F1 | Acc |
|---|---|---|---|---|---|
| Paper Table 7 (Nebula BPE) | 0.5213 | — | 0.9657 | 0.9136 | 0.9104 |
| Author checkpoint (our pipeline) | 0.5185 | 0.7498 | 0.9586 | 0.8854 | 0.8857 |
| **steps_2116** (≈4.05 epochs, ~2 min/fold) | **0.4937±0.0552** | 0.7287±0.0160 | 0.9534±0.0117 | 0.8940±0.0267 | 0.8862±0.0343 |
| time_5min (≈10.5 epochs) | 0.4427±0.0598 | 0.7013±0.0348 | 0.9498±0.0068 | 0.8878±0.0090 | 0.8841±0.0098 |
| run 1: time_5min, sigmoid scores | 0.0548±0.0065 | 0.5479±0.0654 | 0.9497±0.0059 | 0.8923±0.0079 | 0.8894±0.0074 |

Per-fold test TPR@1e-3: steps_2116 = 0.471 / 0.570 / 0.440; time_5min = 0.527 / 0.398 / 0.403.

## Validation (mean ± std)
| | TPR@1e-3 | AUC | F1 |
|---|---|---|---|
| steps_2116 | 0.7441±0.0644 | 0.9968±0.0008 | 0.9815±0.0063 |
| time_5min | 0.4828±0.0597 | 0.9958±0.0001 | 0.9820±0.0007 |

## Findings
- **Scoring was the main cause of the run 1 gap.** 27–43% of test samples get a float32 sigmoid of exactly 1.0
  (22.9% even for the author checkpoint). Ties at the top make TPR at FPR=1e-3 collapse (0.055 → 0.443 with logits,
  same models' training budget, same AUC).
- **Training amount matters for low-FPR metrics.** With the paper's 2,116 batches, test TPR@1e-3 is 0.494, within about one
  standard deviation of the paper's 0.521. Training 2.6× longer (what "5 minutes" means on a T4) lowers validation TPR@1e-3
  from 0.744 to 0.483 while AUC and F1 barely move. A wall-clock budget is not comparable across GPUs; use a step budget.
- **Concept drift is large:** validation (Jan 2022) TPR@1e-3 0.744 vs test (Apr 2022) 0.494; AUC 0.997 vs 0.953.
- **Fold-to-fold variance is high** at TPR@1e-3 (0.44–0.57). Report several seeds for any improvement claim.
- Lowest per-family detection at logit>0: ransomware 0.80, dropper 0.83, trojan 0.84. Benign false alarms 4.4%.
- Cost: ~850 MiB peak GPU memory, ~1,700 samples/s on T4. Fits easily on the 8 GB lab PC.

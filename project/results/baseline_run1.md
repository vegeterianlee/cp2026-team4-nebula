# Baseline run 1 — paper settings, Colab T4 (2026-11-25)

Setup: nebula commit 1343ae1, BPE 50k, first 512 tokens, TransformerEncoderChunks (d=64, 8 heads, FFN 256, 2 layers, dropout 0.3),
AdamW lr 2.5e-4 (static), wd 1e-2, batch 96, grad clip 0.5, 3-fold CV on train (seed 1763), 5 min/fold wall clock.
Hardware: Tesla T4 (15 GB), torch 2.14.1. Data: 75,298 train / 17,402 test reports (local preprocessing, recursive read).

## Author's pretrained checkpoint on test
TPR@1e-4=0.0677  TPR@1e-3=0.5183  TPR@1e-2=0.7498  TPR@1e-1=0.8948  AUC=0.9586  F1=0.8854  Acc=0.8857

## Our 3-fold run (mean ± std)
| metric | val | test | paper Table 7 (test) |
|---|---|---|---|
| TPR@1e-4 | 0.0078±0.0006 | 0.0055±0.0007 | — |
| TPR@1e-3 | 0.0777±0.0059 | 0.0548±0.0065 | 0.5213 |
| TPR@1e-2 | 0.7766±0.0589 | 0.5479±0.0654 | — |
| TPR@1e-1 | 0.9941±0.0004 | 0.8717±0.0172 | — |
| AUC | 0.9917±0.0006 | 0.9497±0.0059 | 0.9657 |
| F1 | 0.9838±0.0005 | 0.8923±0.0079 | 0.9136 |
| Acc | 0.9782±0.0007 | 0.8894±0.0074 | 0.9104 |

Per fold: ~5,600 optimizer steps, 10.7 epochs, ~1,790 samples/s, peak GPU memory ~850 MiB.
Paper Table 7 reports 2,116 training batches for Nebula (BPE).

Test detection rate at 0.5 (mean of 3 folds): backdoor 0.886, coinminer 0.890, dropper 0.829, keylogger 0.893,
ransomware 0.800, rat 0.902, trojan 0.862; false alarms clean 0.042, syswow64 0.000.

## Open questions for run 2
1. Scores were taken after sigmoid in float32. Logits above ~17 all become exactly 1.0, so many samples tie at the top and
   TPR at very low FPR collapses. Re-score with raw logits (same AUC ordering, no ties).
2. The 5-minute budget is hardware dependent: T4 gave ~5,600 steps vs. 2,116 batches in the paper. Add a run with a fixed
   2,116-step budget to match the paper's training amount.

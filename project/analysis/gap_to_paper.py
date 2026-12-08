"""Gap analysis: why our baseline TPR@1e-3 (0.439) is below the paper's 0.521, from saved test logits only.

Prints three checks over the 30 baseline runs (seeds 1-10 x 3 folds, 2,116 steps):
  1. scoring:  the same logits scored as float32 sigmoid tie at exactly 1.0 and TPR@1e-3 collapses
  2. spread:   per-fold and per-seed range, folds at or above the paper value, gap / std
  3. same seed: Kaggle seed 1763 (baseline_rep) vs the Colab run 2 value, or Colab logits if --colab is given

Run from project/:
  python analysis/gap_to_paper.py [results_dir]                          (default kaggle_out/v4/results)
  python analysis/gap_to_paper.py results --colab path/to/baseline_v2   (baseline_seed1763_fold{0,1,2}.npy)
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import eval as ev  # noqa: E402

PAPER = 0.5213          # paper Table 7, Nebula (BPE), test TPR@1e-3
AUTHOR_CKPT = 0.5185    # authors' released checkpoint scored by eval.py (README section 6)
COLAB_1763 = 0.4937     # results/baseline_run2.md, steps_2116, Colab T4, torch 2.14.1


def tpr(y, s):
    return ev.tpr_at_fpr(np.asarray(y).astype(int), np.asarray(s, dtype=np.float64), 1e-3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", default="kaggle_out/v4/results")
    ap.add_argument("--colab", help="folder with Colab run 2 logits baseline_seed1763_fold{0,1,2}.npy")
    a = ap.parse_args()
    y, _ = ev.load_test()
    L = os.path.join(a.results, "logits")

    runs = [(s, k, np.load(os.path.join(L, f"baseline_seed{s}_fold{k}.npy"))) for s in range(1, 11) for k in range(3)]
    t = np.array([tpr(y, z) for _, _, z in runs])

    print(f"paper Table 7 {PAPER:.4f} | authors' checkpoint on our pipeline {AUTHOR_CKPT:.4f} "
          f"(data and scoring match the paper within {PAPER - AUTHOR_CKPT:.4f})")

    sig = [(1 / (1 + np.exp(-z.astype(np.float32)))).astype(np.float32) for _, _, z in runs]
    ones = np.mean([(p == 1.0).mean() for p in sig])
    print(f"\n1. scoring, same 30 models: logits {t.mean():.4f}  vs  float32 sigmoid "
          f"{np.mean([tpr(y, p) for p in sig]):.4f}  ({ones:.0%} of test samples tie at 1.0)")

    seed_mean = {s: t[[i for i, (ss, _, _) in enumerate(runs) if ss == s]].mean() for s in range(1, 11)}
    gap = PAPER - t.mean()
    print(f"\n2. spread over 30 folds: mean {t.mean():.4f} +- {t.std(ddof=1):.4f}, folds {t.min():.3f}-{t.max():.3f}, "
          f"seed means {min(seed_mean.values()):.3f}-{max(seed_mean.values()):.3f}")
    print(f"   folds >= paper: {(t >= PAPER).sum()} of 30 | gap to paper {gap:.3f} = {gap / t.std(ddof=1):.2f} fold std")

    rep = np.mean([tpr(y, np.load(os.path.join(L, f"baseline_rep_seed1763_fold{k}.npy"))) for k in range(3)])
    if a.colab:
        colab = np.mean([tpr(y, np.load(os.path.join(a.colab, f"baseline_seed1763_fold{k}.npy"))) for k in range(3)])
        src = "Colab logits"
    else:
        colab, src = COLAB_1763, "Colab run 2, recorded"
    print(f"\n3. same seed 1763, same train loop: Kaggle {rep:.4f} vs {src} {colab:.4f} -> environment gap {colab - rep:+.4f}")


if __name__ == "__main__":
    main()

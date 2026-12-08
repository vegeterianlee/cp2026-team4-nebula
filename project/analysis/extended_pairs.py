"""Rank loss vs BCE on the test set over 171 (seed, fold) pairs: seeds 1-10 (stage C) + 11-57 (stage D).

The plan was fixed before stage D ran (README 7.7). The 30-pair comparison gave a paired-difference SD
of 0.0923. A paired t-test needs 170 pairs to detect +0.02 at two-sided alpha 0.05 with 80% power
(pairs_needed below), so stage D adds seeds 11-57 once (57 seeds x 3 folds = 171 pairs), with the setting
picked in stage B (lam 0.1, margin 1). Both the original 30-pair test and the 171-pair test are reported,
whatever they show.

  primary    paired 95% CI of TPR@1e-3 over all (seed, fold) pairs, the same test as eval.py
  secondary  paired t-test on the per-seed mean over 3 folds (folds of one seed are not independent),
             Wilcoxon signed-rank over pairs, number of pairs the rank loss wins

Run from project/ with every results folder that holds logits (Kaggle v4 = seeds 1-10, v5 = 11-57):
  python analysis/extended_pairs.py kaggle_out/v4/results kaggle_out/v5/results
"""
import argparse
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import eval as ev  # noqa: E402

BASE, NEW = "baseline", "rank_l0.1_m1"
ORIGINAL_SEEDS = set(range(1, 11))
PLANNED_SEEDS = set(range(1, 58))
DELTA, POWER = 0.02, 0.80


def load(dirs, config):
    """Merge {(seed, fold): logits} from several results folders; the same run must hold the same logits."""
    runs = {}
    for d in dirs:
        try:
            found = ev.load_runs(config, os.path.join(d, "logits"))
        except FileNotFoundError:
            continue
        for k, v in found.items():
            if k in runs and not np.array_equal(runs[k], v):
                sys.exit(f"{config} seed {k[0]} fold {k[1]}: different logits in two results folders")
            runs[k] = v
    return runs


def pairs_needed(sd, delta=DELTA, power=POWER):
    """Smallest n whose two-sided paired t-test (alpha 0.05) reaches the power for a true mean delta."""
    for n in range(3, 10000):
        crit = stats.t.ppf(0.975, n - 1)
        ncp = delta / sd * np.sqrt(n)
        if 1 - stats.nct.cdf(crit, n - 1, ncp) + stats.nct.cdf(-crit, n - 1, ncp) >= power:
            return n
    return None


def test(title, y, base, new, seeds):
    b_runs = {k: v for k, v in base.items() if k[0] in seeds}
    n_runs = {k: v for k, v in new.items() if k[0] in seeds}
    r = ev.compare(y, b_runs, n_runs)  # same CI as eval.py
    pairs = r["pairs"]
    b = np.array([ev.evaluate(y, b_runs[k])[ev.MAIN] for k in pairs])
    n = np.array([ev.evaluate(y, n_runs[k])[ev.MAIN] for k in pairs])
    d = n - b
    seed_ids = sorted({k[0] for k in pairs})
    sd_b = np.array([b[[k[0] == s for k in pairs]].mean() for s in seed_ids])
    sd_n = np.array([n[[k[0] == s for k in pairs]].mean() for s in seed_ids])
    print(f"\n{title}: {len(pairs)} pairs from {len(seed_ids)} seeds")
    print(f"  {ev.MAIN} {r['base_mean']:.4f} -> {r['new_mean']:.4f}, diff {r['mean_diff']:+.4f}, "
          f"95% CI [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] -> {'IMPROVED' if r['improved'] else 'not significant'}")
    print(f"  paired t p={stats.ttest_rel(n, b).pvalue:.3f}, Wilcoxon p={stats.wilcoxon(d).pvalue:.3f}, "
          f"seed-level t p={stats.ttest_rel(sd_n, sd_b).pvalue:.3f} ({len(seed_ids)} seeds), "
          f"rank loss wins {int((d > 0).sum())} of {len(d)} pairs")
    print(f"  SD of paired differences {d.std(ddof=1):.4f} -> pairs needed for +{DELTA} at {POWER:.0%} power: "
          f"{pairs_needed(d.std(ddof=1))}")
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+", help="results folders, each with a logits/ subfolder")
    ap.add_argument("--test", default=ev.TEST_NPZ)
    a = ap.parse_args()
    y, _ = ev.load_test(a.test)
    base, new = load(a.results, BASE), load(a.results, NEW)

    test("original plan, seeds 1-10", y, base, new, ORIGINAL_SEEDS)
    pairs = test("extended plan, seeds 1-57", y, base, new, PLANNED_SEEDS)
    missing = sorted({(s, k) for s in PLANNED_SEEDS for k in range(3)} - set(pairs))
    if missing:
        print(f"\nWARNING: {len(missing)} of {3 * len(PLANNED_SEEDS)} planned pairs are missing, e.g. {missing[:5]}"
              " - rerun the queue (finished jobs are skipped) before reporting")


if __name__ == "__main__":
    main()

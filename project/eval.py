"""Shared evaluation for the Nebula project. Every experiment is scored with this file.

Rules
  * Score with raw logits, not sigmoid probabilities (float32 sigmoid saturates to 1.0 and breaks TPR at low FPR).
  * TPR@FPR uses the same rule as the Nebula repo (nebula.misc.get_tpr_at_fpr):
    the highest TPR on the ROC curve whose FPR is <= the target.
  * F1 / Acc / per-family rates use logit > 0 (probability > 0.5).
  * Save one file of test logits per trained model:
        results/logits/<config>_seed<S>_fold<K>.npy     (float32, shape (17402,), test-set order)
    Improvement is judged by a paired comparison over the same (seed, fold) pairs.

Usage
  python eval.py --base baseline --new rankloss            # paired comparison on the test set
  python eval.py --base baseline                           # just summarize one config
"""
import argparse
import glob
import os
import re
import warnings

import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve

HERE = os.path.dirname(os.path.abspath(__file__))
TEST_NPZ = os.path.join(HERE, "data", "processed", "testset_bpe50k_len4096.npz")
LOGIT_DIR = os.path.join(HERE, "results", "logits")
FPRS = (1e-4, 1e-3, 1e-2)
MAIN = "TPR@0.001"
BENIGN = ("report_clean", "report_windows_syswow64")


def tpr_at_fpr(y, s, fpr):
    """Highest TPR with FPR <= fpr (same as the Nebula repo)."""
    f, t, _ = roc_curve(y, s)
    return float(t[f <= fpr][-1])


def evaluate(y, logits, family=None):
    """Metrics for one model. y: 0/1 labels, logits: raw scores, family: folder names (optional)."""
    y = np.asarray(y).astype(int)
    s = np.asarray(logits, dtype=np.float64).ravel()
    assert len(y) == len(s), f"{len(y)} labels but {len(s)} scores"
    if s.min() >= 0 and s.max() <= 1:
        warnings.warn("scores are all in [0, 1]: these look like probabilities, pass raw logits instead")
    m = {f"TPR@{f:g}": tpr_at_fpr(y, s, f) for f in FPRS}
    m["AUC"] = float(roc_auc_score(y, s))
    m["F1"] = float(f1_score(y, s > 0))
    m["Acc"] = float(accuracy_score(y, s > 0))
    if family is not None:
        family = np.asarray(family)
        # malware families: detection rate; benign folders: false-alarm rate
        m["flagged_by_family"] = {str(fam): float(np.mean(s[family == fam] > 0)) for fam in sorted(set(family))}
    return m


def load_runs(config, logit_dir=LOGIT_DIR):
    """{(seed, fold): logits} for every <config>_seed<S>_fold<K>.npy file."""
    runs = {}
    for p in glob.glob(os.path.join(logit_dir, f"{config}_seed*_fold*.npy")):
        hit = re.fullmatch(rf"{re.escape(config)}_seed(\d+)_fold(\d+)\.npy", os.path.basename(p))
        if hit:
            runs[(int(hit[1]), int(hit[2]))] = np.load(p)
    if not runs:
        raise FileNotFoundError(f"no logits for config '{config}' in {logit_dir}")
    return runs


def summarize(y, runs, family=None):
    """Mean and std of every scalar metric over runs, plus per-run metrics."""
    per_run = {k: evaluate(y, v, family) for k, v in sorted(runs.items())}
    keys = [k for k, v in next(iter(per_run.values())).items() if isinstance(v, float)]
    out = {k: (float(np.mean([r[k] for r in per_run.values()])),
               float(np.std([r[k] for r in per_run.values()], ddof=1)) if len(per_run) > 1 else 0.0)
           for k in keys}
    return out, per_run


def compare(y, base_runs, new_runs, metric=MAIN, family=None):
    """Paired comparison on the (seed, fold) pairs both configs have.

    improved = the 95% confidence interval of (new - base) is above 0.
    """
    pairs = sorted(set(base_runs) & set(new_runs))
    if len(pairs) < 2:
        raise ValueError(f"need at least 2 shared (seed, fold) pairs, got {len(pairs)}")
    b = np.array([evaluate(y, base_runs[k], family)[metric] for k in pairs])
    n = np.array([evaluate(y, new_runs[k], family)[metric] for k in pairs])
    d = n - b
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return dict(metric=metric, n_pairs=len(pairs), base_mean=float(b.mean()), new_mean=float(n.mean()),
                mean_diff=float(d.mean()), ci95=(float(d.mean() - half), float(d.mean() + half)),
                improved=bool(d.mean() - half > 0), pairs=pairs)


def load_test(npz=TEST_NPZ):
    d = np.load(npz)
    return d["y"].astype(int), d["family"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="config name of the baseline logits")
    ap.add_argument("--new", help="config name to compare against the baseline")
    ap.add_argument("--logits", default=LOGIT_DIR)
    ap.add_argument("--test", default=TEST_NPZ)
    ap.add_argument("--metric", default=MAIN)
    args = ap.parse_args()

    y, fam = load_test(args.test)
    names = [args.base] + ([args.new] if args.new else [])
    runs = {c: load_runs(c, args.logits) for c in names}
    for c in names:
        mean_std, _ = summarize(y, runs[c])
        print(f"{c} ({len(runs[c])} runs): " + "  ".join(f"{k}={m:.4f}±{s:.4f}" for k, (m, s) in mean_std.items()))
    if args.new:
        r = compare(y, runs[args.base], runs[args.new], args.metric)
        print(f"\npaired {r['metric']} over {r['n_pairs']} (seed, fold) pairs: "
              f"{r['base_mean']:.4f} -> {r['new_mean']:.4f}, diff {r['mean_diff']:+.4f}, "
              f"95% CI [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] -> {'IMPROVED' if r['improved'] else 'not significant'}")


if __name__ == "__main__":
    main()

"""Quick checks for eval.py. Run: python test_eval.py (no GPU, no data needed, a few seconds)."""
import os
import sys
import tempfile
import warnings

import numpy as np

import eval as ev


def ref_tpr(y, s, fpr):  # copy of nebula.misc.get_tpr_at_fpr
    from sklearn.metrics import roc_curve
    f, t, _ = roc_curve(y, s)
    return t[f <= fpr][-1]


def test_tpr_matches_nebula():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 5000)
    s = rng.normal(size=5000) + 2 * y
    for f in ev.FPRS:
        assert ev.tpr_at_fpr(y, s, f) == ref_tpr(y, s, f)


def test_perfect_and_tied_scores():
    y = np.array([0] * 1000 + [1] * 1000)
    assert ev.tpr_at_fpr(y, np.r_[np.zeros(1000), np.ones(1000) * 5], 1e-3) == 1.0
    # saturated scores: every sample ties at the top, so TPR at low FPR collapses
    assert ev.tpr_at_fpr(y, np.ones(2000), 1e-3) == 0.0


def test_warns_on_probabilities():
    y = np.array([0, 1] * 50)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ev.evaluate(y, np.linspace(0, 1, 100))
    assert any("probabilities" in str(x.message) for x in w)


def test_family_rates():
    y = np.array([0, 0, 1, 1])
    fam = np.array(["report_clean", "report_clean", "report_rat", "report_rat"])
    m = ev.evaluate(y, np.array([-1.0, 2.0, 3.0, -4.0]), fam)
    assert m["flagged_by_family"] == {"report_clean": 0.5, "report_rat": 0.5}


def test_compare_and_load_runs():
    rng = np.random.default_rng(1)
    y = np.r_[np.zeros(4000), np.ones(4000)].astype(int)
    with tempfile.TemporaryDirectory() as d:
        for seed in range(5):
            for fold in range(3):
                noise = rng.normal(size=len(y))
                np.save(os.path.join(d, f"base_seed{seed}_fold{fold}.npy"), noise + 1.0 * y)
                np.save(os.path.join(d, f"good_seed{seed}_fold{fold}.npy"), noise + 2.0 * y)
                np.save(os.path.join(d, f"same_seed{seed}_fold{fold}.npy"), noise + 1.0 * y + rng.normal(0, 0.01, len(y)))
        base, good, same = (ev.load_runs(c, d) for c in ("base", "good", "same"))
        assert len(base) == 15 and (4, 2) in base
        r = ev.compare(y, base, good)
        assert r["improved"] and r["n_pairs"] == 15 and r["ci95"][0] > 0
        assert not ev.compare(y, base, same)["improved"]
        mean_std, per_run = ev.summarize(y, base)
        assert len(per_run) == 15 and 0 < mean_std["AUC"][0] < 1


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print("ok ", t.__name__)
    print(f"{len(tests)} passed")
    sys.exit(0)

"""Run every planned experiment in one job, spreading train.py calls over all visible GPUs.

Stages (each waits for the previous one):
  A  reproduce   baseline on the paper split: seeds 1763 (repeat) + 1..10 shared with stage C
  B  tune        grouped split, val only: BCE and a grid of (lam, margin), seeds 1 2
  -  select      pick (lam, margin) with the highest mean val TPR@1e-3 in stage B (never the test set)
  C  final       paper split, test scored: rank loss with the picked (lam, margin), seeds 1..10
  -  report      eval.py summaries and the paired test comparison baseline vs rank (30 pairs)
  D  extend      paper split, test scored: baseline and the picked rank loss, seeds 11..57, so that
                 seeds 1..57 give 171 pairs (sample size fixed before running, README 7.7). Run after C,
                 or alone with --pick LAM MARGIN; analysis/extended_pairs.py merges it with stage C.

Each job is one (config, seed) = 3 folds, ~7 min on a T4. A job whose 3 run JSONs already exist is
skipped, so the queue can be restarted after a timeout. Time estimate on 2 T4s: about 3 h.

  python run_queue.py --out /kaggle/working/results            # everything
  python run_queue.py --out ... --stages B --dry-run             # print the jobs only
  python run_queue.py --out ... --stages D --pick 0.1 1          # 94 more jobs, about 5 h on 2 T4s
"""
import argparse
import itertools
import json
import os
import queue
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eval as ev  # noqa: E402

FINAL_SEEDS = list(range(1, 11))
EXT_SEEDS = list(range(11, 58))  # stage D, fixed in advance by a power calculation (README 7.7)
TUNE_SEEDS = [1, 2]
LAMS = [0.1, 0.3, 1.0]
MARGINS = [0.5, 1.0, 2.0]


def rank_name(lam, m):
    return f"rank_l{lam:g}_m{m:g}"


def job(config, seed, *extra):
    return dict(config=config, seed=seed, args=["--config", config, "--seeds", str(seed), *extra])


def stage_a():
    return [job("baseline_rep", 1763)] + [job("baseline", s) for s in FINAL_SEEDS]


def stage_b():
    jobs = [job("g_bce", s, "--split", "grouped", "--no-test") for s in TUNE_SEEDS]
    for lam, m in itertools.product(LAMS, MARGINS):
        jobs += [job("g_" + rank_name(lam, m), s, "--loss", "rank", "--lam", str(lam), "--margin", str(m),
                     "--split", "grouped", "--no-test") for s in TUNE_SEEDS]
    return jobs


def val_score(out, config):
    vals = []
    for s in TUNE_SEEDS:
        for k in range(3):
            p = os.path.join(out, "runs", f"{config}_seed{s}_fold{k}.json")
            if os.path.exists(p):
                vals.append(json.load(open(p))["val"][ev.MAIN])
    return float(np.mean(vals)) if vals else float("nan"), len(vals)


def select(out):
    table = {"g_bce": val_score(out, "g_bce")}
    for lam, m in itertools.product(LAMS, MARGINS):
        table[(lam, m)] = val_score(out, "g_" + rank_name(lam, m))
    cands = {k: v for k, v in table.items() if k != "g_bce" and not np.isnan(v[0])}
    lam, m = max(cands, key=lambda k: cands[k][0])
    rec = dict(picked=dict(lam=lam, margin=m), metric="val " + ev.MAIN,
               table={str(k): dict(mean=v[0], n=v[1]) for k, v in table.items()})
    json.dump(rec, open(os.path.join(out, "selection.json"), "w"), indent=1)
    print("[select] val TPR@1e-3, grouped split, seeds", TUNE_SEEDS)
    for k, v in table.items():
        print(f"  {str(k):12s} {v[0]:.4f} (n={v[1]})")
    print(f"[select] picked lam={lam:g} margin={m:g}", flush=True)
    return lam, m


def stage_c(lam, m):
    return [job(rank_name(lam, m), s, "--loss", "rank", "--lam", str(lam), "--margin", str(m))
            for s in FINAL_SEEDS]


def stage_d(lam, m):
    # baseline and rank loss of one seed back to back: a queue cut short still leaves whole pairs
    jobs = []
    for s in EXT_SEEDS:
        jobs += [job("baseline", s),
                 job(rank_name(lam, m), s, "--loss", "rank", "--lam", str(lam), "--margin", str(m))]
    return jobs


def picked(out, pick):
    """(lam, margin) chosen in stage B: --pick, else the selection.json that stage B wrote."""
    if pick:
        return pick[0], pick[1]
    p = os.path.join(out, "selection.json")
    if not os.path.exists(p):
        sys.exit("stage D needs the stage-B pick: run stage B first or pass --pick LAM MARGIN")
    d = json.load(open(p))["picked"]
    return d["lam"], d["margin"]


def done(out, j):
    return all(os.path.exists(os.path.join(out, "runs", f"{j['config']}_seed{j['seed']}_fold{k}.json"))
               for k in range(3))


def run_jobs(jobs, out, gpus, dry, steps=None):
    todo = [j for j in jobs if not done(out, j)]
    print(f"[queue] {len(todo)} jobs to run ({len(jobs) - len(todo)} already done) on GPUs {gpus}", flush=True)
    if dry:
        for j in todo:
            print("  python train.py", " ".join(j["args"]))
        return
    q = queue.Queue()
    for j in todo:
        q.put(j)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    failed = []

    def worker(gpu):
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            name = f"{j['config']}_seed{j['seed']}"
            t0 = time.time()
            with open(os.path.join(out, "logs", name + ".log"), "w") as log:
                rc = subprocess.call([sys.executable, os.path.join(HERE, "train.py"), *j["args"], "--out", out,
                                      *(["--steps", str(steps)] if steps else [])],
                                     stdout=log, stderr=subprocess.STDOUT,
                                     env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})
            print(f"[gpu{gpu}] {name} rc={rc} {time.time() - t0:.0f}s  ({q.qsize()} left)", flush=True)
            if rc != 0:
                failed.append(name)

    threads = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failed:
        print("[queue] FAILED:", failed, "- see", os.path.join(out, "logs"), flush=True)


def report(out, lam, m):
    logits = os.path.join(out, "logits")
    ev_py = os.path.join(HERE, "eval.py")
    subprocess.call([sys.executable, ev_py, "--base", "baseline_rep", "--logits", logits])
    subprocess.call([sys.executable, ev_py, "--base", "baseline", "--new", rank_name(lam, m), "--logits", logits])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--stages", default="ABC")
    ap.add_argument("--gpus", type=int, nargs="+")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--steps", type=int, help="override train.py --steps (smoke tests only)")
    ap.add_argument("--pick", type=float, nargs=2, metavar=("LAM", "MARGIN"),
                    help="stage D only: the (lam, margin) stage B picked, if selection.json is not in --out")
    a = ap.parse_args()
    gpus = a.gpus
    if gpus is None:
        import torch
        gpus = list(range(max(torch.cuda.device_count(), 1)))
    os.makedirs(os.path.join(a.out, "runs"), exist_ok=True)

    # A and B have no dependency on each other: one queue keeps both GPUs busy
    jobs = (stage_a() if "A" in a.stages else []) + (stage_b() if "B" in a.stages else [])
    if jobs:
        run_jobs(jobs, a.out, gpus, a.dry_run, a.steps)
    if "C" in a.stages:
        lam, m = (0.1, 1.0) if a.dry_run else select(a.out)
        run_jobs(stage_c(lam, m), a.out, gpus, a.dry_run, a.steps)
        if not a.dry_run:
            report(a.out, lam, m)
    if "D" in a.stages:
        lam, m = picked(a.out, a.pick) if (a.pick or not a.dry_run) else (0.1, 1.0)
        run_jobs(stage_d(lam, m), a.out, gpus, a.dry_run, a.steps)
        if not a.dry_run:
            # pairs present in --out only; analysis/extended_pairs.py adds stage C from another folder
            subprocess.call([sys.executable, os.path.join(HERE, "eval.py"), "--base", "baseline",
                             "--new", rank_name(lam, m), "--logits", os.path.join(a.out, "logits")])


if __name__ == "__main__":
    main()

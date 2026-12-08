"""Train Nebula with BCE (baseline) or BCE + top-push loss under the same budget.

The training loop is copied from train_fold() in nebula_baseline_colab.ipynb (run 2, steps_2116);
the only difference between configs is the loss function.

Two split modes:
  --split paper   KFold(3, shuffle, random_state=seed): each seed has its own folds, and every
                  method run with the same seed uses the same folds.
                  Use for the final test-set comparison.
  --split grouped GroupKFold(3) grouped by a hash of the first 512 tokens, so identical reports
                  never sit on both sides (README 4.1). Use this val to choose --lam and --margin.

Outputs (names match eval.py):
  results/logits/<config>_seed<S>_fold<K>.npy       test logits, float32, shape (17402,)
  results/val_logits/<config>_seed<S>_fold<K>.npz   val logits + labels + indices
  results/runs/<config>_seed<S>_fold<K>.json        budget info, val and test metrics

Examples
  python train.py --config baseline --seeds 1763
  python train.py --config rank_l0.1_m1 --loss rank --lam 0.1 --margin 1 --split grouped --seeds 1 2 3
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.model_selection import GroupKFold, KFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # repo root = nebula commit 1343ae1
sys.path.insert(0, HERE)

import eval as ev  # noqa: E402
from rankloss import BCEWithTopPush  # noqa: E402

SEQ_LEN, BATCH = 512, 96
CFG = dict(vocab_size=50000, maxlen=SEQ_LEN, chunk_size=64, dModel=64, nHeads=8, dHidden=256,
           nLayers=2, numClasses=1, classifier_head=[64], layerNorm=False, dropout=0.3,
           norm_first=True, pooling="flatten")


def load(path):
    d = np.load(path)
    return d["X"][:, :SEQ_LEN].astype(np.int64), d["y"].astype(np.float32), d["family"]


def make_folds(X, split, seed):
    if split == "paper":
        return list(KFold(n_splits=3, shuffle=True, random_state=seed).split(X))
    groups = np.array([hashlib.sha1(r.tobytes()).hexdigest() for r in X])
    # GroupKFold is deterministic; shuffle group ids per seed so seeds see different splits
    uniq, inv = np.unique(groups, return_inverse=True)
    perm = np.random.RandomState(seed).permutation(len(uniq))
    return list(GroupKFold(n_splits=3).split(X, groups=perm[inv]))


def build_loss(args):
    if args.loss == "bce":
        return torch.nn.BCEWithLogitsLoss()
    return BCEWithTopPush(lam=args.lam, margin=args.margin)


def train_fold(Xa, ya, seed, lossf, step_budget, dev):
    from nebula.models import TransformerEncoderChunks
    torch.manual_seed(seed); np.random.seed(seed)
    model = TransformerEncoderChunks(**CFG).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2)
    Xg, yg = torch.from_numpy(Xa).to(dev), torch.from_numpy(ya).to(dev)
    cuda = dev == "cuda"
    if cuda: torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    t0, steps, seen = time.time(), 0, 0
    while steps < step_budget:
        perm = torch.randperm(len(Xg), device=dev)
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            model.train()
            loss = lossf(model(Xg[idx]).squeeze(-1), yg[idx])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step(); steps += 1; seen += len(idx)
            if steps >= step_budget:
                break
    if cuda: torch.cuda.synchronize()
    el = time.time() - t0
    return model, dict(steps=steps, epochs=round(seen / len(Xg), 2), train_s=round(el, 1),
                       samples_per_s=round(seen / el, 1),
                       peak_mem_MiB=round(torch.cuda.max_memory_allocated() / 2**20) if cuda else None,
                       gpu=torch.cuda.get_device_name(0) if cuda else "cpu")


@torch.no_grad()
def predict(model, X, dev, bs=1024):
    model.eval()
    out = [model(torch.from_numpy(X[i:i + bs]).to(dev)).float().squeeze(-1).cpu() for i in range(0, len(X), bs)]
    return torch.cat(out).numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--loss", choices=["bce", "rank"], default="bce")
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--split", choices=["paper", "grouped"], default="paper")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1763])
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--steps", type=int, default=2116)
    ap.add_argument("--data", default=os.path.join(HERE, "data", "processed"))
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--no-test", action="store_true", help="skip test scoring while tuning on val")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    Xtr, ytr, _ = load(os.path.join(args.data, "trainset_bpe50k_len4096.npz"))
    Xte, yte, fte = load(os.path.join(args.data, "testset_bpe50k_len4096.npz"))
    for sub in ("logits", "val_logits", "runs"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)

    for seed in args.seeds:
        folds = make_folds(Xtr, args.split, seed)
        for k in args.folds:
            tr, va = folds[k]
            name = f"{args.config}_seed{seed}_fold{k}"
            # seed + k matches the baseline notebook (SEED + k)
            model, info = train_fold(Xtr[tr], ytr[tr], seed + k, build_loss(args), args.steps, dev)
            s_val = predict(model, Xtr[va], dev)
            np.savez(os.path.join(args.out, "val_logits", name + ".npz"), logits=s_val, y=ytr[va], idx=va)
            rec = dict(args=vars(args), seed=seed, fold=k, info=info, val=ev.evaluate(ytr[va], s_val))
            if not args.no_test:
                s_te = predict(model, Xte, dev)
                np.save(os.path.join(args.out, "logits", name + ".npy"), s_te)
                rec["test"] = ev.evaluate(yte, s_te, fte)
            with open(os.path.join(args.out, "runs", name + ".json"), "w") as f:
                json.dump(rec, f, indent=1)
            print(f"[{name}] {info}\n  val  TPR@1e-3={rec['val']['TPR@0.001']:.4f} AUC={rec['val']['AUC']:.4f}"
                  + (f"\n  test TPR@1e-3={rec['test']['TPR@0.001']:.4f} AUC={rec['test']['AUC']:.4f}"
                     if "test" in rec else ""))


if __name__ == "__main__":
    main()

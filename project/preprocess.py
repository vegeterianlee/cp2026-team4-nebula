"""Preprocess Quo Vadis Speakeasy reports into token arrays using Nebula's pipeline.

Same steps as Nebula's preprocess_nebula_speakeasy():
  filter_and_normalize_report()  ->  pretrained 50k BPE tokenizer (nebula/objects)

Differences from the repo helper, on purpose:
  * reads report folders recursively (train report_backdoor / report_clean are sharded into 0..16/)
  * keeps tokens up to MAX_LEN (default 4096) so longer-sequence experiments need no re-run;
    the paper baseline uses the first 512.

Usage:
  python preprocess.py --data D:/data/quovadis-speakeasy --out data/processed
"""
import argparse
import glob
import json
import os
import sys
import time
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # repo root: the nebula package lives next to project/

# lief / speakeasy / unicorn are only needed to emulate raw PE files; we read finished JSON reports.
for _name, _attrs in [("lief", {}), ("unicorn", {"UcError": Exception}), ("speakeasy", {"Speakeasy": None})]:
    try:
        __import__(_name)
    except ImportError:
        _m = types.ModuleType(_name)
        for _k, _v in _attrs.items():
            setattr(_m, _k, _v)
        sys.modules[_name] = _m
if not hasattr(sys.modules.get("speakeasy"), "errors"):
    _e = types.ModuleType("speakeasy.errors")
    _e.NotSupportedError = type("NotSupportedError", (Exception,), {})
    _e.SpeakeasyError = type("SpeakeasyError", (Exception,), {})
    sys.modules["speakeasy.errors"] = _e
    sys.modules["speakeasy"].errors = _e

BENIGN = {"report_clean", "report_windows_syswow64"}
_ext = _tok = _max_len = None


def _init(max_len):
    global _ext, _tok, _max_len
    import logging
    logging.disable(logging.WARNING)
    from nebula import Nebula
    from nebula.preprocessing import PEDynamicFeatureExtractor
    _tok = Nebula(vocab_size=50000, seq_len=512, tokenizer="bpe").tokenizer
    _ext = PEDynamicFeatureExtractor()
    _max_len = max_len


def _proc(path):
    import orjson
    try:
        with open(path, "rb") as f:
            rep = orjson.loads(f.read())
        filt = _ext.filter_and_normalize_report(rep)
        if filt is None:
            return ("FILTERED", "")
        ids = _tok.encode(filt, pad=False)[0]
        return (np.asarray(ids[:_max_len], dtype=np.uint16), len(ids))
    except Exception as e:  # keep going, report at the end
        return ("ERR", repr(e)[:300])


def build(split_dir, max_len, workers):
    from multiprocessing import Pool
    paths = sorted(glob.glob(os.path.join(split_dir, "report_*", "**", "*.json"), recursive=True))
    t0 = time.time()
    with Pool(workers, initializer=_init, initargs=(max_len,)) as pool:
        out = pool.map(_proc, paths, chunksize=32)
    n = len(paths)
    X = np.zeros((n, max_len), dtype=np.uint16)  # pad id 0
    keep = np.zeros(n, dtype=bool)
    lens = np.zeros(n, dtype=np.int32)
    fam, sha, filtered, errors = [], [], [], []
    for i, (p, r) in enumerate(zip(paths, out)):
        folder = os.path.relpath(p, split_dir).replace("\\", "/").split("/")[0]
        fam.append(folder)
        sha.append(os.path.basename(p).split(".")[0])
        if isinstance(r[0], str):
            (filtered if r[0] == "FILTERED" else errors).append((p, r[1]))
            continue
        ids, L = r
        X[i, : len(ids)] = ids
        lens[i] = L
        keep[i] = True
    fam, sha = np.array(fam), np.array(sha)
    y = np.array([0 if f in BENIGN else 1 for f in fam], dtype=np.int8)
    X, y, fam, sha, lens = X[keep], y[keep], fam[keep], sha[keep], lens[keep]
    stats = {
        "split": os.path.basename(split_dir),
        "json_files": n,
        "kept": int(keep.sum()),
        "filtered_out": len(filtered),
        "errors": len(errors),
        "malware": int(y.sum()),
        "benign": int((1 - y).sum()),
        "per_family": {f: int((fam == f).sum()) for f in sorted(set(fam))},
        "token_len_median": float(np.median(lens)),
        "token_len_p90": float(np.percentile(lens, 90)),
        "pct_longer_than_512": float(np.mean(lens > 512) * 100),
        "pct_longer_than_max_len": float(np.mean(lens > max_len) * 100),
        "seconds": round(time.time() - t0, 1),
        "first_errors": errors[:5],
    }
    return dict(X=X, y=y, family=fam, sha256=sha, lens=lens), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="D:/data/quovadis-speakeasy")
    ap.add_argument("--out", default=os.path.join(HERE, "data", "processed"))
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    all_stats = []
    for split in ["testset", "trainset"]:
        arrays, stats = build(os.path.join(args.data, f"windows_emulation_{split}"), args.max_len, args.workers)
        np.savez_compressed(os.path.join(args.out, f"{split}_bpe50k_len{args.max_len}.npz"), **arrays)
        print(json.dumps(stats, indent=1, ensure_ascii=False), flush=True)
        all_stats.append(stats)
    with open(os.path.join(args.out, "preprocess_stats.json"), "w", encoding="utf-8") as f:
        json.dump(all_stats, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()

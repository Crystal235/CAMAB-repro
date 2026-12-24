#!/usr/bin/env python
"""Summarize CAMAB evaluation CSVs (output/results) into a markdown table.

Usage examples:
  python repro/summarize.py --dataset hotpot --n 20 --max-seg 40
  python repro/summarize.py --dataset hotpot --n 100 --max-seg 40 --methods mab loo shap random
  python repro/summarize.py --dataset hotpot --n 20 --max-seg 40 --json-out output/summaries/hotpot_n20.json

Convention: log_prob_drop = perturbed - full (more negative = larger drop = better attribution);
bertscore = F1(perturbed_response, original_response) (lower = bigger change = better attribution).
"""
import argparse
import glob
import json
import os
import sys

import pandas as pd

METRIC_COLS = [
    "log_prob_drop_k1", "log_prob_drop_k3", "log_prob_drop_k5",
    "bertscore_k1", "bertscore_k3", "bertscore_k5",
]


def find_csv(results_dir, model, dataset, method, suffix):
    base = f"{model}_{dataset}_"
    if method == "mab":
        pats = [f"{base}mab_iter_*{suffix}.csv"]
    elif method.startswith("mab_es"):
        # early-stopping variants: local_qwen_hotpot_mab_es_<tag>_iter_<n>_n<N>_max<M>.csv
        pats = [f"{base}{method}_iter_*{suffix}.csv"]
    elif method == "shap":
        pats = [f"{base}shap_niter_*{suffix}.csv"]
    elif method == "loo":
        pats = [f"{base}loo{suffix}.csv"]
    elif method == "random":
        pats = [f"{base}random{suffix}.csv"]
    else:
        pats = [f"{base}{method}*{suffix}.csv"]
    hits = []
    for p in pats:
        hits += glob.glob(os.path.join(results_dir, p))
    hits = sorted(h for h in hits if "_temp" not in h)
    return hits


def summarize_file(path, drop_idx=None):
    df = pd.read_csv(path)
    n_raw = int(len(df))
    dropped = []
    if drop_idx and "idx" in df.columns:
        mask = df["idx"].isin(drop_idx)
        dropped = sorted(int(v) for v in df.loc[mask, "idx"].tolist())
        df = df.loc[~mask].reset_index(drop=True)
    out = {"file": os.path.basename(path), "n": int(len(df)), "n_raw": n_raw,
           "n_dropped_empty": len(dropped), "dropped_idx": dropped,
           "n_calls": None, "attr_time_mean": None}
    for c in METRIC_COLS:
        if c in df.columns:
            out[c] = {"mean": float(df[c].mean()), "se": float(df[c].sem(ddof=1)) if len(df) > 1 else 0.0}
    if "time" in df.columns:
        out["attr_time_mean"] = float(df["time"].mean())
    if "n_calls" in df.columns and df["n_calls"].notna().any():
        vals = sorted({int(v) for v in df["n_calls"].dropna().unique().tolist()})
        out["n_calls"] = vals
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="output/results")
    ap.add_argument("--model", default="local_qwen")
    ap.add_argument("--dataset", default="hotpot")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--max-seg", type=int, default=40)
    ap.add_argument("--methods", nargs="+", default=["mab", "loo", "shap", "random"])
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--samples-json", default=None,
                    help="samples json used to detect empty-context samples (auto: output/test_data/samples_{dataset}_{n}_max{max_seg}.json)")
    args = ap.parse_args()

    # HotpotQA fullwiki test split contains a few items with empty context (0 segments,
    # no answer/sf). Drop those idx from all methods so every method is scored on the
    # same valid sample set (mab crashes on 0 arms; shap/others yield degenerate rows).
    samples_path = args.samples_json or os.path.join(
        "output", "test_data", f"samples_{args.dataset}_{args.n}" + (f"_max{args.max_seg}" if args.max_seg else "") + ".json")
    drop_idx = set()
    if os.path.exists(samples_path):
        with open(samples_path) as f:
            _samples = json.load(f)
        drop_idx = {int(s["idx"]) for s in _samples if len(s.get("segment", [])) == 0}
    if drop_idx:
        print(f"[info] dropping empty-context samples idx={sorted(drop_idx)} (from {samples_path})", file=sys.stderr)

    suffix = f"_n{args.n}" + (f"_max{args.max_seg}" if args.max_seg else "")
    summary = {}
    for m in args.methods:
        hits = find_csv(args.results_dir, args.model, args.dataset, m, suffix)
        if not hits:
            print(f"[warn] no csv for method={m} suffix={suffix}", file=sys.stderr)
            continue
        summary[m] = summarize_file(hits[-1], drop_idx=drop_idx)

    hdr = ["method", "n", "lpd_k1", "lpd_k3", "lpd_k5", "bert_k1", "bert_k3", "bert_k5", "time_s", "n_calls"]
    print("| " + " | ".join(hdr) + " |")
    print("|" + "|".join(["---"] * len(hdr)) + "|")
    for m, s in summary.items():
        row = [m, str(s["n"])]
        for c in METRIC_COLS:
            v = s.get(c)
            row.append("" if v is None else f"{v['mean']:+.3f}±{v['se']:.3f}" if c.startswith("log_prob") else f"{v['mean']:.3f}±{v['se']:.3f}")
        row.append("" if s["attr_time_mean"] is None else f"{s['attr_time_mean']:.1f}")
        row.append("" if s["n_calls"] is None else (str(s["n_calls"][0]) if len(s["n_calls"]) == 1 else f"{s['n_calls'][0]}–{s['n_calls'][-1]}"))
        print("| " + " | ".join(row) + " |")

    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump({"dataset": args.dataset, "n": args.n, "max_seg": args.max_seg,
                       "drop_empty_idx": sorted(drop_idx), "summary": summary}, f, indent=2)
        print(f"saved {args.json_out}")


if __name__ == "__main__":
    main()

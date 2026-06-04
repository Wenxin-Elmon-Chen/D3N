#!/usr/bin/env python3
"""Aggregate D3-Net paper CAPO experiment results into summary tables."""

import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

METHOD_ORDER = [
    "d3",
    "dltmle_correct",
    "deepace",
    "igc",
    # "ltmle",
    # "gcomp",
]

METHOD_SPECS = [
    ("d3", "d3_tuned_tau15_numz5"),
    ("dltmle_correct", "dltmle_correct_tuned_tau15_numz5"),
    ("deepace", "deepace_tuned_tau15_numz5"),
    ("igc", "igc_tuned_tau15_numz5"),
    # ("ltmle", "ltmle"),
    # ("gcomp", "gcomp"),
]

TAU_SECTIONS = [
    ("10", ["mimic_extract_complex_tau10", "mimic_extract_tau10"]),
    ("15", ["mimic_extract_complex", "mimic_extract"]),
    ("20", ["mimic_extract_complex_tau20", "mimic_extract_tau20"]),
]

R_METHODS = {"ltmle", "gcomp"}
CF_ORDER = ["CF 1", "CF 2", "CF 3", "CF 4"]
W = (44, 46, 8)

SEQ_TO_CF = {
    "000": "CF 1",
    "111": "CF 2",
    "110": "CF 3",
    "011": "CF 4",
    "00000": "CF 1",
    "11111": "CF 2",
    "11100": "CF 3",
    "00111": "CF 4",
    "0000000000": "CF 1",
    "1111111111": "CF 2",
    "1111100000": "CF 3",
    "0000011111": "CF 4",
    "000000000000000": "CF 1",
    "111111111111111": "CF 2",
    "111111111100000": "CF 3",
    "000001111111111": "CF 4",
    "00000000000000000000": "CF 1",
    "11111111111111111111": "CF 2",
    "11111111110000000000": "CF 3",
    "00000000001111111111": "CF 4",
}


def concat_seq(seq):
    return seq.replace(" ", "").replace(",", "").replace("[", "").replace("]", "")


def metric_prefix(method):
    if method.startswith("dltmle") or method == "d3":
        return "ltmle_"
    return method + "_"


def result_files(root, run_dir, method, ds, seed):
    folder = root / run_dir / f"exp_seed={seed}"
    if method in R_METHODS:
        path = folder / f"{run_dir}_{ds}_capo_results.json"
        return [path] if path.is_file() else []
    if not folder.is_dir():
        return []
    return sorted(folder.glob(f"*_{ds}_capo_results.json"))


def load_one(root, method, run_dir, ds, seeds):
    rows, missing = [], []
    prefix = metric_prefix(method)
    for seed in seeds:
        matches = result_files(root, run_dir, method, ds, seed)
        if not matches:
            missing.append(seed)
            continue
        if len(matches) > 1:
            print(
                f"Warning: multiple CAPO files for {run_dir} {ds} seed={seed}; using {matches[0]}",
                file=sys.stderr,
            )
        with matches[0].open() as f:
            data = json.load(f)
        for seq, res in data["results"].items():
            sequence = concat_seq(seq)
            estimate = float(res[prefix + "estimate"])
            bias = float(res[prefix + "bias"])
            rows.append(
                {
                    "method": method,
                    "dataset": ds,
                    "sequence": sequence,
                    "cf": SEQ_TO_CF.get(sequence, sequence),
                    "seed": seed,
                    "ground_truth": float(res["ground_truth"]),
                    "estimate": estimate,
                    "bias": bias,
                    "abs_bias": abs(bias),
                }
            )
    if not rows:
        return rows, [f"no CAPO JSON for {run_dir} / {ds} (looked for seeds={list(seeds)})"]
    return rows, ([f"{run_dir} / {ds}: incomplete seeds {missing}"] if missing else [])


def load_section(root, datasets, seeds):
    specs = [(method, run_dir, ds) for method, run_dir in METHOD_SPECS for ds in datasets]
    rows, warns = [], []
    for method, run_dir, ds in specs:
        part, w = load_one(root, method, run_dir, ds, seeds)
        rows += part
        warns += w
    return rows, warns


def filter_outliers(rows):
    kept, dropped = [], 0
    for r in rows:
        if r["estimate"] < -100 or r["estimate"] > 100:
            dropped += 1
            continue
        kept.append(r)
    return kept, dropped


def summarize(rows, metric):
    stats = {}
    for ds, cf, method in {(r["dataset"], r["cf"], r["method"]) for r in rows}:
        sub = [r for r in rows if (r["dataset"], r["cf"], r["method"]) == (ds, cf, method)]
        if metric == "abs":
            vals = [r["abs_bias"] for r in sub]
            stats[(ds, cf, method)] = (
                st.mean(vals),
                st.stdev(vals) if len(vals) > 1 else 0.0,
                len(vals),
            )
        else:
            biases = [r["bias"] for r in sub]
            stats[(ds, cf, method)] = (math.sqrt(st.mean(b * b for b in biases)), len(biases))
    return stats


def table_abs_bias(title, rows, n_seeds, datasets, method_order):
    print("\n" + "=" * 92)
    warns = []
    if not rows:
        print(title)
        print("=" * 92)
        print("(no rows - check that result JSONs exist for the requested seeds)")
        return warns

    stats = summarize(rows, "abs")
    counts = sorted({v[2] for v in stats.values()})
    if len(counts) > 1:
        title += " (replicate counts vary across rows - see warnings)"
        warns.append(f'Table "{title[:72]}": inconsistent seed counts {counts}')
    else:
        title += f" (n={counts[0]})"
        if counts[0] != n_seeds:
            warns.append(f'Table "{title[:72]}": expected {n_seeds} seeds but each row used n={counts[0]}')

    rank = {m: i for i, m in enumerate(method_order)}
    print(title)
    print("=" * 92)
    print(f"  {'method':<{W[0]}}  {'dataset':<{W[1]}}  {'CF':<{W[2]}}  {'|bias| mean±std':>20}")

    for ds in datasets:
        for cf in CF_ORDER:
            methods = {m for (d, c, m) in stats if d == ds and c == cf}
            if not methods:
                continue
            for method in sorted(methods, key=lambda m: (rank.get(m, 9999), m)):
                mean, sd, _ = stats[(ds, cf, method)]
                print(
                    f"  {method:<{W[0]}}  {ds:<{W[1]}}  {cf:<{W[2]}}  {f'{mean:.2f} ± {sd:.2f}':>20}"
                )
            print("-----")
    return warns


def table_rmse(title, rows, n_seeds, datasets, method_order):
    print("\n" + "=" * 92)
    warns = []
    if not rows:
        print(title)
        print("=" * 92)
        print("(no rows - check that result JSONs exist for the requested seeds)")
        return warns

    stats = summarize(rows, "rmse")
    counts = sorted({v[1] for v in stats.values()})
    if len(counts) > 1:
        title += " (replicate counts vary across rows - see warnings)"
        warns.append(f'Table "{title[:72]}": inconsistent seed counts {counts}')
    else:
        title += f" (n={counts[0]})"
        if counts[0] != n_seeds:
            warns.append(f'Table "{title[:72]}": expected {n_seeds} seeds but each row used n={counts[0]}')

    rank = {m: i for i, m in enumerate(method_order)}
    print(title)
    print("=" * 92)
    print(f"  {'method':<{W[0]}}  {'dataset':<{W[1]}}  {'CF':<{W[2]}}  {'RMSE(bias)':>12}")

    for ds in datasets:
        for cf in CF_ORDER:
            methods = {m for (d, c, m) in stats if d == ds and c == cf}
            if not methods:
                continue
            for method in sorted(methods, key=lambda m: (rank.get(m, 9999), m)):
                rmse, _ = stats[(ds, cf, method)]
                print(f"  {method:<{W[0]}}  {ds:<{W[1]}}  {cf:<{W[2]}}  {rmse:>12.2f}")
            print("-----")
    return warns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=None, help="Path to results/ (default: <repo>/results)")
    parser.add_argument("--n-repeats", type=int, default=20, help="Number of consecutive seeds to aggregate (default: 20)")
    parser.add_argument("--exp-seed-start", type=int, default=1800, help="First seed when using --n-repeats (default: 1800)")
    args = parser.parse_args()

    root = args.results_dir.expanduser().resolve() if args.results_dir else Path(__file__).resolve().parents[1] / "results"
    if not root.is_dir():
        sys.exit(f"Results directory not found: {root}")

    seeds = list(range(args.exp_seed_start, args.exp_seed_start + args.n_repeats))
    print(f"Seeds: {seeds}")
    warns = []

    for idx, (tau, datasets) in enumerate(TAU_SECTIONS, start=1):
        rows, w = load_section(root, datasets, seeds)
        warns += w
        rows, dropped = filter_outliers(rows)
        if dropped:
            warns.append(f"tau={tau}: dropped {dropped} outlier rows with |estimate| > 100")

        warns += table_abs_bias(
            f"{idx}a) |bias(CAPO)| mean±std, tau={tau}",
            rows,
            len(seeds),
            datasets,
            METHOD_ORDER,
        )
        warns += table_rmse(
            f"{idx}b) RMSE(bias CAPO), tau={tau}",
            rows,
            len(seeds),
            datasets,
            METHOD_ORDER,
        )

    if warns := sorted(set(warns)):
        print("\n" + "-" * 92)
        print(f"Warnings ({len(warns)} unique):")
        for line in warns[:50]:
            print(f"  - {line}")
        if len(warns) > 50:
            print(f"  ... ({len(warns) - 50} more)")


if __name__ == "__main__":
    main()

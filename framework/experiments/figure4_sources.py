"""Compare retained trainability batches with the published target-10 points."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

HE = "hardware_efficient_vqe"
ADAPT = "qubit_adapt_vqe"


def points(files):
    result = {}
    for path in files:
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["algorithm"] not in (HE, ADAPT) or int(row["target_n_params"]) != 10:
                    continue
                key = (row["molecule"], row["algorithm"])
                error = abs(float(row["error_vs_casci"]))
                calls = int(row["n_cost_evals"])
                if key in result or not math.isfinite(error) or calls <= 0:
                    raise ValueError(f"Invalid or repeated point {key}")
                result[key] = error, calls
    return result


def describe(files, reference):
    record = {"sources": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    try:
        data = points(files)
    except (KeyError, ValueError, TypeError) as exc:
        return dict(record, status="invalid", reason=str(exc))
    molecules = {name for name, _ in data}
    if len(molecules) != 19 or len(data) != 38:
        return dict(record, status="incomplete", point_count=len(data))
    for algo in (HE, ADAPT):
        errors, calls = zip(*(data[name, algo] for name in molecules))
        record[algo] = dict(median_abs_error=median(errors), median_calls=median(calls))
    he, adapt = record[HE], record[ADAPT]
    matches = (round(he["median_abs_error"], 2) == 1.61 and he["median_calls"] == 447
               and round(adapt["median_abs_error"], 3) == .072 and adapt["median_calls"] == 2000)
    record["status"] = "summary_candidate" if matches else "summary_mismatch"
    if reference is not None:
        record["plotted_points_match"] = data == reference
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path, help="Archive folders or aggregate CSVs")
    parser.add_argument("--figure-data", type=Path, help="Original plotted CSV with molecule, algorithm, "
                        "target_n_params, error_vs_casci and n_cost_evals")
    args = parser.parse_args()
    reference = points([args.figure_data]) if args.figure_data else None
    batches = set()
    for root in args.roots:
        root = root.resolve(strict=True)
        if root.is_file():
            batches.add((root,))
            continue
        for name in ("results_all.csv", "all_molecules_results.csv"):
            batches.update((p,) for p in root.rglob(name))
        parents = {p.parent.parent for p in root.rglob("results.csv") if p.parent != root}
        for parent in parents:
            files = tuple(sorted(parent.glob("*/results.csv")))
            if len(files) >= 19:
                batches.add(files)
    report = {"batches": [describe(files, reference) for files in sorted(batches)]}
    if args.figure_data:
        report["figure_data_sha256"] = hashlib.sha256(args.figure_data.read_bytes()).hexdigest()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

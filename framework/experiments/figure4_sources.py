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


# Trainability CSVs print errors to ten decimal places in Hartree. Permit
# one last-place difference between exports, but require exact call counts.
ERROR_TOLERANCE_HA = 1e-10


def points(files):
    """Map (molecule, solver) to (absolute CASCI error in Ha, objective calls)."""
    result = {}
    for path in files:
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["algorithm"] not in (HE, ADAPT) or int(row["target_n_params"]) != 10:
                    continue
                molecule = (row["molecule"] or "").strip()
                if not molecule:
                    raise ValueError(f"Missing molecule in {path}")
                key = (molecule, row["algorithm"])
                error = abs(float(row["error_vs_casci"]))
                calls = int(row["n_cost_evals"])
                if key in result or not math.isfinite(error) or calls <= 0:
                    raise ValueError(f"Invalid or repeated point {key}")
                result[key] = error, calls
    return result


def point_differences(data, reference):
    """Keep missing and unexpected molecule IDs visible even for partial batches."""
    differences = []
    for key in sorted(data.keys() | reference.keys()):
        observed = data.get(key)
        plotted = reference.get(key)
        if observed and plotted and observed[1] == plotted[1] and math.isclose(
                observed[0], plotted[0], rel_tol=0, abs_tol=ERROR_TOLERANCE_HA):
            continue
        differences.append(dict(molecule=key[0], algorithm=key[1],
                                observed_error_ha=observed[0] if observed else None,
                                plotted_error_ha=plotted[0] if plotted else None,
                                observed_calls=observed[1] if observed else None,
                                plotted_calls=plotted[1] if plotted else None))
    return differences


def describe(files, reference):
    record = {"sources": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
    try:
        data = points(files)
    except (KeyError, ValueError, TypeError) as exc:
        return dict(record, status="invalid", reason=str(exc))
    if reference is not None:
        differences = point_differences(data, reference)
        record.update(plotted_points_match=not differences, differences=differences,
                      error_tolerance_ha=ERROR_TOLERANCE_HA)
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
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path, help="Archive folders or aggregate CSVs")
    parser.add_argument("--figure-data", type=Path, help="Original plotted CSV with molecule, algorithm, "
                        "target_n_params, error_vs_casci and n_cost_evals")
    args = parser.parse_args()
    reference = points([args.figure_data]) if args.figure_data else None
    if reference is not None and (len(reference) != 38 or len({key[0] for key in reference}) != 19):
        parser.error("Figure data must include both solvers for all 19 molecules at target 10")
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
            if files:
                batches.add(files)
    # A plotted CSV inside the archive must never verify itself as raw evidence.
    if args.figure_data:
        batches = {batch for batch in batches if all(
            not path.samefile(args.figure_data) for path in batch)}
    report = {"batches": [describe(files, reference) for files in sorted(batches)]}
    if args.figure_data:
        report["figure_data_sha256"] = hashlib.sha256(args.figure_data.read_bytes()).hexdigest()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

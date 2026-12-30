"""Report saved trainability endpoints to stdout without optimizing circuits."""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys


# Energy differences are in Hartree. This matches the benchmark's HF
# tolerance. The leakage cutoff is a separate, dimensionless probability.
HF_TOLERANCE_HA = 1e-8
LEAKAGE_TOLERANCE = 1e-8


def hf_outcome(delta_ha):
    """Classify final minus molecular HF, allowing for floating-point noise."""
    if not math.isfinite(delta_ha):
        raise ValueError("Expected finite final and HF energies")
    if abs(delta_ha) <= HF_TOLERANCE_HA:
        return "tie"
    return "improved" if delta_ha < 0 else "worse"


def summarize_hf(records):
    """Count fits separately by batch, circuit, requested size and sector quality."""
    groups = defaultdict(Counter)
    for fit in records:
        # Never pool a leaked state with a fit in the target electron sector.
        probability = fit["target_electron_probability"]
        sector = "unknown"
        if probability is not None:
            sector = "leaked" if probability < 1 - LEAKAGE_TOLERANCE else "in_sector"
        batch = str(Path(fit["source"]).parent)
        key = batch, fit["algorithm"], fit["he_gates"], fit["target_n_params"], sector
        groups[key][fit["hf_outcome"]] += 1
    for (batch, algorithm, gates, target, sector), counts in groups.items():
        yield dict(batch=batch, algorithm=algorithm, he_gates=gates, target_n_params=target,
                   sector=sector, improved=counts["improved"], tied=counts["tie"],
                   worse=counts["worse"], n_fits=sum(counts.values()),
                   hf_tolerance_ha=HF_TOLERANCE_HA, leakage_tolerance=LEAKAGE_TOLERANCE)


def recover_probability(folder, record, energy):
    from experiments.replay_trainability import get_algorithm, _restore_selection
    from experiments.provenance import load_problem
    from experiments.endpoint_sector import summarize_endpoint

    path = folder / "inputs" / (record["molecule"] + ".npz")
    if hashlib.sha256(path.read_bytes()).hexdigest() != record["input_sha256"]:
        raise ValueError(f"Input digest mismatch in {folder}")
    problem = load_problem(path)
    solver = get_algorithm(record["algorithm"])(problem.hamiltonian, **record["settings"])
    solver.build_ansatz()
    if _restore_selection(solver, record["selected_operators"]) != record["generators"]:
        raise ValueError(f"Operator pool changed in {folder}")
    check = summarize_endpoint(problem, solver, record["parameters"])
    if not math.isclose(check["rescored_energy"], energy, abs_tol=1e-8, rel_tol=0):
        raise ValueError(f"Endpoint energy mismatch in {folder}")
    return check["target_electron_probability"]


def rows(folder):
    config = json.loads((folder / "run_config.json").read_text())
    saved = {}
    path = folder / "endpoints.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            record = json.loads(line)
            key = record["algorithm"], record["target_n_params"]
            if key in saved or record["molecule"] != config["molecule"]:
                raise ValueError(f"Inconsistent endpoint in {folder}")
            saved[key] = record
    with (folder / "results.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["algorithm"], int(row["target_n_params"])
            energy = float(row["final_energy"])
            hf = float(row.get("hf_energy") or config["hf_energy"])
            record = saved.get(key, {})
            if row["molecule"] != config["molecule"] or not math.isclose(
                    record.get("reported_energy", energy), energy, rel_tol=0, abs_tol=1e-8):
                raise ValueError(f"Inconsistent fit in {folder}")
            probability = record.get("target_electron_probability")
            if probability is None and row.get("target_electron_probability"):
                probability = float(row["target_electron_probability"])
            if probability is None:
                leakage = row.get("wrong_electron_probability") or record.get("wrong_electron_probability")
                if leakage is not None and leakage != "":
                    probability = 1 - float(leakage)
                elif "parameters" in record:
                    probability = recover_probability(folder, record, energy)
            if probability is not None and not 0 <= probability <= 1 + 1e-12:
                raise ValueError(f"Invalid target probability in {folder}")
            delta_ha = energy - hf
            outcome = hf_outcome(delta_ha)
            yield dict(source=str(folder), molecule=row["molecule"], algorithm=key[0],
                       he_gates=config.get("he_rotation_gates") if key[0] == "hardware_efficient_vqe" else "",
                       target_n_params=key[1], final_energy=energy, hf_energy=hf,
                       final_minus_hf_ha=delta_ha, improved_over_hf=outcome == "improved",
                       hf_outcome=outcome,
                       target_electron_probability=probability,
                       sector_status="unavailable" if probability is None else "measured")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    parser.add_argument("--summary", action="store_true", help="Count HF outcomes by batch and sector")
    args = parser.parse_args()
    records = []
    seen = set()
    for root in args.roots:
        for path in sorted(root.rglob("results.csv")):
            # Overlapping archive roots may enumerate the same result twice.
            if path.resolve() in seen:
                continue
            seen.add(path.resolve())
            if not (path.parent / "run_config.json").exists():
                continue
            with path.open(newline="") as stream:
                if "target_n_params" not in next(csv.reader(stream), []):
                    continue
            records.extend(rows(path.parent))
    if not records:
        parser.error("No trainability endpoints found")
    if args.summary:
        records = list(summarize_hf(records))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)


if __name__ == "__main__":
    main()

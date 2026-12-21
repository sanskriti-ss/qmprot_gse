"""Report saved trainability endpoints to stdout without optimizing circuits."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys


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
            yield dict(source=str(folder), molecule=row["molecule"], algorithm=key[0],
                       he_gates=config.get("he_rotation_gates") if key[0] == "hardware_efficient_vqe" else "",
                       target_n_params=key[1], final_energy=energy, hf_energy=hf,
                       final_minus_hf_ha=energy-hf, improved_over_hf=energy < hf - 1e-8,
                       target_electron_probability=probability,
                       sector_status="unavailable" if probability is None else "measured")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    writer = None
    for root in args.roots:
        for path in sorted(root.rglob("results.csv")):
            if not (path.parent / "run_config.json").exists():
                continue
            with path.open(newline="") as stream:
                if "target_n_params" not in next(csv.reader(stream), []):
                    continue
            for row in rows(path.parent):
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
    if writer is None:
        parser.error("No trainability endpoints found")


if __name__ == "__main__":
    main()

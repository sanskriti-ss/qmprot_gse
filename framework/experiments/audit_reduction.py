"""Diagonalize saved six-qubit operators and report signed errors in Hartree."""
import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

from experiments.endpoint_sector import model_reference
from experiments.provenance import load_problem


def rows(snapshot):
    problem = load_problem(snapshot)
    if problem.n_qubits_final != 6 or not problem.cs_reduced:
        return
    folder = snapshot.parent.parent
    reference = model_reference(problem)
    ground = reference["operator_ground_energy"]
    casci = problem.casci_energy
    if ground is None or not math.isfinite(ground) or not math.isfinite(casci):
        raise ValueError(f"Missing exact reference for {snapshot}")
    base = dict(molecule=problem.molecule, snapshot=str(snapshot),
                input_sha256=sha256(snapshot.read_bytes()).hexdigest(),
                casci_ha=casci, reduced_ground_ha=ground, reduction_error_ha=ground-casci)
    trials = folder / "optimization_results.csv"
    if not trials.exists():
        yield dict(base, strategy=None, trial=None, final_ha=None,
                   ansatz_and_optimization_error_ha=None, total_error_ha=None)
        return
    config = json.loads((folder / "run_config.json").read_text())
    if (config["molecule"] != problem.molecule or config["n_qubits_final"] != 6
            or not math.isclose(config["casci_energy"], casci, rel_tol=0, abs_tol=1e-8)):
        raise ValueError(f"Trial and snapshot references disagree in {folder}")
    with trials.open(newline="") as stream:
        for trial in csv.DictReader(stream):
            energy = float(trial["final_energy"])
            if not math.isfinite(energy) or energy < ground - 1e-8:
                raise ValueError(f"Invalid energy for the saved operator in {trials}")
            yield dict(base, strategy=trial["strategy"], trial=int(trial["trial"]),
                       final_ha=energy, ansatz_and_optimization_error_ha=energy-ground,
                       total_error_ha=energy-casci)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Initialization batch or single molecule directory")
    args = parser.parse_args()
    writer = None
    for snapshot in sorted(args.root.rglob("inputs/*.npz")):
        for row in rows(snapshot):
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
    if writer is None:
        parser.error("No six-qubit contextual snapshots found")


if __name__ == "__main__":
    main()

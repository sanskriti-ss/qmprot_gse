"""Validate the particle audit roster and publish complete campaign reports."""
import argparse
import csv
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experiments import audit_endpoints, audit_reduction, casci_audit, initialization_statistics
from experiments.provenance import load_problem
from experiments.figure4_sources import describe


def write_table(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    output = parser.parse_args().output_dir
    root = output.parent

    def settings(name):
        return json.loads((root.parent / (name + ".json")).read_text())["args"]

    molecules = settings("01_original")["molecules"]
    if len(set(molecules)) != 19 or len(molecules) != 19:
        raise ValueError("Expected 19 distinct amino acids")
    endpoints = []
    reductions = []
    for name in ("01_original", "02_exchange"):
        spec = settings(name)
        expected = Counter((a, k) for a in spec["algorithms"] for k in spec["param-targets"])
        for molecule in molecules:
            folder = root / name / molecule
            if name == "02_exchange":
                original = load_problem(root / "01_original" / molecule / "inputs" / (molecule + ".npz"))
                exchange = load_problem(folder / "inputs" / (molecule + ".npz"))
                if (original.n_qubits_final != 12 or exchange.n_qubits_final != 12
                        or original.cs_reduced or exchange.cs_reduced
                        or original.hamiltonian.molecule.n_electrons != exchange.hamiltonian.molecule.n_electrons
                        or original.hamiltonian.pauli_strings != exchange.hamiltonian.pauli_strings
                        or not np.allclose(original.hamiltonian.coefficients, exchange.hamiltonian.coefficients,
                                           rtol=0, atol=1e-8)
                        or not np.allclose([original.hf_energy, original.casci_energy],
                                           [exchange.hf_energy, exchange.casci_energy], rtol=0, atol=1e-8)):
                    raise ValueError(f"Unmatched benchmark Hamiltonians or references for {molecule}")
            fits = list(audit_endpoints.rows(folder))
            if Counter((r["algorithm"], r["target_n_params"]) for r in fits) != expected:
                raise ValueError(f"Incomplete or duplicate fits in {folder}")
            for fit in fits:
                if fit["molecule"] != molecule or fit["target_electron_probability"] is None:
                    raise ValueError(f"Missing sector measurement in {folder}")
                if (fit["algorithm"] == "hardware_efficient_vqe"
                        and fit["he_gates"] != spec["he-rotation-gates"]):
                    raise ValueError(f"Unexpected circuit in {folder}")
                if fit["he_gates"] == "exchange" and fit["target_electron_probability"] < 1 - 1e-8:
                    raise ValueError(f"Exchange leaked out of the target sector in {folder}")
            endpoints.extend(fits)

    spec = settings("03_six_qubit")
    expected = Counter((s, i) for s in spec["opt-strategies"] for i in range(spec["n-trials"]))
    for molecule in molecules:
        snapshot = root / "03_six_qubit" / molecule / "inputs" / (molecule + ".npz")
        trials = list(audit_reduction.rows(snapshot))
        if Counter((r["strategy"], r["trial"]) for r in trials) != expected:
            raise ValueError(f"Incomplete six-qubit trial set for {molecule}")
        reductions.extend(trials)

    files = [root / "01_original" / m / "results.csv" for m in molecules]
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as directory:
        stage = Path(directory)
        write_table(stage / "endpoints.csv", endpoints)
        write_table(stage / "hf_summary.csv", list(audit_endpoints.summarize_hf(endpoints)))
        write_table(stage / "reduction.csv", reductions)
        # Audit only the expected inputs for this campaign. Historical files
        # elsewhere in the results tree must not be counted as extra fits.
        snapshots = [root / study / molecule / "inputs" / (molecule + ".npz")
                     for study in ("01_original", "02_exchange", "03_six_qubit")
                     for molecule in molecules]
        references = casci_audit.audit_files(snapshots)
        (stage / "casci_audit.json").write_text(json.dumps(references, indent=2, allow_nan=False) + "\n")
        statistics = initialization_statistics.analyze(reductions, spec)
        (stage / "initialization_statistics.json").write_text(
            json.dumps(statistics, indent=2, allow_nan=False) + "\n")
        (stage / "figure4_candidate.json").write_text(json.dumps(describe(files, None), indent=2) + "\n")
        for path in stage.iterdir():
            path.replace(output / path.name)


if __name__ == "__main__":
    main()

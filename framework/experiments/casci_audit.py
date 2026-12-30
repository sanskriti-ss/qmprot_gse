"""Compare saved parent CASCI references against the archived orbital study.

Usage: framework/campaigns/run.sh casci-audit BATCH_OR_NPZ [...]
Only reads saved files. A projected solver energy has a different meaning
and is never substituted for a parent CASCI energy.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

CATALOG = Path(__file__).resolve().parents[1] / "smoke/reproductions/study_checks/orbital_comparison.json"
# Same absolute energy tolerance as smoke/active_spaces.py. No relative
# tolerance: a larger molecule must not receive a wider error allowance.
TOLERANCE_HA = 1e-8


def read_snapshot(path):
    """Read only explicit provenance. Old molecule.core_energy was mislabeled."""
    with np.load(path, allow_pickle=False) as data:
        prep = json.loads(str(data["preparation"])) or {}
        return dict(source=str(path), molecule=str(data["dataset"]), basis=str(data["basis"]),
                    geometry_sha256=prep.get("geometry_sha256") or prep.get("geometry_file_sha256"),
                    active_indices=prep.get("active_indices", prep.get("active_orbital_indices")),
                    electrons=prep.get("active_electrons"), orbital_basis=prep.get("active_orbital_basis"),
                    charge=prep.get("charge"), spin=prep.get("spin"),
                    parent_qubits=int(data["n_qubits_active"]), solver_qubits=int(data["n_qubits"]),
                    cs_reduced=bool(data["cs_reduced"]), hf_ha=float(data["molecular_hf"]),
                    casci_ha=float(data["casci"]), inactive_plus_nuclear_ha=prep.get("inactive_plus_nuclear_ha"),
                    parent_identity_ha=prep.get("parent_identity_ha"))


def read_config(path):
    """Recover legacy reference values without guessing the missing orbitals."""
    config = json.loads(path.read_text())
    return dict(source=str(path), molecule=config["molecule"], basis=config.get("basis"),
                geometry_sha256=config.get("geometry_sha256"), active_indices=config.get("active_indices"),
                electrons=config.get("active_electrons"), orbital_basis=config.get("active_orbital_basis"),
                charge=config.get("charge"), spin=config.get("spin"),
                parent_qubits=config.get("n_qubits_active"), solver_qubits=config.get("n_qubits_final"),
                cs_reduced=config.get("cs_reduced"), hf_ha=float(config["hf_energy"]),
                casci_ha=float(config["casci_energy"]), inactive_plus_nuclear_ha=None, parent_identity_ha=None)


def compare(saved, archived):
    """Report input differences independently of numerical energy agreement."""
    if not all(math.isfinite(saved[k]) for k in ("hf_ha", "casci_ha")):
        raise ValueError(f"Nonfinite reference in {saved['source']}")
    if archived is None:
        return dict(saved, status="outside_catalog")
    # The archived roster consists of neutral closed-shell geometries.
    expected = {key: archived[key] for key in ("geometry_sha256", "basis", "active_indices", "electrons")}
    expected.update(charge=0, spin=0, parent_qubits=2 * len(archived["active_indices"]))
    missing = [key for key in expected if saved[key] is None]
    differences = {key: value for key, value in expected.items()
                   if saved[key] is not None and saved[key] != value}
    hf_delta = saved["hf_ha"] - archived["hf_ha"]
    comparisons = {}
    for name, model in archived["models"].items():
        # Sector check is archived evidence, not a fresh diagonalization.
        delta = saved["casci_ha"] - model["casci_ha"]
        sector_delta = model["sector_energy_ha"] - model["casci_ha"]
        comparisons[name] = dict(archived_casci_ha=model["casci_ha"], saved_minus_archived_mha=1000*delta,
                                 archived_sector_minus_casci_ha=sector_delta,
                                 consistent=abs(delta) <= TOLERANCE_HA and abs(sector_delta) <= TOLERANCE_HA)
    orbital = saved["orbital_basis"]
    if differences or abs(hf_delta) > TOLERANCE_HA:
        status = "input_or_hf_mismatch"
    elif missing or orbital not in comparisons:
        status = "insufficient_provenance"
    elif not comparisons[orbital]["consistent"]:
        status = "reference_mismatch"
    else:
        status = "consistent_with_catalog"
    return dict(saved, status=status, missing_fields=missing, expected_values_for_mismatches=differences,
                saved_minus_archived_hf_ha=hf_delta, comparisons=comparisons)


def audit_files(snapshots):
    """Use the same catalog and comparison rules in standalone and campaign reports."""
    raw = CATALOG.read_bytes()
    roster = {row["molecule"]: row for row in json.loads(raw)["complete_roster"]}
    records = []
    for path in sorted(snapshots):
        saved = read_config(path) if path.suffix == ".json" else read_snapshot(path)
        records.append(compare(saved, roster.get(saved["molecule"])))
    return dict(catalog_sha256=hashlib.sha256(raw).hexdigest(),
                tolerance_ha=TOLERANCE_HA, snapshots=records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    args = parser.parse_args()
    snapshots = set()
    for source in args.inputs:
        path = source.resolve(strict=True)
        if path.is_file():
            snapshots.add(path)
        else:
            paths = list(path.glob("*.npz") if path.name == "inputs" else path.rglob("inputs/*.npz"))
            # Prefer the frozen operator over a second copy of its run metadata.
            covered = {item.parent.parent for item in paths}
            for config in path.rglob("run_config.json"):
                if config.parent in covered:
                    continue
                metadata = json.loads(config.read_text())
                if all(metadata.get(key) is not None for key in ("molecule", "casci_energy", "hf_energy")):
                    paths.append(config)
            if not paths:
                parser.error(f"No saved snapshots or reference configurations in {path}")
            snapshots.update(paths)
    print(json.dumps(audit_files(snapshots), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

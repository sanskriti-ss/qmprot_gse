"""Check reference classification using synthetic metadata and no chemistry calls."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.casci_audit import compare, read_config, read_snapshot


class ReferenceAudit(unittest.TestCase):
    def setUp(self):
        self.archived = dict(geometry_sha256="abc", basis="toy", electrons=2, active_indices=[1, 2],
                             hf_ha=-1., models={
                                 "canonical": dict(casci_ha=-1.1, sector_energy_ha=-1.1),
                                 "natural": dict(casci_ha=-1.2, sector_energy_ha=-1.2)})
        prep = dict(active_electrons=2, active_indices=[1, 2], active_orbital_basis="natural",
                    geometry_sha256="abc", charge=0, spin=0, inactive_plus_nuclear_ha=-.8,
                    parent_identity_ha=-.6)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "toy.npz"
            np.savez(path, preparation=json.dumps(prep), dataset="toy", basis="toy",
                     n_qubits_active=4, n_qubits=2, cs_reduced=True, molecular_hf=-1., casci=-1.2)
            self.saved = read_snapshot(path)

    def test_projected_operator_uses_parent_reference(self):
        result = compare(self.saved, self.archived)
        self.assertEqual(result["status"], "consistent_with_catalog")
        self.assertAlmostEqual(result["comparisons"]["canonical"]["saved_minus_archived_mha"], -100.)
        self.assertEqual(result["inactive_plus_nuclear_ha"], -.8)
        self.assertEqual(result["parent_identity_ha"], -.6)

    def test_source_and_orbital_disagreement(self):
        for changes, status in [({"geometry_sha256": "other"}, "input_or_hf_mismatch"),
                                ({"orbital_basis": "canonical"}, "reference_mismatch"),
                                ({"casci_ha": -1.20001}, "reference_mismatch")]:
            self.assertEqual(compare(dict(self.saved, **changes), self.archived)["status"], status)

    def test_legacy_energy_match_is_insufficient(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "run_config.json"
            path.write_text(json.dumps(dict(molecule="toy", basis="toy", hf_energy=-1., casci_energy=-1.2)))
            result = compare(read_config(path), self.archived)
            self.assertEqual(result["status"], "insufficient_provenance")
            self.assertTrue(result["comparisons"]["natural"]["consistent"])

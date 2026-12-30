"""Synthetic paired scores only. No molecular inputs or solver calls."""
import unittest

from experiments.initialization_statistics import analyze, molecule_errors


class PairedStatistics(unittest.TestCase):
    def setUp(self):
        self.design = {"molecules": list("abcdef"), "opt-strategies": list("XYZ"), "n-trials": 5}
        self.rows = [dict(molecule=m, strategy=s, trial=t, casci_ha=-10,
                          final_ha=-10+i+(100 if t == 4 else 0), input_sha256=m)
                     for m in self.design["molecules"]
                     for i, s in enumerate(self.design["opt-strategies"]) for t in range(5)]

    def test_outlier_and_exact_sign_test(self):
        report = analyze(self.rows, self.design)
        self.assertEqual(report["friedman_statistic"], 12)
        pair = report["pairwise"][0]
        self.assertEqual(pair["bootstrap_95pct_ha"], [-1, -1])
        self.assertEqual(pair["sign_p"], 2/64)
        self.assertEqual(pair["holm_p"], 6/64)
        self.assertEqual(report, analyze(reversed(self.rows), self.design))

    def test_ties(self):
        report = analyze([dict(row, final_ha=-10) for row in self.rows], self.design)
        self.assertEqual(report["permutation_p"], 1)
        self.assertTrue(all(p["ties"] == 6 and p["holm_p"] == 1 for p in report["pairwise"]))

    def test_invalid_blocks(self):
        for rows in (self.rows[:-1], self.rows + self.rows[:1],
                     self.rows[:-1] + [dict(self.rows[-1], input_sha256="other")]):
            with self.assertRaises(ValueError):
                molecule_errors(rows, self.design)

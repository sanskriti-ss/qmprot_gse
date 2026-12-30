"""Paired analysis of the particle audit's six-qubit reduction.csv.

The endpoint is absolute error against parent CASCI, in Hartree. Repeated
optimizer starts estimate a typical fit for one molecule. They do not add
independent molecules. Inference assumes exchangeable strategy labels under
the global null and independent molecular blocks. The bootstrap describes
sensitivity to the composition of this cohort, not a chemical population.
"""
import argparse
import csv
import json
import math
from itertools import combinations, permutations
from pathlib import Path

import numpy as np

DESIGN = Path(__file__).resolve().parents[1] / "campaigns/particle_audit/03_six_qubit.json"
SEED = 42
RESAMPLES = 20000


def molecule_errors(rows, design):
    """Build a complete molecule-by-strategy matrix of median absolute errors."""
    molecules = design["molecules"]
    strategies = design["opt-strategies"]
    trials = range(design["n-trials"])
    cells = {}
    references = {}
    for row in rows:
        molecule = row["molecule"]
        key = molecule, row["strategy"], int(row["trial"])
        if molecule not in molecules or key[1] not in strategies or key[2] not in trials or key in cells:
            raise ValueError(f"Unexpected or duplicate trial {key}")
        casci = float(row["casci_ha"])
        error = abs(float(row["final_ha"]) - casci)
        reference = row["input_sha256"], casci
        if not reference[0] or references.setdefault(molecule, reference) != reference:
            raise ValueError(f"Mixed Hamiltonians or CASCI references for {molecule}")
        if not math.isfinite(error):
            raise ValueError(f"Invalid endpoint {key}")
        cells[key] = error
    if len(cells) != len(molecules) * len(strategies) * len(trials):
        raise ValueError("Incomplete molecule, strategy or trial coverage")
    return np.array([[np.median([cells[m, s, t] for t in trials]) for s in strategies]
                     for m in molecules])


def rank_test(errors, rng):
    """Permutation Friedman test using centered midranks for three strategies.

    The squared norm of rank sums is proportional to the Friedman statistic.
    Its tie correction is constant under within-molecule permutations.
    """
    if errors.shape[1] != 3:
        raise ValueError("Expected three initialization strategies")
    ranks = np.sign(errors[:, :, None] - errors[:, None, :]).sum(axis=2) / 2
    observed = np.square(ranks.sum(axis=0)).sum()
    denominator = np.square(ranks).sum()
    if denominator == 0:
        return 0.0, 1.0
    orders = np.array(list(permutations(range(3))))
    choices = rng.integers(len(orders), size=(RESAMPLES, len(errors)))
    shuffled = ranks[np.arange(len(errors))[None, :, None], orders[choices]]
    scores = np.square(shuffled.sum(axis=1)).sum(axis=1)
    p_value = (1 + np.count_nonzero(scores >= observed)) / (RESAMPLES + 1)
    return float(2 * observed / denominator), float(p_value)


def analyze(rows, design):
    errors = molecule_errors(rows, design)
    strategies = design["opt-strategies"]
    rng = np.random.default_rng(SEED)
    statistic, global_p = rank_test(errors, rng)
    # Keep each molecule's strategy results together during resampling.
    samples = rng.integers(len(errors), size=(RESAMPLES, len(errors)))
    pairs = []
    for left, right in combinations(range(3), 2):
        delta = errors[:, left] - errors[:, right]
        lower = int(np.count_nonzero(delta < 0))
        higher = int(np.count_nonzero(delta > 0))
        # Exact two-sided sign test excludes ties. All ties give p = 1.
        n = lower + higher
        tail = sum(math.comb(n, k) for k in range(min(lower, higher) + 1))
        interval = np.quantile(np.median(delta[samples], axis=1), [.025, .975])
        pairs.append(dict(left=strategies[left], right=strategies[right],
                          median_left_minus_right_ha=float(np.median(delta)),
                          bootstrap_95pct_ha=interval.tolist(), left_lower=lower,
                          left_higher=higher, ties=len(delta)-n, sign_p=min(1., 2 * tail / 2**n)))
    # Holm step-down adjustment controls family-wise error across all pairs.
    adjusted = 0.
    for index, pair in enumerate(sorted(pairs, key=lambda item: item["sign_p"])):
        adjusted = max(adjusted, (len(pairs)-index) * pair["sign_p"])
        pair["holm_p"] = min(1., adjusted)
    return dict(molecules=design["molecules"], strategies=strategies,
                trials_per_cell=design["n-trials"], median_absolute_error_ha=errors.tolist(),
                seed=SEED, resamples=RESAMPLES, friedman_statistic=statistic,
                permutation_p=global_p, pairwise=pairs,
                interpretation="Negative paired differences favor the left strategy. Intervals are pointwise.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Existing particle audit reduction.csv")
    args = parser.parse_args()
    with args.csv.open(newline="") as stream:
        report = analyze(csv.DictReader(stream), json.loads(DESIGN.read_text())["args"])
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

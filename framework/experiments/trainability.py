# ABOUTME: Measures adaptive and hardware-efficient trainability at declared parameter targets.
# ABOUTME: Records optimizer costs, accuracy crossings and single- and multi-molecule results.
"""
Experiment 3 -- Trainability at matched parameter counts
========================================================

Question
--------
For a fixed VQE problem, how does the trainability of an *adaptive*
ansatz (ADAPT-VQE) compare to that of a *fixed* hardware-efficient
ansatz when both ansatze use the same number of variational parameters?

We pre-choose target parameter counts (default ``10, 50, 100``) and run:

* **Qubit-ADAPT-VQE** with ``max_operators = target_n_params``.  Grows
  the ansatz one Pauli rotation at a time, picking the operator with
  the largest energy gradient from the qubit pool.  We default to
  qubit-ADAPT (rather than the simpler ``adapt_vqe`` with RY+CNOT
  approximations) because the simplified gates give zero finite-
  difference gradient at theta=0 by parameterisation symmetry.
* **HardwareEfficientVQE** at the smallest ``n_layers`` that yields
  ``>= target_n_params`` parameters.  Defaults to number-preserving exchange gates on
  unreduced occupation qubits. Select RY to replay the historical baseline.

With the default ``cs_target_qubits=None``, ADAPT starts from the
molecular HF determinant. Under contextual reduction the projected
reference can already be stationary for the selected operator pool.

Comparison metric
-----------------
Both algorithms receive the same energy-evaluation budget (default 2000).
Qubit-ADAPT's gradient screening counts toward that budget.  Neither run
stops when it reaches chemical accuracy.  The trace still records the first
evaluation at which the error vs CASCI crosses 100 mHa, 10 mHa, and
chemical accuracy (1.6 mHa).  A run that never crosses is censored: the
report says it did not reach the threshold within the shared budget.

Every evaluation's energy is recorded by
:class:`experiments._common.CostEvalCounter`, so the first evaluation at
which ``abs(E - E_CASCI) <= threshold`` is read off exactly. The first
evaluation at or below HF (within the recorded tolerance) is a separate milestone. A run that never
reaches a threshold is *censored*: it is reported as ``reached=False`` with
its spent budget as a lower bound (``> N evals``), never as a cost.

Counting rules: ``n_cost_evals`` = energy evaluations requested by the
optimiser / ADAPT gradient screening (the quantity hardware would pay for).
The bookkeeping re-evaluation done by ``BaseVQE.callback`` is excluded
(reported separately as ``n_callback_evals``).

Parameter-count matching
------------------------
ADAPT grows exactly one parameter per operator, so ``target_n_params`` is
met exactly unless it stops early (``param_match=stopped_early``: pool
exhausted / gradient below threshold).  Hardware-efficient VQE normally
has ``n_qubits * rotations * (layers + 1)`` parameters, which rarely equals
the target; by default we now freeze the surplus rotation slots at 0
(``--he-param-match exact``) so the variational parameter count equals the
target.  ``--he-param-match round_up`` restores the old behaviour
(``param_match=rounded_up``).  Both ``target_n_params`` and
``actual_n_params`` are written to every CSV row and plot label.

What we measure (per (target_n_params, algorithm) pair)
------------------------------------------------------

* ``actual_n_params``  -- the realised parameter count (+ ``param_match``).
* ``n_outer_iters``    -- algorithm-reported iterations (operators for
  ADAPT, COBYLA outer iters for HW-efficient).
* ``n_cost_evals``     -- the *true* number of optimiser-requested evaluations.
* ``n_reused_reference_probes`` -- first-screen calls answered from an earlier target on the same molecule.
* ``evals_to_<thr>``   -- evaluations to first reach ``thr`` (blank = never).
* ``runtime_seconds``  -- elapsed fit time in sweep order. Run one target per invocation for independent timings.
* ``final_energy``     -- energy of the finished search, not a point where
  the run was cut for reaching chemical accuracy.  Hardware-efficient uses
  the energy the optimiser returns.  Qubit-ADAPT uses the energy of the
  last operator whose re-optimization finished.  The first crossing of
  chemical accuracy is ``evals_to_1.6mHa``, read from the trace.
* ``error_vs_casci``   -- ``final_energy - CASCI`` (positive when above CI).
* ``hf_error_vs_casci`` / ``hf_within_chem_acc`` -- the free HF baseline; if
  HF already meets chemical accuracy the molecule cannot rank ansaetze.
* ``convergence_history`` -- the algorithm's own convergence trace
  (interpretation differs: ADAPT logs energy after each operator
  addition; HW-efficient logs energy after each COBYLA outer iteration).

Outputs
-------
Single-molecule mode:
``framework/experiments/results/trainability/<timestamp>_<molecule>_comparison/``

* ``run_config.json``
* ``results.csv``                  -- one row per (target, algorithm) with first target crossings
  for all objective evaluations, accepted states, and displaced pool probes.
* ``endpoints.jsonl``              -- refitted generators, angles, replayed energies and sector diagnostics.
* ``model_reference.json``         -- model ground energy and minimum possible absolute CASCI error bound.
* ``convergence_traces.csv``       -- long-format energy traces.
* ``eval_traces.csv``              -- best-error-so-far vs evaluation index.
* ``cost_to_accuracy.png``         -- evals to reach each accuracy (censored runs marked).
* ``error_vs_cost.png``            -- accuracy-vs-cost curves.
* ``cost_evals_vs_params.png``     -- bars of n_cost_evals per algorithm.
* ``final_energy_vs_params.png``   -- final energy reached per algorithm.
* ``runtime_vs_params.png``        -- wall time per algorithm.
* ``cost_to_accuracy_report.md``   -- plain-language summary table.

All-molecules mode (``--all-molecules``):
``framework/experiments/results/trainability/<timestamp>_all_molecules_comparison/``

* one per-molecule subfolder with the same outputs as above
* ``all_molecules_results.csv``
* ``all_molecules_convergence_traces.csv``
* ``all_molecules_cost_evals_vs_params.png`` -- one chart with all molecules
* ``all_molecules_cost_to_accuracy.png`` / ``..._summary.csv`` / ``cost_to_accuracy_report.md``
* ``batch_manifest.json``

Run as a script
---------------
::

    python -m experiments.trainability \\
        --molecule water --param-targets 10 50 100 --he-eval-budget 3000

    python -m experiments.trainability \
        --all-molecules --param-targets 10 50 100 --he-eval-budget 3000

    # Re-analyse an older run (final-energy-only data -> bounds):
    python -m experiments.trainability --analyze-existing <results_dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_FW_DIR = Path(__file__).resolve().parent.parent
if str(_FW_DIR) not in sys.path:
    sys.path.insert(0, str(_FW_DIR))

from algorithms import get_algorithm  # noqa: E402

from experiments.provenance import framework_source, record_runtime, save_problem
from experiments.endpoint_sector import model_reference, summarize_endpoint
from experiments import cost_to_accuracy as cta  # noqa: E402
from core.base_vqe import EvaluationBudgetExhausted, is_bayesian_optimizer  # noqa: E402
from core.hf_verification import compute_hf_energy_pennylane
from experiments._common import (  # noqa: E402
    ACCURACY_LADDER_HA,
    AccuracyReached,
    CHEMICAL_ACCURACY_HA,
    CostEvalCounter,
    DATASETS2_DIR,
    geometry_sha256,
    HF_TOLERANCE_HA,
    LoadedHamiltonian,
    he_layers_for_target_params,
    load_small_hamiltonian,
    make_backend_config,
    make_run_dir,
    sample_initial_parameters,
    threshold_label,
    validate_study_axes,
)

logger = logging.getLogger(__name__)


DEFAULT_PARAM_TARGETS: Tuple[int, ...] = (10, 50, 100)
DEFAULT_ALGORITHMS: Tuple[str, ...] = ("qubit_adapt_vqe", "hardware_efficient_vqe")
DEFAULT_GRADIENT_THRESHOLD: float = 1e-8
DEFAULT_HE_EVAL_BUDGET: int = 2000


# ──────────────────────────────────────────────────────────────────────────
# Result containers
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class TrainabilityRow:
    algorithm: str
    target_n_params: int
    actual_n_params: int
    n_outer_iters: int          # algorithm-reported iterations
    n_cost_evals: int           # optimiser-requested energy evaluations
    runtime_seconds: float
    final_energy: float
    error_vs_casci: float
    converged_below_threshold: Optional[bool]  # adaptive pool gradient criterion
    convergence_history: List[float] = field(default_factory=list)
    notes: str = ""
    # -- parameter matching ------------------------------------------------
    param_match: str = ""             # exact | rounded_up | stopped_early
    # -- cost to reach a fixed accuracy -------------------------------------
    n_callback_evals: int = 0         # bookkeeping evals, NOT in n_cost_evals
    n_reused_reference_probes: int = 0
    eval_budget: int = 0              # evaluation cap given to the optimiser (0 = none)
    best_error_vs_casci: float = float("nan")   # lowest energy seen - CASCI
    best_abs_error_vs_casci: float = float("nan")
    hf_error_vs_casci: float = float("nan")     # E_HF - E_CASCI
    evals_to_hf: Optional[int] = None
    # threshold label (e.g. '1.6mHa') -> first eval reaching it, None = never
    evals_to_threshold: Dict[str, Optional[int]] = field(default_factory=dict)
    # (evaluation, lowest signed error, closest absolute error), including each improvement
    error_trace: List[Tuple[int, float, float]] = field(default_factory=list)
    stopped_at_accuracy: bool = False
    init_label: str = ""
    # True for rows rebuilt from final-energy-only data: ``evals_to_threshold``
    # values are then UPPER bounds (run total) rather than exact first hits.
    bounds_only: bool = False
    optimizer_success: Optional[bool] = None
    stop_reason: str = ""
    accepted_evals_to: Dict[str, Optional[int]] = field(default_factory=dict)
    probe_evals_to: Dict[str, Optional[int]] = field(default_factory=dict)
    endpoint: dict = field(default_factory=dict)
    operator_ground_energy: Optional[float] = None
    error_vs_operator_ground: Optional[float] = None
    hf_energy: Optional[float] = None
    casci_energy: Optional[float] = None
    # Completed pool displacements charged to the shared objective budget.
    # None denotes an older export without phase accounting.
    n_screening_evals: Optional[int] = None


@dataclass
class TrainabilityConfig:
    molecule: str
    basis: str
    cs_target_qubits: Optional[int]
    algorithms: Tuple[str, ...]
    param_targets: Tuple[int, ...]
    optimizer: str
    max_iterations: int
    convergence_threshold: float
    adapt_gradient_threshold: float
    qubit_adapt_max_gradient_candidates: Optional[int]
    he_rotation_gates: str
    random_seed: int
    n_qubits_active: int
    n_qubits_final: int
    casci_energy: Optional[float]
    hf_energy: Optional[float]
    encoded_reference_energy: Optional[float]
    he_param_match: str = "exact"
    he_eval_budget: int = DEFAULT_HE_EVAL_BUDGET
    he_init_strategy: str = "small_random"
    he_hf_init: bool = True
    he_stop_at_accuracy: bool = False
    geometry_sha256: str = ""
    accuracy_thresholds_ha: Tuple[float, ...] = ACCURACY_LADDER_HA
    hf_tolerance_ha: float = HF_TOLERANCE_HA


def _fill_accuracy_metrics(
    row: TrainabilityRow,
    counter: CostEvalCounter,
    loaded: LoadedHamiltonian,
    thresholds: Sequence[float] = ACCURACY_LADDER_HA,
) -> None:
    """Populate the cost-to-accuracy fields of ``row`` from a finished counter."""
    casci = loaded.casci_energy
    hf = loaded.hf_energy
    row.hf_energy = hf
    row.casci_energy = casci
    row.n_cost_evals = int(counter.count)
    row.n_callback_evals = int(counter.callback_evals)
    if hf is not None and casci is not None:
        row.hf_error_vs_casci = float(hf - casci)
    if hf is not None:
        row.evals_to_hf = counter.evals_to_reach(hf + HF_TOLERANCE_HA)
    if casci is None or not counter.energies:
        return
    errors = np.asarray(counter.energies) - casci
    lowest = np.minimum.accumulate(errors)
    closest = np.minimum.accumulate(np.abs(errors))
    row.best_error_vs_casci = float(lowest[-1])
    row.best_abs_error_vs_casci = float(closest[-1])
    keep = np.r_[True, (np.diff(lowest) < 0) | (np.diff(closest) < 0)]
    keep[-1] = True
    row.error_trace = [(int(i) + 1, float(lowest[i]), float(closest[i])) for i in np.flatnonzero(keep)]
    for tolerance in thresholds:
        hits = np.flatnonzero(closest <= tolerance)
        row.evals_to_threshold[threshold_label(tolerance)] = int(hits[0]) + 1 if hits.size else None


# ──────────────────────────────────────────────────────────────────────────
# Per-algorithm runners
# ──────────────────────────────────────────────────────────────────────────

class StateAttainment:
    """First crossings of molecular targets by retained states and displaced pool probes."""

    def __init__(self, loaded):
        self.loaded = loaded
        self.thresholds = {"hf": None, **{threshold_label(t): t for t in ACCURACY_LADDER_HA}}
        self.accepted = dict.fromkeys(self.thresholds)
        self.probes = dict.fromkeys(self.thresholds)
        self.states = []

    def crossings(self, counts, index, energy):
        hits = []
        for label, tolerance in self.thresholds.items():
            if counts[label] is not None:
                continue
            if label == "hf":
                reached = self.loaded.hf_energy is not None and energy <= self.loaded.hf_energy + HF_TOLERANCE_HA
            else:
                reached = self.loaded.casci_energy is not None and abs(energy - self.loaded.casci_energy) <= tolerance
            if reached:
                counts[label] = index
                hits.append(label)
        return hits

    def accept(self, index, energy, kind, parameters, operators=None):
        hits = self.crossings(self.accepted, index, energy)
        state = dict(eval_index=index, energy=float(energy), kind=kind)
        if hits or kind != "incumbent":
            state["parameters"] = np.asarray(parameters, dtype=float).tolist()
        if hits:
            state["first_crossings"] = hits
        if operators is not None:
            state["selected_operators"] = list(operators)
        self.states.append(state)


def _record_endpoint(row, loaded, solver, parameters, attainment, settings):
    diagnostics = summarize_endpoint(loaded, solver, parameters)
    if not np.isclose(diagnostics["rescored_energy"], row.final_energy, rtol=0, atol=1e-8):
        raise ValueError(f"{row.algorithm} endpoint does not reproduce its reported energy")
    selected = [int(i) for i in getattr(solver, "selected_operators", ())]
    for state in attainment.states:
        if "parameters" not in state:
            continue
        state_selected = state.get("selected_operators")
        if (state_selected is None or state_selected == selected) and np.array_equal(state["parameters"], parameters):
            measured = diagnostics
        else:
            measured = summarize_endpoint(loaded, solver, state["parameters"], state_selected)
        if not np.isclose(measured["rescored_energy"], state["energy"], rtol=0, atol=1e-8):
            raise ValueError(f"{row.algorithm} accepted state does not reproduce its recorded energy")
        state["rescored_energy"] = measured["rescored_energy"]
        state["wrong_electron_probability"] = measured["wrong_electron_probability"]
    row.accepted_evals_to = attainment.accepted
    row.probe_evals_to = attainment.probes
    row.endpoint = dict(parameters=np.asarray(parameters, dtype=float).tolist(),
                        selected_operators=selected,
                        generators=[solver.operator_pool[i] for i in selected],
                        settings=settings, reported_energy=row.final_energy,
                        stop_reason=row.stop_reason, accepted_states=attainment.states, **diagnostics)


def _run_adapt_at_target(
    loaded: LoadedHamiltonian,
    *,
    algorithm: str,
    target_n_params: int,
    gradient_threshold: float,
    qubit_adapt_max_gradient_candidates: Optional[int],
    optimizer: str,
    max_iterations: int,
    convergence_threshold: float,
    random_seed: int,
    eval_budget: int = DEFAULT_HE_EVAL_BUDGET,
    reference_probes: Optional[dict] = None,
) -> TrainabilityRow:
    """Run an adaptive VQE capped at ``target_n_params`` operators and at
    ``eval_budget`` energy evaluations.

    Gradient screening counts toward the budget.  The run also stops early
    when the pool is exhausted or the largest gradient falls below
    ``gradient_threshold``.  The evaluations still left are divided across
    the operators still needed.  ``max_iterations`` is only a ceiling on
    one inner re-optimization, used when that share would be larger.
    """
    if algorithm not in ("adapt_vqe", "qubit_adapt_vqe"):
        raise ValueError(
            f"_run_adapt_at_target only supports 'adapt_vqe' or "
            f"'qubit_adapt_vqe'; got {algorithm!r}"
        )
    AlgorithmCls = get_algorithm(algorithm)
    bc = make_backend_config(loaded.hamiltonian.n_qubits)
    algo_kwargs = {}
    if algorithm == "qubit_adapt_vqe" and qubit_adapt_max_gradient_candidates is not None:
        algo_kwargs["max_gradient_candidates"] = qubit_adapt_max_gradient_candidates

    counter = CostEvalCounter(max_evals=eval_budget)
    attainment = StateAttainment(loaded)
    initial_energy = float(compute_hf_energy_pennylane(loaded.hamiltonian))
    attainment.accept(0, initial_energy, "encoded_reference", [], [])

    screening_evals = 0

    def record_probe(energy):
        """Count each completed displacement, including a partial final pair.

        Cached first-screen probes still consume logical budget. The callback
        fires only after a successful call, so rejected requests cost nothing.
        """
        nonlocal screening_evals
        screening_evals += 1
        attainment.crossings(attainment.probes, counter.count, energy)

    def operator_fit(solver, energy):
        attainment.accept(counter.count, energy, "operator_fit", solver.parameters,
                          [int(i) for i in solver.selected_operators])

    vqe = AlgorithmCls(
        loaded.hamiltonian,
        on_pool_probe=record_probe,
        on_operator_fit=operator_fit,
        max_operators=target_n_params,
        gradient_threshold=gradient_threshold,
        optimizer=optimizer,
        max_iterations=max_iterations,
        convergence_threshold=convergence_threshold,
        random_seed=random_seed,
        backend_config=bc,
        **algo_kwargs,
    )

    reused = 0
    if (reference_probes is not None and bc.n_shots == 0 and not bc.is_noisy
            and bc.device_name in ("lightning.qubit", "default.qubit")):
        from core.pauli_measurement import lightning_thread_count

        evaluate = vqe.cost_function
        threads = lightning_thread_count() if bc.device_name == "lightning.qubit" else None

        def evaluate_probe(parameters):
            nonlocal reused
            if vqe.parameters.size or len(vqe.selected_operators) != 1:
                return evaluate(parameters)
            if vqe.device.name == "lightning.qubit" and (threads is None or threads() != 1):
                return evaluate(parameters)
            # The pool is displaced from the encoded reference before the first operator is accepted.
            vector = np.asarray(parameters)
            generator = vqe.operator_pool[vqe.selected_operators[0]]
            key = (vqe.device.name, generator, vector.dtype.str, vector.tobytes())
            if key in reference_probes:
                reused += 1
            else:
                reference_probes[key] = evaluate(parameters)
            return reference_probes[key]

        vqe.cost_function = evaluate_probe
    counter.attach(vqe)
    t0 = time.time()
    try:
        result = vqe.run()
    finally:
        counter.detach(vqe)
    runtime = time.time() - t0

    history = list(result.convergence_history)
    final_e = float(history[-1]) if history else float(result.calculated_energy)
    if not np.isfinite(final_e) and int(result.n_parameters) == 0:
        # The screen exhausted the budget before an operator was accepted.
        # Score the initial ket against the actual operator for the endpoint.
        final_e = initial_energy
    casci = loaded.casci_energy if loaded.casci_energy is not None else float("nan")

    limited = (result.metadata or {}).get("evaluation_budget")
    notes = ""
    if limited:
        notes = (
            f"shared evaluation budget {eval_budget} exhausted during {limited}; "
            f"{result.n_parameters} operators fully optimized "
            f"(target={target_n_params})"
        )
        logger.info(notes)
    elif (result.metadata or {}).get("stopped_on_sample"):
        notes = (f"{algorithm} stopped at {result.n_parameters} ops (target={target_n_params}); "
                 "the sampled gradients did not justify growth. Other candidates were untested.")
        logger.info(notes)
    elif result.n_parameters < target_n_params:
        notes = (
            f"{algorithm} terminated early at {result.n_parameters} ops "
            f"(target={target_n_params}); pool exhausted or gradient below threshold"
        )
        logger.info(notes)

    if algorithm == "adapt_vqe":
        notes = (notes + " " + vqe.description).strip()

    row = TrainabilityRow(
        algorithm=algorithm,
        target_n_params=target_n_params,
        actual_n_params=int(result.n_parameters),
        n_outer_iters=int(result.n_iterations),
        n_cost_evals=int(counter.count),
        n_reused_reference_probes=reused,
        n_screening_evals=screening_evals,
        runtime_seconds=runtime,
        final_energy=final_e,
        error_vs_casci=final_e - casci,
        converged_below_threshold=bool(result.converged),
        convergence_history=history,
        notes=notes,
        param_match=(
            "exact" if int(result.n_parameters) == target_n_params else "stopped_early"
        ),
        eval_budget=eval_budget,
        init_label="HF reference",
    )
    row.stop_reason = (f"evaluation budget during {limited}" if limited else
                       "sampled gradients below threshold" if result.metadata.get("stopped_on_sample") else
                       "pool gradients below threshold" if result.converged else "operator target reached")
    _fill_accuracy_metrics(row, counter, loaded)
    settings = dict(max_operators=target_n_params, gradient_threshold=gradient_threshold,
                    random_seed=random_seed, optimizer=optimizer, max_iterations=max_iterations)
    if algorithm == "adapt_vqe":
        settings["excitation_implementation"] = vqe.excitation_implementation
    _record_endpoint(row, loaded, vqe, result.optimal_parameters, attainment, {**settings, **algo_kwargs})
    return row


def _run_he_at_target(
    loaded: LoadedHamiltonian,
    *,
    target_n_params: int,
    optimizer: str,
    max_iterations: int,
    convergence_threshold: float,
    random_seed: int,
    rotation_gates: str = "RY",
    param_match: str = "exact",
    eval_budget: int = DEFAULT_HE_EVAL_BUDGET,
    init_strategy: str = "small_random",
    hf_init: bool = True,
    stop_at_accuracy: bool = False,
) -> TrainabilityRow:
    """Run HardwareEfficientVQE with ``target_n_params`` parameters.

    ``param_match='exact'`` freezes the surplus rotation slots of the
    smallest sufficient depth so the variational parameter count equals the
    target; ``'round_up'`` keeps every slot (legacy behaviour).

    The optimiser gets ``eval_budget`` energy evaluations, the same cap the
    adaptive run uses.  The budget is not increased to fit the parameter
    count.  ``stop_at_accuracy`` ends the run at chemical accuracy; the
    default leaves it off so the final energy and the first crossing of
    1.6 mHa come from the same uninterrupted trace.
    """
    if rotation_gates == "exchange" and loaded.cs_reduced:
        raise ValueError("Exchange requires occupation qubits before contextual reduction")
    if param_match not in ("exact", "round_up"):
        raise ValueError(f"param_match must be 'exact' or 'round_up', got {param_match!r}")
    n_layers, slots = he_layers_for_target_params(
        loaded.hamiltonian.n_qubits,
        target_n_params,
        rotation_gates=rotation_gates,
        minimum_layers=1,  # always one entangling layer minimum
    )
    exact = param_match == "exact"
    n_free = target_n_params if exact else slots

    budget = int(eval_budget)
    if budget < 1:
        raise ValueError(f"eval_budget must be >= 1, got {eval_budget}")
    budget_note = ""
    if str(optimizer).upper() == "COBYLA" and budget < n_free + 1:
        budget_note = (
            f"; budget {budget} is below n_params+1={n_free + 1}, so COBYLA "
            "cannot take a step along every parameter"
        )
        logger.warning("HE target=%d: %s", target_n_params, budget_note.lstrip("; "))

    AlgorithmCls = get_algorithm("hardware_efficient_vqe")
    bc = make_backend_config(loaded.hamiltonian.n_qubits)
    vqe = AlgorithmCls(
        loaded.hamiltonian,
        n_layers=n_layers,
        rotation_gates=rotation_gates,
        max_free_parameters=target_n_params if exact else None,
        prepare_hf=hf_init,
        optimizer=optimizer,
        max_iterations=budget,
        convergence_threshold=convergence_threshold,
        random_seed=random_seed,
        backend_config=bc,
    )
    vqe.build_ansatz()
    theta0 = sample_initial_parameters(
        int(vqe.n_parameters), strategy=init_strategy,
        rng=np.random.default_rng(random_seed),
    )

    casci = loaded.casci_energy
    stop_within = (casci, CHEMICAL_ACCURACY_HA) if stop_at_accuracy and casci is not None else None
    attainment = StateAttainment(loaded)
    incumbent_energy = float("inf")
    incumbent_parameters = last_parameters = None
    bayesian = is_bayesian_optimizer(optimizer)

    def observe(index, parameters, energy, callback):
        nonlocal incumbent_energy, incumbent_parameters, last_parameters
        if not callback and stop_within is not None and abs(energy - stop_within[0]) <= stop_within[1]:
            last_parameters = np.array(parameters, dtype=float, copy=True)
        if callback or index == 1 or (bayesian and energy < incumbent_energy):
            incumbent_energy = energy
            incumbent_parameters = np.array(parameters, dtype=float, copy=True)
            kind = "initial" if index == 1 and not callback else "incumbent"
            attainment.accept(index, energy, kind, parameters)

    counter = CostEvalCounter(stop_within=stop_within, max_evals=budget, observe_energy=observe)
    counter.attach(vqe)
    stopped = False
    budget_hit = False
    optimal_energy = None
    t0 = time.time()
    try:
        parameters, optimal_energy = vqe.optimize(initial_parameters=theta0)
    except AccuracyReached:
        stopped = True
    except EvaluationBudgetExhausted:
        # COBYLA's own maxiter is the same budget.  This catches a solver
        # that requests one evaluation past that count.
        budget_hit = True
    finally:
        counter.detach(vqe)
    runtime = time.time() - t0

    history = list(vqe.convergence_history)
    if stopped:
        # The accuracy stop raises inside the crossing evaluation, so
        # ``optimize`` does not return.  That crossing energy is the one
        # the optional early stop is defined to report.
        parameters, final_e = last_parameters, counter.energies[-1]
    elif budget_hit or optimal_energy is None:
        parameters, final_e = incumbent_parameters, incumbent_energy
    else:
        final_e = float(optimal_energy)
    casci_f = casci if casci is not None else float("nan")

    notes = (
        f"n_layers={n_layers}, rotation_gates={rotation_gates}, "
        f"actual_n_params={vqe.n_parameters} (target={target_n_params}, "
        f"{slots} rotation slots), eval_budget={budget}{budget_note}"
    )
    if stopped:
        notes += "; stopped at chemical accuracy"
    if budget_hit:
        notes += "; stopped at the shared evaluation budget"

    row = TrainabilityRow(
        algorithm="hardware_efficient_vqe",
        n_screening_evals=0,
        target_n_params=target_n_params,
        actual_n_params=int(vqe.n_parameters),
        n_outer_iters=int(vqe.iteration_count),
        n_cost_evals=int(counter.count),
        runtime_seconds=runtime,
        final_energy=final_e,
        error_vs_casci=final_e - casci_f,
        converged_below_threshold=None,
        convergence_history=history,
        notes=notes,
        param_match="exact" if int(vqe.n_parameters) == target_n_params else "rounded_up",
        eval_budget=budget,
        stopped_at_accuracy=stopped,
        init_label=f"{init_strategy}{'+HF' if hf_init else ''}",
    )
    row.optimizer_success = vqe.optimizer_outcome.get("optimizer_success")
    row.stop_reason = ("chemical accuracy" if stopped else "shared evaluation budget" if budget_hit else
                       vqe.optimizer_outcome["optimizer_message"])
    endpoint_kind = ("crossing_at_accuracy" if stopped else "last_incumbent_at_budget" if budget_hit
                     else "optimizer_return")
    attainment.accept(counter.count, final_e, endpoint_kind, parameters)
    _fill_accuracy_metrics(row, counter, loaded)
    settings = dict(n_layers=n_layers, rotation_gates=rotation_gates, prepare_hf=hf_init,
                    max_free_parameters=target_n_params if exact else None, random_seed=random_seed,
                    optimizer=optimizer, max_iterations=budget)
    _record_endpoint(row, loaded, vqe, parameters, attainment, settings)
    return row


# ──────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────

def run_trainability(
    molecule: str = "water",
    basis: str = "sto-3g",
    cs_target_qubits: Optional[int] = None,
    algorithms: Tuple[str, ...] = DEFAULT_ALGORITHMS,
    param_targets: Tuple[int, ...] = DEFAULT_PARAM_TARGETS,
    adapt_gradient_threshold: float = DEFAULT_GRADIENT_THRESHOLD,
    qubit_adapt_max_gradient_candidates: Optional[int] = None,
    optimizer: str = "COBYLA",
    max_iterations: int = 500,
    convergence_threshold: float = 1e-10,
    he_rotation_gates: str = "exchange",
    random_seed: int = 42,
    output_dir: Optional[Path] = None,
    save_plots: bool = True,
    he_param_match: str = "exact",
    he_eval_budget: int = DEFAULT_HE_EVAL_BUDGET,
    he_init_strategy: str = "small_random",
    he_hf_init: bool = True,
    he_stop_at_accuracy: bool = False,
) -> Dict[str, object]:
    """Run the full trainability comparison.

    ``he_eval_budget`` is the shared energy-evaluation cap.  Qubit-ADAPT
    screening and hardware-efficient optimisation both stop at that count.
    ``he_stop_at_accuracy`` is off: chemical accuracy is recorded from the
    trace and does not end the run.  See the module docstring.

    Returns a dict with keys ``"config"``, ``"rows"``, ``"output_dir"``.
    """
    validate_study_axes(algorithms=algorithms, param_targets=param_targets)
    loaded = load_small_hamiltonian(
        molecule=molecule, basis=basis, cs_target_qubits=cs_target_qubits,
    )
    reference_summary = model_reference(loaded)

    cfg = TrainabilityConfig(
        he_stop_at_accuracy=he_stop_at_accuracy, geometry_sha256=loaded.preparation["geometry_sha256"],
        molecule=molecule, basis=basis,
        cs_target_qubits=cs_target_qubits,
        algorithms=tuple(algorithms),
        param_targets=tuple(param_targets),
        optimizer=optimizer,
        max_iterations=max_iterations,
        convergence_threshold=convergence_threshold,
        adapt_gradient_threshold=adapt_gradient_threshold,
        qubit_adapt_max_gradient_candidates=qubit_adapt_max_gradient_candidates,
        he_rotation_gates=he_rotation_gates,
        random_seed=random_seed,
        n_qubits_active=loaded.n_qubits_active,
        n_qubits_final=loaded.n_qubits_final,
        casci_energy=loaded.casci_energy,
        hf_energy=loaded.hf_energy,
        encoded_reference_energy=loaded.encoded_reference_energy,
        he_param_match=he_param_match,
        he_eval_budget=he_eval_budget,
        he_init_strategy=he_init_strategy,
        he_hf_init=he_hf_init,
    )

    out_dir = output_dir or make_run_dir(
        "trainability", molecule, "comparison",
    )
    record_runtime(out_dir)
    save_problem(loaded, Path(out_dir) / "inputs")
    (Path(out_dir) / "model_reference.json").write_text(json.dumps(reference_summary, indent=2, allow_nan=False) + "\n")
    logger.info("Output dir: %s", out_dir)

    # Only relevant for ``he_param_match='round_up'``: different targets can
    # round up to the same ansatz (e.g. 5 and 10 both -> 24 parameters), so
    # HE rows are cached by actual_n_params and re-used instead of re-run.
    he_cache: Dict[int, TrainabilityRow] = {}
    reference_probes = {name: {} for name in algorithms} if len(param_targets) > 1 else {}
    if int(he_eval_budget) < 1:
        raise ValueError(f"he_eval_budget must be >= 1, got {he_eval_budget}")

    rows: List[TrainabilityRow] = []
    failures = []
    for target in param_targets:
        for algo in algorithms:
            logger.info(
                "[trainability] target=%d  algo=%s", target, algo,
            )
            try:
                if algo in ("adapt_vqe", "qubit_adapt_vqe"):
                    row = _run_adapt_at_target(
                        loaded,
                        algorithm=algo,
                        target_n_params=target,
                        gradient_threshold=adapt_gradient_threshold,
                        qubit_adapt_max_gradient_candidates=qubit_adapt_max_gradient_candidates,
                        optimizer=optimizer,
                        max_iterations=max_iterations,
                        convergence_threshold=convergence_threshold,
                        random_seed=random_seed,
                        eval_budget=he_eval_budget,
                        reference_probes=reference_probes.get(algo),
                    )
                elif algo == "hardware_efficient_vqe":
                    n_layers, actual = he_layers_for_target_params(
                        loaded.hamiltonian.n_qubits, target,
                        rotation_gates=he_rotation_gates, minimum_layers=1,
                    )
                    if he_param_match == "round_up" and actual in he_cache:
                        prior = he_cache[actual]
                        logger.info(
                            "HE at target=%d would round to actual=%d, "
                            "matching a previous target=%d run -- reusing "
                            "those numbers and noting the duplicate.",
                            target, actual, prior.target_n_params,
                        )
                        row = replace(
                            prior,
                            target_n_params=target,
                            convergence_history=list(prior.convergence_history),
                            error_trace=list(prior.error_trace),
                            evals_to_threshold=dict(prior.evals_to_threshold),
                            notes=(
                                f"REUSED: HE n_layers={n_layers} gives "
                                f"actual={actual} which matches target="
                                f"{prior.target_n_params}.  No new run."
                            ),
                        )
                    else:
                        row = _run_he_at_target(
                            loaded,
                            target_n_params=target,
                            optimizer=optimizer,
                            max_iterations=max_iterations,
                            convergence_threshold=convergence_threshold,
                            random_seed=random_seed,
                            rotation_gates=he_rotation_gates,
                            param_match=he_param_match,
                            eval_budget=he_eval_budget,
                            init_strategy=he_init_strategy,
                            hf_init=he_hf_init,
                            stop_at_accuracy=he_stop_at_accuracy,
                        )
                        he_cache[row.actual_n_params] = row
                else:
                    raise ValueError(
                        f"Algorithm {algo!r} not supported by trainability "
                        "experiment.  Currently only 'adapt_vqe', "
                        "'qubit_adapt_vqe' and 'hardware_efficient_vqe' have "
                        "a defined parameter-target translation."
                    )
                rows.append(row)
                reached = row.evals_to_threshold.get(threshold_label(CHEMICAL_ACCURACY_HA))
                logger.info(
                    "[trainability] result: target=%d actual=%d (%s)  evals=%d  "
                    "err_vs_CASCI=%.3f mHa  chem.acc reached: %s",
                    row.target_n_params, row.actual_n_params, row.param_match,
                    row.n_cost_evals, row.error_vs_casci * 1e3,
                    f"after {reached} evals" if reached else "NO (censored)",
                )
            except Exception as exc:
                failures.append(f"{algo} at target {target}: {exc}")
                logger.exception("Failed for target=%d algo=%s: %s", target, algo, exc)

    ground = reference_summary["operator_ground_energy"]
    for row in rows:
        row.operator_ground_energy = ground
        row.error_vs_operator_ground = None if ground is None else row.final_energy - ground
    _save_outputs(cfg, rows, out_dir, save_plots=save_plots, reference_summary=reference_summary)
    if failures:
        raise RuntimeError("Incomplete trainability results: " + "; ".join(failures))
    inventory = _artifact_hashes(Path(out_dir), molecule, save_plots)
    marker = Path(out_dir) / "completed_artifacts.json"
    pending = marker.with_suffix(".tmp")
    pending.write_text(json.dumps(inventory, indent=2) + "\n")
    pending.replace(marker)

    return {
        "config": cfg, "rows": rows, "output_dir": out_dir,
        "model_reference": reference_summary,
    }


def discover_trainability_molecules(
    molecules: Optional[Sequence[str]] = None,
) -> List[str]:
    """Resolve molecule IDs for trainability runs.

    Both plain ``.h5`` and compressed ``.h5.gz`` geometry files are accepted.
    If ``molecules`` is provided, duplicates are removed while preserving
    order. Otherwise, all valid datasets2 molecule folders are discovered.
    """
    from active_space_truncation.geometry import load_geometry_from_h5

    if molecules:
        validate_study_axes(molecules=molecules)
        deduped: List[str] = []
        seen = set()
        for mol in molecules:
            if mol not in seen:
                deduped.append(mol)
                seen.add(mol)
        candidates = deduped
    else:
        if not DATASETS2_DIR.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {DATASETS2_DIR}")

        candidates = sorted(
            p.name
            for p in DATASETS2_DIR.iterdir()
            if p.is_dir() and any(
                (p / f"{p.name}{suffix}").is_file()
                for suffix in (".h5", ".h5.gz")
            )
        )

    discovered: List[str] = []
    skipped: List[str] = []
    for mol in candidates:
        h5_path = DATASETS2_DIR / mol / f"{mol}.h5"
        if not h5_path.is_file():
            compressed_h5_path = DATASETS2_DIR / mol / f"{mol}.h5.gz"
            if compressed_h5_path.is_file():
                h5_path = compressed_h5_path
        if not h5_path.is_file():
            skipped.append(mol)
            continue
        try:
            load_geometry_from_h5(str(h5_path))
            discovered.append(mol)
        except Exception:
            skipped.append(mol)

    if not discovered:
        raise FileNotFoundError(
            f"No trainability-ready molecules found in {DATASETS2_DIR}; "
            "expected datasets2/<molecule>/<molecule>.h5[.gz] with valid QMProt geometry"
        )
    if skipped and molecules:
        raise ValueError("Invalid requested geometries: " + ", ".join(skipped))
    if skipped:
        logger.warning(
            "Skipping %d molecule(s) without trainability-ready geometry keys: %s",
            len(skipped),
            ", ".join(skipped),
        )
    return discovered


def _artifact_hashes(directory, molecule, plots):
    names = ["run_config.json", "runtime.json", "framework-source.zip", f"inputs/{molecule}.npz",
             "results.csv", "endpoints.jsonl", "model_reference.json", "eval_traces.csv", "convergence_traces.csv", "cost_to_accuracy_report.md"]
    if plots:
        names.extend(("cost_to_accuracy.png", "error_vs_cost.png", "cost_evals_vs_params.png",
                      "final_energy_vs_params.png", "runtime_vs_params.png"))
    return {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in names}


def run_trainability_all_molecules(
    molecules: Optional[Sequence[str]] = None,
    basis: str = "sto-3g",
    cs_target_qubits: Optional[int] = None,
    algorithms: Tuple[str, ...] = DEFAULT_ALGORITHMS,
    param_targets: Tuple[int, ...] = DEFAULT_PARAM_TARGETS,
    adapt_gradient_threshold: float = DEFAULT_GRADIENT_THRESHOLD,
    qubit_adapt_max_gradient_candidates: Optional[int] = None,
    optimizer: str = "COBYLA",
    max_iterations: int = 500,
    convergence_threshold: float = 1e-10,
    he_rotation_gates: str = "exchange",
    random_seed: int = 42,
    output_root: Optional[Path] = None,
    resume: bool = False,
    save_plots: bool = True,
    he_param_match: str = "exact",
    he_eval_budget: int = DEFAULT_HE_EVAL_BUDGET,
    he_init_strategy: str = "small_random",
    he_hf_init: bool = True,
    he_stop_at_accuracy: bool = False,
) -> Dict[str, object]:
    """Run trainability comparison for multiple molecules and aggregate outputs."""
    import csv
    from datetime import datetime

    validate_study_axes(algorithms=algorithms, param_targets=param_targets)
    selected_molecules = discover_trainability_molecules(molecules)

    if output_root is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_root = (
            _FW_DIR / "experiments" / "results" / "trainability"
            / f"{timestamp}_all_molecules_comparison"
        )
    output_root.mkdir(parents=True, exist_ok=True)

    aggregated_rows: List[Tuple[str, TrainabilityRow]] = []
    succeeded: List[str] = []
    failed: Dict[str, str] = {}
    resumed: List[str] = []
    settings = dict(
        basis=basis,
        cs_target_qubits=cs_target_qubits,
        algorithms=algorithms,
        param_targets=param_targets,
        adapt_gradient_threshold=adapt_gradient_threshold,
        qubit_adapt_max_gradient_candidates=qubit_adapt_max_gradient_candidates,
        optimizer=optimizer,
        max_iterations=max_iterations,
        convergence_threshold=convergence_threshold,
        he_rotation_gates=he_rotation_gates,
        random_seed=random_seed,
        he_param_match=he_param_match,
        he_eval_budget=he_eval_budget,
        he_init_strategy=he_init_strategy,
        he_hf_init=he_hf_init,
        he_stop_at_accuracy=he_stop_at_accuracy,
    )
    expected_keys = {(algorithm, target) for algorithm in algorithms for target in param_targets}
    source_hash = hashlib.sha256(framework_source()).hexdigest() if resume else None

    for molecule in selected_molecules:
        molecule_out = output_root / molecule

        config_file = molecule_out / "run_config.json"
        if resume and config_file.is_file():
            stored = json.loads(config_file.read_text())
            expected = json.loads(json.dumps(dict(settings, molecule=molecule,
                                                  geometry_sha256=geometry_sha256(molecule))))
            different = [key for key in expected if stored.get(key) != expected[key]]
            if different:
                raise ValueError(f"Resume settings differ for {molecule}: {', '.join(different)}")
            try:
                completed = json.loads((molecule_out / "completed_artifacts.json").read_text())
                required = _artifact_hashes(molecule_out, molecule, save_plots)
                intact = (required["framework-source.zip"] == source_hash and
                          all(completed.get(name) == digest for name, digest in required.items()))
            except (FileNotFoundError, ValueError):
                intact = False
            existing_rows = _load_trainability_rows(molecule_out) if intact else []
            keys = {(r.algorithm, r.target_n_params) for r in existing_rows}
            if keys == expected_keys and all(r.error_trace and r.n_cost_evals == r.error_trace[-1][0]
                                             and np.isfinite(r.final_energy) for r in existing_rows):
                logger.info("[trainability-batch] resume skip molecule=%s", molecule)
                aggregated_rows.extend((molecule, row) for row in existing_rows)
                succeeded.append(molecule)
                resumed.append(molecule)
                continue

        logger.info(
            "[trainability-batch] molecule=%s output=%s",
            molecule,
            molecule_out,
        )
        try:
            out = run_trainability(
                molecule=molecule,
                output_dir=molecule_out, save_plots=save_plots, **settings,
            )
            rows = out["rows"]
            aggregated_rows.extend((molecule, row) for row in rows)
            succeeded.append(molecule)
        except Exception as exc:  # pragma: no cover
            failed[molecule] = str(exc)
            logger.exception(
                "Batch trainability failed for molecule=%s: %s",
                molecule,
                exc,
            )

    records = [cta.make_record(m, r) for m, r in aggregated_rows]
    cta.write_records_csv(output_root / "all_molecules_results.csv", records)

    with open(output_root / "all_molecules_convergence_traces.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["molecule", "algorithm", "target_n_params", "iteration", "energy"])
        for molecule, row in aggregated_rows:
            for it, e in enumerate(row.convergence_history):
                w.writerow([molecule, row.algorithm, row.target_n_params, it, f"{e:.10f}"])

    traces = [t for m, r in aggregated_rows for t in cta.traces_from_rows(m, [r])]
    cta_paths = cta.save_cost_to_accuracy_outputs(
        output_root, records, traces, prefix="all_molecules_", plots=save_plots,
    )
    if records:
        print("\n" + "=" * 70)
        print("COST TO REACH A FIXED ACCURACY -- all molecules")
        print("=" * 70)
        print(cta.render_console(cta.summarize(records)))
        print(f"\nReport: {cta_paths['report']}\n")

    if save_plots:
        _save_all_molecules_cost_evals_plot(output_root, aggregated_rows)

    manifest = {
        "molecules_requested": list(molecules) if molecules else None,
        "molecules_selected": selected_molecules,
        "molecules_succeeded": succeeded,
        "molecules_resumed": resumed,
        "molecules_failed": failed,
        "algorithms": list(algorithms),
        "param_targets": list(param_targets),
        "param_targets_note": (
            "target_n_params is the requested count; actual_n_params and param_match "
            "(exact | rounded_up | stopped_early) are recorded per row"
        ),
        "basis": basis,
        "cs_target_qubits": cs_target_qubits,
        "optimizer": optimizer,
        "max_iterations": max_iterations,
        "convergence_threshold": convergence_threshold,
        "adapt_gradient_threshold": adapt_gradient_threshold,
        "qubit_adapt_max_gradient_candidates": qubit_adapt_max_gradient_candidates,
        "he_rotation_gates": he_rotation_gates,
        "he_param_match": he_param_match,
        "he_eval_budget": he_eval_budget,
        "he_init_strategy": he_init_strategy,
        "he_hf_init": he_hf_init,
        "he_stop_at_accuracy": he_stop_at_accuracy,
        "hf_tolerance_ha": HF_TOLERANCE_HA,
        "accuracy_thresholds_ha": list(ACCURACY_LADDER_HA),
        "random_seed": random_seed,
        "n_rows": len(aggregated_rows),
    }
    with open(output_root / "batch_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    logger.info(
        "Batch outputs written to %s (succeeded=%d, failed=%d, rows=%d)",
        output_root,
        len(succeeded),
        len(failed),
        len(aggregated_rows),
    )

    return {
        "output_dir": output_root,
        "molecules": selected_molecules,
        "succeeded": succeeded,
        "failed": failed,
        "rows": aggregated_rows,
    }


# ──────────────────────────────────────────────────────────────────────────
# Output: CSV / JSON / plots
# ──────────────────────────────────────────────────────────────────────────

def _save_outputs(
    cfg: TrainabilityConfig,
    rows: List[TrainabilityRow],
    out_dir: Path,
    save_plots: bool = True,
    reference_summary: Optional[dict] = None,
) -> None:
    import csv

    out_dir.mkdir(parents=True, exist_ok=True)

    cfg_dict = asdict(cfg)
    cfg_dict["algorithms"] = list(cfg.algorithms)
    cfg_dict["param_targets"] = list(cfg.param_targets)
    cfg_dict["accuracy_thresholds_ha"] = list(cfg.accuracy_thresholds_ha)
    with open(out_dir / "run_config.json", "w") as f:
        json.dump(cfg_dict, f, indent=2)

    digest = hashlib.sha256((out_dir / "inputs" / f"{cfg.molecule}.npz").read_bytes()).hexdigest()
    with (out_dir / "endpoints.jsonl").open("w") as stream:
        for row in rows:
            record = dict(molecule=cfg.molecule, input_sha256=digest, algorithm=row.algorithm,
                          target_n_params=row.target_n_params, accepted_evals_to=row.accepted_evals_to,
                          probe_evals_to=row.probe_evals_to, **row.endpoint)
            stream.write(json.dumps(record, allow_nan=False) + "\n")

    records = [cta.make_record(cfg.molecule, r, cfg.accuracy_thresholds_ha) for r in rows]
    cta.write_records_csv(out_dir / "results.csv", records, cfg.accuracy_thresholds_ha)
    cta.save_cost_to_accuracy_outputs(
        out_dir, records, cta.traces_from_rows(cfg.molecule, rows),
        thresholds=cfg.accuracy_thresholds_ha,
        single_molecule=cfg.molecule, plots=save_plots,
    )
    with open(out_dir / "convergence_traces.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["algorithm", "target_n_params", "iteration", "energy"])
        for r in rows:
            for it, e in enumerate(r.convergence_history):
                w.writerow([r.algorithm, r.target_n_params, it, f"{e:.10f}"])

    if not save_plots:
        return

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        logger.warning("matplotlib unavailable: %s", exc)
        return

    # Group rows by algorithm
    by_algo: Dict[str, List[TrainabilityRow]] = {}
    for r in rows:
        by_algo.setdefault(r.algorithm, []).append(r)

    # Sort each group by actual_n_params
    for algo in by_algo:
        by_algo[algo].sort(key=lambda r: r.actual_n_params)

    # ── Plot 1: cost evals vs target params (grouped bar) ────────────────
    fig, ax = plt.subplots(figsize=(8, 4.5))
    targets = sorted({r.target_n_params for r in rows})
    n_algos = len(by_algo)
    bar_w = 0.8 / max(n_algos, 1)
    x = np.arange(len(targets))
    colors = plt.get_cmap("tab10")
    for i, (algo, algo_rows) in enumerate(by_algo.items()):
        # map target -> n_cost_evals
        evals_map = {r.target_n_params: r.n_cost_evals for r in algo_rows}
        ys = [evals_map.get(t, 0) for t in targets]
        ax.bar(x + i * bar_w, ys, bar_w, label=algo, color=colors(i))
    ax.set_xticks(x + bar_w * (n_algos - 1) / 2.0)
    ax.set_xticklabels([str(t) for t in targets])
    ax.set_xlabel("target n_parameters")
    ax.set_ylabel("# cost-function evaluations")
    ax.set_yscale("log")
    ax.set_title(
        f"Trainability: cost-fn evals per algorithm\n"
        f"{cfg.molecule}, {cfg.n_qubits_final} qubits"
    )
    ax.grid(True, axis="y", which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "cost_evals_vs_params.png", dpi=150)
    plt.close(fig)

    # ── Plot 2: final energy vs target params ────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if cfg.hf_energy is not None:
        ax.axhline(cfg.hf_energy, color="grey", linestyle="--", linewidth=1,
                   label=f"HF = {cfg.hf_energy:.5f}")
    if cfg.casci_energy is not None:
        ax.axhline(cfg.casci_energy, color="black", linestyle=":", linewidth=1,
                   label=f"CASCI = {cfg.casci_energy:.5f}")
    for i, (algo, algo_rows) in enumerate(by_algo.items()):
        xs = [r.actual_n_params for r in algo_rows]
        ys = [r.final_energy for r in algo_rows]
        ax.plot(xs, ys, marker="o", label=algo, color=colors(i))
    ax.set_xlabel("actual n_parameters")
    ax.set_ylabel("final energy (Ha)")
    ax.set_title(
        f"Final energy vs parameter count\n"
        f"{cfg.molecule}, {cfg.n_qubits_final} qubits"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "final_energy_vs_params.png", dpi=150)
    plt.close(fig)

    # ── Plot 3: runtime vs target params ─────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (algo, algo_rows) in enumerate(by_algo.items()):
        xs = [r.actual_n_params for r in algo_rows]
        ys = [r.runtime_seconds for r in algo_rows]
        ax.plot(xs, ys, marker="o", label=algo, color=colors(i))
    ax.set_xlabel("actual n_parameters")
    ax.set_ylabel("runtime (seconds)")
    ax.set_yscale("log")
    ax.set_title(
        f"Wall-clock runtime vs parameter count\n"
        f"{cfg.molecule}, {cfg.n_qubits_final} qubits"
    )
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "runtime_vs_params.png", dpi=150)
    plt.close(fig)

    logger.info("Wrote outputs to %s", out_dir)


def _load_trainability_rows(molecule_out_dir: Path) -> List[TrainabilityRow]:
    """Load previously saved rows (and traces if present) from a molecule output dir."""
    import csv

    results_csv = molecule_out_dir / "results.csv"
    if not results_csv.is_file():
        return []

    rows_by_key: Dict[Tuple[str, int], TrainabilityRow] = {}
    with open(results_csv, newline="") as f:
        reader = csv.DictReader(f)
        if "best_abs_error_vs_casci" not in (reader.fieldnames or ()):
            return []
        for rec in reader:
            try:
                algo = str(rec["algorithm"])
                target = int(rec["target_n_params"])
                key = (algo, target)
                if key in rows_by_key:
                    return []
                labels = [threshold_label(t) for t in ACCURACY_LADDER_HA]
                rows_by_key[key] = TrainabilityRow(
                    algorithm=algo,
                    target_n_params=target,
                    actual_n_params=int(rec["actual_n_params"]),
                    n_outer_iters=int(rec["n_outer_iters"]),
                    n_cost_evals=int(rec["n_cost_evals"]),
                    runtime_seconds=float(rec["runtime_seconds"]),
                    final_energy=float(rec["final_energy"]),
                    error_vs_casci=float(rec["error_vs_casci"]),
                    hf_energy=float(rec["hf_energy"]) if rec.get("hf_energy") else None,
                    casci_energy=float(rec["casci_energy"]) if rec.get("casci_energy") else None,
                    operator_ground_energy=(float(rec["operator_ground_energy"])
                                            if rec.get("operator_ground_energy") else None),
                    error_vs_operator_ground=(float(rec["error_vs_operator_ground"])
                                              if rec.get("error_vs_operator_ground") else None),
                    converged_below_threshold=(bool(int(rec["converged_below_threshold"]))
                                               if rec["converged_below_threshold"] else None),
                    optimizer_success=bool(int(rec["optimizer_success"])) if rec["optimizer_success"] else None,
                    stop_reason=rec["stop_reason"],
                    convergence_history=[],
                    notes=str(rec.get("notes", "")),
                    param_match=str(rec.get("param_match", "")),
                    n_callback_evals=int(rec.get("n_callback_evals") or 0),
                    n_screening_evals=int(rec["n_screening_evals"]) if rec.get("n_screening_evals") else None,
                    n_reused_reference_probes=int(rec.get("n_reused_reference_probes") or 0),
                    eval_budget=int(rec.get("eval_budget") or 0),
                    best_error_vs_casci=float(rec.get("best_error_vs_casci") or "nan"),
                    best_abs_error_vs_casci=float(rec["best_abs_error_vs_casci"]),
                    hf_error_vs_casci=float(rec.get("hf_error_vs_casci") or "nan"),
                    evals_to_hf=int(rec["evals_to_hf"]) if rec["evals_to_hf"] else None,
                    evals_to_threshold={
                        lab: (int(rec[f"evals_to_{lab}"]) if rec.get(f"evals_to_{lab}") else None)
                        for lab in labels
                    },
                    stopped_at_accuracy=str(rec.get("stopped_at_accuracy", "")).strip() == "1",
                    init_label=str(rec.get("init_label", "")),
                    bounds_only=bool(int(rec["bounds_only"])),
                )
            except Exception as exc:
                logger.warning("Could not parse row in %s: %s", results_csv, exc)

    with (molecule_out_dir / "endpoints.jsonl").open() as stream:
        for line in stream:
            record = json.loads(line)
            row = rows_by_key.get((record["algorithm"], record["target_n_params"]))
            if row is None or row.endpoint:
                return []
            # results.csv rounds energies to ten decimals. Reuse the exact
            # endpoint so derived quantities match the original batch on resume.
            energy = float(record["reported_energy"])
            if float(f"{energy:.10f}") != row.final_energy:
                return []
            row.final_energy = energy
            row.endpoint = record
            row.accepted_evals_to = record["accepted_evals_to"]
            row.probe_evals_to = record["probe_evals_to"]
    if any(not row.endpoint for row in rows_by_key.values()):
        return []

    eval_csv = molecule_out_dir / "eval_traces.csv"
    if eval_csv.is_file() and rows_by_key:
        with open(eval_csv, newline="") as f:
            for rec in csv.DictReader(f):
                try:
                    key = (str(rec["algorithm"]), int(rec["target_n_params"]))
                    if key in rows_by_key:
                        rows_by_key[key].error_trace.append(
                            (int(rec["eval_index"]), float(rec["best_error_vs_casci"]),
                             float(rec["best_abs_error_vs_casci"]))
                        )
                except Exception:
                    continue

    traces_csv = molecule_out_dir / "convergence_traces.csv"
    if traces_csv.is_file() and rows_by_key:
        trace_map: Dict[Tuple[str, int], List[Tuple[int, float]]] = {
            k: [] for k in rows_by_key.keys()
        }
        with open(traces_csv, newline="") as f:
            reader = csv.DictReader(f)
            for rec in reader:
                try:
                    key = (str(rec["algorithm"]), int(rec["target_n_params"]))
                    if key not in trace_map:
                        continue
                    trace_map[key].append((int(rec["iteration"]), float(rec["energy"])))
                except Exception:
                    continue

        for key, pts in trace_map.items():
            pts.sort(key=lambda x: x[0])
            rows_by_key[key].convergence_history = [e for _, e in pts]

    return sorted(
        rows_by_key.values(),
        key=lambda r: (r.target_n_params, r.algorithm),
    )


def _save_all_molecules_cost_evals_plot(
    output_root: Path,
    aggregated_rows: List[Tuple[str, TrainabilityRow]],
) -> None:
    """Plot evaluation counts for all recorded molecules and algorithms."""
    if not aggregated_rows:
        return

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        logger.warning("matplotlib unavailable for aggregate plot: %s", exc)
        return

    fig, ax = plt.subplots(figsize=(11, 6))
    _plot_trainability_costs(ax, aggregated_rows)
    fig.tight_layout()
    out = output_root / "all_molecules_cost_evals_vs_params.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    logger.info("Wrote aggregate cost-evals plot to %s", out)


def _plot_trainability_costs(ax, aggregated_rows: List[Tuple[str, TrainabilityRow]]) -> None:
    from matplotlib import colormaps

    targets = sorted({r.target_n_params for _, r in aggregated_rows})
    recorded = {r.algorithm for _, r in aggregated_rows}
    algorithms = [algo for algo in DEFAULT_ALGORITHMS if algo in recorded]
    algorithms.extend(sorted(recorded.difference(algorithms)))

    n_molecules = len({m for m, _ in aggregated_rows})
    x = np.arange(len(targets), dtype=float)
    offsets = np.linspace(-0.18, 0.18, num=max(len(algorithms), 1))
    colors = colormaps["tab10"]
    rng = np.random.default_rng(42)

    for i, algo in enumerate(algorithms):
        medians: List[float] = []
        for j, target in enumerate(targets):
            ys = [
                row.n_cost_evals
                for _, row in aggregated_rows
                if row.algorithm == algo and row.target_n_params == target
            ]
            if ys:
                xj = np.full(len(ys), x[j] + offsets[i]) + rng.uniform(-0.05, 0.05, size=len(ys))
                ax.scatter(
                    xj,
                    ys,
                    s=22,
                    alpha=0.45,
                    color=colors(i),
                    edgecolors="none",
                )
                medians.append(float(np.median(ys)))
            else:
                medians.append(float("nan"))

        ax.plot(
            x + offsets[i],
            medians,
            marker="o",
            linewidth=2,
            color=colors(i),
            label=f"{algo} median",
        )

    ax.set_xticks(x)
    ax.set_xticklabels([str(t) for t in targets])
    ax.set_xlabel("Requested parameter count")
    ax.set_ylabel("Cost-function evaluations spent")
    ax.set_yscale("log")
    ax.set_title(
        f"Trainability across all molecules ({n_molecules} molecules)\n"
        "Points show molecule runs, including early stops. Lines show algorithm medians."
    )
    ax.grid(True, axis="y", which="both", alpha=0.3)
    ax.legend(fontsize=9)


# ──────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────

def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Trainability comparison at matched parameter counts.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--molecule", "-m", default="water",
                   help="Single molecule id for one run.")
    p.add_argument("--all-molecules", action="store_true",
                   help="Run all molecules discovered in datasets2/<mol>/<mol>.h5.")
    p.add_argument("--molecules", nargs="+", default=None,
                   help="Optional molecule subset for batch mode (also enables batch mode).")
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Single-molecule output directory. If omitted, a timestamped folder is created.",
    )
    p.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="Batch output directory. If omitted, a timestamped folder is created.",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help="Resume batch mode by skipping molecules that already have complete results.csv rows.",
    )
    p.add_argument("--basis", default="sto-3g")
    p.add_argument("--cs-target-qubits", type=int, default=0,
                   help="<=0 to retain the molecular HF starting determinant. "
                        "With CS the projected reference can already be stationary for the pool.")
    p.add_argument("--algorithms", nargs="+", default=list(DEFAULT_ALGORITHMS),
                   help="Algorithms to compare. Supported: "
                        "{adapt_vqe, qubit_adapt_vqe, hardware_efficient_vqe}.")
    p.add_argument("--param-targets", nargs="+", type=int,
                   default=list(DEFAULT_PARAM_TARGETS),
                   help="Parameter-count targets to evaluate")
    p.add_argument("--adapt-gradient-threshold", type=float,
                   default=DEFAULT_GRADIENT_THRESHOLD,
                   help="ADAPT exits early if max pool gradient < this value.")
    p.add_argument(
        "--qubit-adapt-max-gradient-candidates",
        type=int,
        default=0,
        help=(
            "Cap gradient screening to N viable operators per ADAPT iteration "
            "(<=0 disables cap)."
        ),
    )
    p.add_argument("--optimizer", default="COBYLA")
    p.add_argument("--max-iter", type=int, default=500,
                   help="Ceiling on one ADAPT re-optimization. The shared "
                        "--eval-budget is divided across the operators still "
                        "needed, and this ceiling only bites when that share "
                        "would be larger.")
    p.add_argument("--convergence-threshold", type=float, default=1e-10)
    p.add_argument("--he-rotation-gates", default="exchange",
                   choices=["exchange", "RY", "RY_RZ", "full"])
    p.add_argument("--he-param-match", default="exact", choices=["exact", "round_up"],
                   help="exact: freeze surplus rotation slots so HE has exactly "
                        "target_n_params parameters; round_up: legacy behaviour "
                        "(next multiple of n_qubits*rotations).")
    p.add_argument("--eval-budget", "--he-eval-budget", dest="eval_budget",
                   type=int, default=DEFAULT_HE_EVAL_BUDGET,
                   help="Energy evaluations each algorithm may use. ADAPT "
                        "gradient screening counts. Neither algorithm stops "
                        "at chemical accuracy. --he-eval-budget is an alias.")
    p.add_argument("--he-init-strategy", default="small_random",
                   choices=["random_uniform", "small_random", "near_identity", "zeros"],
                   help="HE initial parameters. small_random is U[-pi/8, pi/8], "
                        "near the zero-angle circuit; its entanglers still act on HF. "
                        "random_uniform is U[0, 2pi], the McClean hard case.")
    p.add_argument("--he-hf-init", action=argparse.BooleanOptionalAction, default=True,
                   help="Prepare the Hartree-Fock reference before the HE rotations. "
                        "On by default. Pass --no-he-hf-init to start from |0...0>.")
    p.add_argument("--he-stop-at-accuracy", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="End hardware-efficient at chemical accuracy. Off by "
                        "default, so both algorithms run to the shared budget "
                        "and the 1.6 mHa crossing is only recorded.")
    p.add_argument("--analyze-existing", type=Path, default=None, metavar="DIR",
                   help="Do not run anything: re-analyse an existing batch folder "
                        "(<mol>/results.csv + run_config.json) with the cost-to-"
                        "accuracy metric and print the summary.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main() -> None:
    args = _build_argparser().parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(name)s [%(levelname)s] %(message)s",
    )
    for noisy_logger in ("pyscf", "pennylane", "matplotlib"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    if args.analyze_existing is not None:
        res = cta.analyze_existing(args.analyze_existing)
        print("\n" + "=" * 70)
        print(f"COST TO REACH A FIXED ACCURACY -- re-analysis of {args.analyze_existing}")
        print("=" * 70)
        print(cta.render_console(res["summary"]))
        print(f"\nReport:  {res['report']}\nFigure:  {res['output_dir'] / 'all_molecules_cost_to_accuracy.png'}")
        return

    cs_target = args.cs_target_qubits if args.cs_target_qubits > 0 else None
    qubit_adapt_cap = (
        args.qubit_adapt_max_gradient_candidates
        if args.qubit_adapt_max_gradient_candidates > 0
        else None
    )
    he_kwargs = dict(
        he_param_match=args.he_param_match,
        he_eval_budget=args.eval_budget,
        he_init_strategy=args.he_init_strategy,
        he_hf_init=args.he_hf_init,
        he_stop_at_accuracy=args.he_stop_at_accuracy,
    )

    batch_mode = args.all_molecules or bool(args.molecules)
    if batch_mode:
        out = run_trainability_all_molecules(
            molecules=tuple(args.molecules) if args.molecules else None,
            basis=args.basis,
            cs_target_qubits=cs_target,
            algorithms=tuple(args.algorithms),
            param_targets=tuple(args.param_targets),
            adapt_gradient_threshold=args.adapt_gradient_threshold,
            qubit_adapt_max_gradient_candidates=qubit_adapt_cap,
            optimizer=args.optimizer,
            max_iterations=args.max_iter,
            convergence_threshold=args.convergence_threshold,
            he_rotation_gates=args.he_rotation_gates,
            random_seed=args.seed,
            output_root=args.output_root,
            resume=args.resume,
            save_plots=not args.no_plots,
            **he_kwargs,
        )
        failed: Dict[str, str] = out["failed"]
        succeeded: List[str] = out["succeeded"]
        print("\n" + "=" * 60)
        print("TRAINABILITY -- all molecules")
        print("=" * 60)
        print(f"Requested molecules: {len(out['molecules'])}")
        print(f"Succeeded: {len(succeeded)}")
        print(f"Failed: {len(failed)}")
        if failed:
            print("\nFailed molecules:")
            for mol, err in failed.items():
                print(f"  {mol}: {err}")
        print(f"\nBatch results saved to: {out['output_dir']}")
        if failed:
            raise SystemExit(1)
        return

    out = run_trainability(
        molecule=args.molecule,
        basis=args.basis,
        cs_target_qubits=cs_target,
        algorithms=tuple(args.algorithms),
        param_targets=tuple(args.param_targets),
        adapt_gradient_threshold=args.adapt_gradient_threshold,
        qubit_adapt_max_gradient_candidates=qubit_adapt_cap,
        optimizer=args.optimizer,
        max_iterations=args.max_iter,
        convergence_threshold=args.convergence_threshold,
        he_rotation_gates=args.he_rotation_gates,
        random_seed=args.seed,
        output_dir=args.output_dir,
        save_plots=not args.no_plots,
        **he_kwargs,
    )

    cfg: TrainabilityConfig = out["config"]
    rows: List[TrainabilityRow] = out["rows"]

    chem = threshold_label(CHEMICAL_ACCURACY_HA)
    print("\n" + "=" * 78)
    print(f"TRAINABILITY -- {cfg.molecule} ({cfg.n_qubits_final} qubits)")
    print("=" * 78)
    print(f"HF energy:     {cfg.hf_energy}")
    print(f"CASCI energy:  {cfg.casci_energy}")
    if cfg.hf_energy is not None and cfg.casci_energy is not None:
        gap = (cfg.hf_energy - cfg.casci_energy) * 1e3
        flag = "  <-- HF already within chemical accuracy: nothing to rank" if gap < 1.6 else ""
        print(f"E_HF - E_CASCI = {gap:.2f} mHa  (chemical accuracy = 1.6 mHa){flag}")
    print(f"Shared budget: {cfg.he_eval_budget} energy evaluations "
          f"(stop at chemical accuracy: {he_kwargs['he_stop_at_accuracy']})")
    print(f"HE settings:   param_match={cfg.he_param_match}, "
          f"init={cfg.he_init_strategy}{'+HF' if cfg.he_hf_init else ''}")
    print()
    header = (
        f"{'algorithm':<24} {'target':>6} {'actual':>6} {'match':>13} "
        f"{'evals':>9} {'err_CASCI(mHa)':>15} {'evals to ' + chem:>16} {'runtime':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        hit = r.evals_to_threshold.get(chem)
        to_acc = f"{hit:,d}" if hit else f"NEVER (>{r.n_cost_evals:,d})"
        print(
            f"{r.algorithm:<24} {r.target_n_params:>6d} {r.actual_n_params:>6d} "
            f"{r.param_match:>13} {r.n_cost_evals:>9,d} "
            f"{r.error_vs_casci * 1e3:>15.3f} {to_acc:>16} {r.runtime_seconds:>8.1f}s"
        )

    print(f"\nResults saved to: {out['output_dir']}")
    print(f"  see {out['output_dir'] / 'cost_to_accuracy_report.md'}, cost_to_accuracy.png, error_vs_cost.png")


if __name__ == "__main__":
    main()

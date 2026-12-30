#!/usr/bin/env bash
# Run every experiment JSON in one campaign folder.
# Usage, from anywhere: framework/campaigns/run.sh <campaign-id> [--dry-run]
# particle_audit [--dry-run]  Original, exchange, six-qubit fits and validated reports.
# figure4 ARCHIVE... [--figure-data CSV]  Compare archived target-10 data.
# endpoints BATCH...  Print saved sector and HF comparisons as CSV.
# reduction BATCH    Diagonalize saved six-qubit inputs and print errors as CSV.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Search archived results without invoking a solver. Paths are caller-relative.
# Analyze a completed 19-molecule report without starting the campaign.
if [[ ${1:-} == initialization-stats ]]; then
    shift
    exec python "$HERE/../experiments/initialization_statistics.py" "$@"
fi
if [[ ${1:-} == figure4 ]]; then
    shift
    exec python "$HERE/../experiments/figure4_sources.py" "$@"
fi
if [[ ${1:-} == endpoints || ${1:-} == reduction ]]; then
    mode="$1"
    shift
    export PYTHONPATH="$HERE/..${PYTHONPATH:+:$PYTHONPATH}"
    exec python -m "experiments.audit_$mode" "$@"
fi
# Compare existing Hamiltonian snapshots to the archived orbital study.
if [[ ${1:-} == casci-audit ]]; then
    shift
    exec python "$HERE/../experiments/casci_audit.py" "$@"
fi
cd "$HERE/.."
exec python "$HERE/run_campaign.py" "$@"

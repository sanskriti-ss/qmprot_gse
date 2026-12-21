#!/usr/bin/env bash
# Run every experiment JSON in one campaign folder.
# Usage, from anywhere: framework/campaigns/run.sh <campaign-id> [--dry-run]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Search archived results without invoking a solver. Paths are caller-relative.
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
cd "$HERE/.."
exec python "$HERE/run_campaign.py" "$@"

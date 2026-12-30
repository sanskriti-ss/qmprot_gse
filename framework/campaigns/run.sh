#!/usr/bin/env bash
# Run from any directory. Analysis inputs are relative to the caller.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FRAMEWORK="$(cd "$HERE/.." && pwd)"

# Use the project's pinned packages when installed. Resolve explicit overrides
# before changing directories so a relative interpreter path also works.
if [[ -n ${QMPROT_PYTHON:-} ]]; then
    interpreter="$(command -v "$QMPROT_PYTHON")" || {
        echo "Cannot find QMPROT_PYTHON: $QMPROT_PYTHON" >&2
        exit 1
    }
    [[ $interpreter == /* ]] || interpreter="$PWD/$interpreter"
elif [[ -x "$FRAMEWORK/.venv/bin/python" ]]; then
    interpreter="$FRAMEWORK/.venv/bin/python"
elif command -v python >/dev/null; then
    interpreter=python
else
    interpreter=python3
fi

case "${1:-}" in
    -h|--help|"")
        cat <<'HELP'
Usage: campaigns/run.sh CAMPAIGN [--dry-run]
  particle_audit                 Run the four stages, including both audit reports
  particle_audit --dry-run       Print commands without running experiments

Saved results commands (write to stdout):
  figure4 ARCHIVE... [--figure-data CSV]
  endpoints BATCH... [--summary]
  reduction BATCH
  initialization-stats REDUCTION.csv
  casci-audit BATCH_OR_NPZ...

Install packages from framework/smoke/requirements.txt in framework/.venv.
Set QMPROT_PYTHON to select another interpreter.
HELP
        exit 0 ;;
    figure4) module=figure4_sources ;;
    endpoints) module=audit_endpoints ;;
    reduction) module=audit_reduction ;;
    initialization-stats) module=initialization_statistics ;;
    casci-audit) module=casci_audit ;;
    *)
        cd "$FRAMEWORK"
        exec "$interpreter" "$HERE/run_campaign.py" "$@" ;;
esac

shift
export PYTHONPATH="$FRAMEWORK${PYTHONPATH:+:$PYTHONPATH}"
exec "$interpreter" -m "experiments.$module" "$@"

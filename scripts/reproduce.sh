#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python_bin="${PYTHON:-python}"
if [[ -z "${PYTHON:-}" && -x .venv/bin/python ]]; then
    python_bin=.venv/bin/python
fi
case "${1:-}" in
    b1) shift; exec "$python_bin" scripts/reproduce_b1.py "$@" ;;
    lilt) shift; exec "$python_bin" scripts/reproduce_lilt.py "$@" ;;
esac
"$python_bin" scripts/reproduce_lilt.py "$@"
exec "$python_bin" scripts/reproduce_b1.py "$@"

#!/bin/bash
set -euo pipefail
base=$(cd "$(dirname "$0")/.." && pwd)
exec python "$base/tasks/pde_benchmarks/run.py" --config "$base/configs/pde/airfoil.yaml" \
    --data_path "${1:?NACA data directory required}" --gpu "${2:-0}" "${@:3}"

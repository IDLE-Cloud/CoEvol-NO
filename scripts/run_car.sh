#!/bin/bash
set -euo pipefail
base=$(cd "$(dirname "$0")/.." && pwd)
exec python "$base/tasks/car_design/run.py" --config "$base/configs/car/default.yaml" \
    --data_path "${1:?ShapeNetCar data directory required}" --gpu "${2:-0}" "${@:3}"

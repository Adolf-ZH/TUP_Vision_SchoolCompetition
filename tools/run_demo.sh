#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 ]]; then
  echo "Usage: tools/run_demo.sh IMAGE_OR_DIRECTORY [OUTPUT_DIRECTORY]" >&2
  exit 2
fi
cd "$(dirname "$0")/.."
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4
ctest --test-dir build --output-on-failure
./build/pellet_counter --input "$1" --config config/default.yaml --output "${2:-results}" --debug

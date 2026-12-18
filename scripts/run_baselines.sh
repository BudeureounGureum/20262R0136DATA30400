#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python3 "$PROJECT_DIR/scripts/run_baselines.py" \
  --data-dir "$PROJECT_DIR/data" \
  --output-dir "$PROJECT_DIR/submissions" \
  --mode all \
  --seed 42

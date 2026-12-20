#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $(basename "$0") <model_name> [extra run_transformer_based_models.py flags...]" >&2
  echo "Example: $(basename "$0") bi_encoder" >&2
  echo "         $(basename "$0") cross_encoder --candidates-path processed_data/candidates_late_interaction_top50.json" >&2
  exit 1
fi

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ "$1" == "-h" || "$1" == "--help" ]]; then
  exec python3 "$PROJECT_DIR/scripts/run_transformer_based_models.py" --help
fi

MODEL_NAME="$1"
shift

SEED="${SEED:-42}"
export PYTHONHASHSEED="$SEED"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
export TOKENIZERS_PARALLELISM=false

python3 "$PROJECT_DIR/scripts/run_transformer_based_models.py" \
  --model "$MODEL_NAME" \
  --data-dir "$PROJECT_DIR/data" \
  --checkpoints-dir "$PROJECT_DIR/checkpoints" \
  --output-dir "$PROJECT_DIR/submissions" \
  --cache-dir "$PROJECT_DIR/processed_data" \
  --seed "$SEED" \
  "$@"

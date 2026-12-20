#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: $(basename "$0") <precomputed|retrain> [category_only|credibility_only|category_credibility]" >&2
}

if [[ $# -lt 1 || $# -gt 2 ]]; then
  usage
  exit 2
fi

MODE="$1"
VARIANT="${2:-category_credibility}"
if [[ "$MODE" != "precomputed" && "$MODE" != "retrain" ]]; then
  usage
  exit 2
fi
case "$VARIANT" in
  category_only|credibility_only|category_credibility) ;;
  *)
    usage
    exit 2
    ;;
esac

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
CE_NPZ="processed_data/ce_test_merged_logits.npz"

if [[ "$MODE" == "retrain" ]]; then
  bash scripts/train_transformer_based_models.sh bi_encoder
  bash scripts/train_transformer_based_models.sh late_interaction_encoder
  bash scripts/train_transformer_based_models.sh cross_encoder

  if [[ ! -f val_data/validation_queries.json ]]; then
    python3 scripts/build_validation_queries.py --skip-candidate-validation
  fi

  bash scripts/run_transformer_based_models.sh late_interaction \
    --top-k-candidates 100 \
    --output-file submissions/submission_late_interaction_test.csv
  cp processed_data/candidates_late_interaction_top100.json \
    processed_data/test_candidates_late_interaction_top100.json

  bash scripts/run_transformer_based_models.sh late_interaction \
    --queries-path val_data/validation_queries.json \
    --top-k-candidates 100 \
    --output-file submissions/submission_late_interaction_val.csv
  cp processed_data/candidates_late_interaction_top100.json \
    processed_data/val_candidates_late_interaction_top100.json

  bash scripts/run_transformer_based_models.sh cross_encoder \
    --top-k-candidates 100 \
    --candidates-path processed_data/test_candidates_late_interaction_top100.json \
    --save-ce-logits processed_data/ce_test_full_logits.npz \
    --output-file submissions/submission_cross_encoder_test.csv
  bash scripts/run_transformer_based_models.sh cross_encoder \
    --queries-path val_data/validation_queries.json \
    --top-k-candidates 100 \
    --candidates-path processed_data/val_candidates_late_interaction_top100.json \
    --save-ce-logits processed_data/ce_val_full_logits.npz \
    --output-file submissions/submission_cross_encoder_val.csv

  python3 scripts/train_category_guesser.py \
    --catalog data/catalog.json \
    --train-queries data/train_gold.json \
    --train-gold data/train_gold.json \
    --val-queries val_data/validation_queries.json \
    --val-gold data/train_gold.json \
    --test-queries data/test_queries.json \
    --taxonomy data/category_taxonomy.txt \
    --val-ce-npz processed_data/ce_val_full_logits.npz \
    --test-ce-npz processed_data/ce_test_full_logits.npz \
    --out-dir processed_data/cat_guesser

  python3 scripts/train_credibility.py \
    --val-ce-npz processed_data/ce_val_full_logits.npz \
    --variant "$VARIANT"
  CE_NPZ="processed_data/ce_test_full_logits.npz"
fi

required=(
  "$CE_NPZ"
  "processed_data/credibility/fold_models_${VARIANT}.json"
)
if [[ "$VARIANT" == "category_only" || "$VARIANT" == "category_credibility" ]]; then
  required+=(processed_data/cat_guesser/cat_features_test.npz)
fi
for path in "${required[@]}"; do
  if [[ ! -f "$path" ]]; then
    echo "Missing required artifact: $path" >&2
    echo "Run with 'retrain' or provide the precomputed artifact." >&2
    exit 1
  fi
done

python3 scripts/build_final_submission.py \
  --variant "$VARIANT" \
  --ce-npz "$CE_NPZ"

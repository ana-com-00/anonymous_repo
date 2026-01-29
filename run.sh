#!/usr/bin/env bash
# Convenience runner for the pipeline. Set env vars below (or export them) then run:
#   ./run.sh <step> [extra args...]
#
# Steps: data_exploration | wsi_patch_filter | verify_cv | feature_extract | model_evaluation | lambda_grl | robustness
#
# Example env (edit and export before running):
#   export WSI_DIR=/path/to/wsi
#   export COORD_DIR=/path/to/patch_coords
#   export LABEL_FILE=/path/to/labels.csv
#   export DATASET=tcga-brca
#   export RESULT_DIR=results/wsi_patch_filter_20250101_120000   # set after wsi_patch_filter, or use latest
#
# Optional: RESULT_DIR can be "latest" to auto-pick the newest results/wsi_patch_filter_* directory.

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Defaults (override with env)
: "${WSI_DIR:=/path/to/wsi}"
: "${COORD_DIR:=/path/to/patch_coords}"
: "${LABEL_FILE:=/path/to/labels.csv}"
: "${DATASET:=tcga-brca}"
: "${RESULT_DIR:=}"

# If RESULT_DIR is "latest" or empty and step needs it, use newest results/wsi_patch_filter_*
if [[ -z "$RESULT_DIR" || "$RESULT_DIR" == "latest" ]]; then
  LATEST=$(ls -td results/wsi_patch_filter_* 2>/dev/null | head -1)
  RESULT_DIR="${LATEST:-results/wsi_patch_filter_YYYYMMDD_HHMMSS}"
fi

step="${1:-}"
shift || true

case "$step" in
  data_exploration)
    python data_exploration.py --dataset "$DATASET" --label-file "$LABEL_FILE" --wsi-dir "$WSI_DIR" --patch-dir "$COORD_DIR" "$@"
    ;;
  wsi_patch_filter)
    if [[ -f config.yaml ]]; then
      python wsi_patch_filter.py --config config.yaml "$@"
    else
      python wsi_patch_filter.py --dataset-name "$DATASET" --wsi-dir "$WSI_DIR" --coord-dir "$COORD_DIR" --label-file "$LABEL_FILE" "$@"
    fi
    ;;
  verify_cv)
    python verify_cv_dataset.py --cv-splits "$RESULT_DIR/cv_splits" "$@"
    ;;
  feature_extract)
    # Pass --model <name> or --all_models (default: --model conch)
    if [[ $# -eq 0 ]]; then set -- --model conch; fi
    python multi_model_feature_extractor.py --input_dir "$RESULT_DIR" --wsi_dir "$WSI_DIR" "$@"
    ;;
  model_evaluation)
    python model_evaluation.py --cv_splits_dir "$RESULT_DIR/cv_splits" --features_dir "$RESULT_DIR" --original_patches_csv "$RESULT_DIR/conch_filtered_patches.csv" "$@"
    ;;
  lambda_grl)
    python lambda_grl_analysis.py --meta_path "$RESULT_DIR/conch_filtered_patches.csv" --base_dir "$RESULT_DIR" "$@"
    ;;
  robustness)
    python calculate_robustness_index.py --results_dir "${1:-lambda_grl_analysis}" "${@:2}"
    ;;
  "")
    echo "Usage: $0 <step> [args...]"
    echo "Steps: data_exploration | wsi_patch_filter | verify_cv | feature_extract | model_evaluation | lambda_grl | robustness"
    echo "Set WSI_DIR, COORD_DIR, LABEL_FILE, DATASET, RESULT_DIR as needed (see top of script)."
    exit 1
    ;;
  *)
    echo "Unknown step: $step"
    echo "Steps: data_exploration | wsi_patch_filter | verify_cv | feature_extract | model_evaluation | lambda_grl | robustness"
    exit 1
    ;;
esac

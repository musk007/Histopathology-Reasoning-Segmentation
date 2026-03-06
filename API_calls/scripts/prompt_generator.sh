#!/bin/bash
# Run prompt_generator.py for a specific dataset with given paths.
#
# 1. Edit the variables below (DATASET, paths)
# 2. Run: ./run_prompt_generator.sh
#
# Datasets: colon | prostate | breast_cells | breast_bcss | lung
# - colon: info_path = CSV (Grade.csv)
# - prostate: info_path = JSON dir (_num_to_bbox.json files)
# - breast_bcss: needs masks_dir, classinfo_path
# - breast_cells, lung: info_path can be "." if unused

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

# ------------------------------
# Edit these paths and dataset name
# ------------------------------
DATASET="prostate"
IMAGES_PATH="/${DATASET}/contoured"
OUTPUT_PATH="$SCRIPT_DIR/DataSet_Instructions/${DATASET}.json"
MASKS_DIR="/${DATASET}/all_masks"   # for breast_bcss, lung, prostate

# Colon dataset only (GlaS)
CSV_PATH="$SCRIPT_DIR/json_files/Grade.csv"
JSON_PATH="$SCRIPT_DIR/json_files/masks_metadata.json"

# Default INFO_PATH (overridden per dataset below)
INFO_PATH="/${DATASET}/all_masks"
CLASSINFO_PATH=""
# Classinfo JSON (for breast_bcss, breast_cells, lung)
case "$DATASET" in
    breast_bcss) CLASSINFO_PATH="$SCRIPT_DIR/json_files/classwise_bcss_mask_spatial_metadata.json" ;;
    breast_cells) CLASSINFO_PATH="$SCRIPT_DIR/json_files/classwise_cells_mask_spatial_metadata.json" ;;
    lung) CLASSINFO_PATH="$SCRIPT_DIR/json_files/classwise_lung_mask_spatial_metadata.json" ;;
esac
SAVE_GEMINI_PREDS=true   # set to true to include Gemini predictions in output

# API keys, models, temperature (passed to prompt_generator.py)
GPT_KEY=""
GEMINI_KEY=""
GPT_MODEL="gpt-5.1"
GEMINI_MODEL="gemini-3-pro-preview"
TEMP=0

# Override INFO_PATH per dataset
[[ "$DATASET" == "colon" ]] && INFO_PATH="$CSV_PATH"           # colon uses CSV (Grade.csv)
[[ "$DATASET" == "prostate" ]] && INFO_PATH="$MASKS_DIR"        # prostate uses JSON dir (_num_to_bbox.json)

# ------------------------------
# Run prompt_generator.py (calls only the chosen dataset function)
# ------------------------------
echo "Dataset:      $DATASET"
echo "Images:       $IMAGES_PATH"
echo "Info:         $INFO_PATH"
echo "Output:       $OUTPUT_PATH"
echo "Masks:        $MASKS_DIR"
echo "Classinfo:    $CLASSINFO_PATH"
[[ "$DATASET" == "colon" ]] && echo "CSV (colon):  $CSV_PATH" && echo "JSON (colon): $JSON_PATH"
echo "----------------------------------------"

EXTRA_ARGS=()
[[ "$SAVE_GEMINI_PREDS" == "true" ]] && EXTRA_ARGS+=(--save_gemini_preds)

python ./API_calls/prompt_generator.py \
    --dataset "$DATASET" \
    --images_path "$IMAGES_PATH" \
    --info_path "$INFO_PATH" \
    --output_path "$OUTPUT_PATH" \
    --masks_dir "$MASKS_DIR" \
    --classinfo_path "$CLASSINFO_PATH" \
    --gpt_model "gpt-5.1" \
    --gemini_model "gemini-3-pro-preview" \
    --temp 0 \
    --gpt_key "" \
    --gemini_key "" \
    "${EXTRA_ARGS[@]}"

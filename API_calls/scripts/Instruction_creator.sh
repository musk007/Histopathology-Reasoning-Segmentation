#!/usr/bin/env bash
set -euo pipefail

IMAGES_DIR="images_examples/lung_examp"
MASKS_DIR="images_examples/lung_examp/marked_masks"
JSON_PATH="API_calls/json_files/classwise_lung_mask_spatial_metadata.json"
OUT_PATH="outputDir/lung/lung_gpt-5.1_0_original.json"

SYSTEM_TXT="API_calls/prompts/system_msg.txt"
USER_TXT="API_calls/prompts/lung_prompt.txt"

GKEY=""
API_KEY=""

USE_GEMINI="${1:-0}"   # pass 1 to enable

CMD=(python ../Instruction_creator.py lung
  --dataset_name "lung"
  --images_dir "$IMAGES_DIR"
  --masks_dir "$MASKS_DIR"
  --json_path "$JSON_PATH"
  --out_path "$OUT_PATH"
  --system_msg_path "$SYSTEM_TXT"
  --user_instructions_path "$USER_TXT"
  --gpt_api_key "$API_KEY"
  --gemini_api_key "$GKEY"
)

if [[ "$USE_GEMINI" == "1" ]]; then
  CMD+=(--use_gemini)
fi

"${CMD[@]}"

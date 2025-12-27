#!/usr/bin/env bash
set -euo pipefail

IMAGES_DIR="/Users/roba.almajzoub/Desktop/MBZU/2025/internship/codes/Github_code/images_examples/colon_example"
QUERIES_JSON="/Users/roba.almajzoub/Desktop/MBZU/2025/internship/codes/updated_prompts_december/checked_instructions/GlaS_gpt-5.1_0_original.json"
OUT_DIR="/Users/roba.almajzoub/Desktop/MBZU/2025/internship/gemini_feedback/generated_masks/NoPolygon/Gemini_Seg/colon/original"

# put your key in an env var (recommended)
GEMINI_API_KEY="AIzaSyB43TeThRy_jfPh0ZMPzZeodgC1C_hCy9A"
# : "${GEMINI_API_KEY:?Set GEMINI_API_KEY in your environment}"

python ../Segmentation_API_Glas.py \
  --gemini_api_key "$GEMINI_API_KEY" \
  --images_dir "$IMAGES_DIR" \
  --queries_json "$QUERIES_JSON" \
  --out_dir "$OUT_DIR" \
  --model "gemini-3-pro-image-preview" \
  --temperature 0

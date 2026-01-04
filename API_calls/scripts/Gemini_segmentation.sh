#!/usr/bin/env bash
set -euo pipefail

IMAGES_DIR="/images_examples/colon_example"
QUERIES_JSON="GlaS_gpt-5.1_0_original.json"
OUT_DIR="Gemini_Seg/colon/original"

IMAGE_EXT=".jpg"
LAYOUT="regions"   # use: colon | breast | lung | prostate

# put your key in an env var (recommended)
GEMINI_API_KEY="AIzaSyB43TeThRy_jfPh0ZMPzZeodgC1C_hCy9A"
# : "${GEMINI_API_KEY:?Set GEMINI_API_KEY in your environment}"

python ../Segmentation_API_Glas.py \
  --gemini_api_key "$GEMINI_API_KEY" \
  --images_dir "$IMAGES_DIR" \
  --queries_json "$QUERIES_JSON" \
  --out_dir "$OUT_DIR" \
  --image_ext "$IMAGE_EXT" \
  --layout "$LAYOUT" \
  --model "gemini-3-pro-image-preview" \
  --temperature 0 \
  --max_side 2048

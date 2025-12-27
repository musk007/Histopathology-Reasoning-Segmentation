#!/usr/bin/env bash
set -euo pipefail

IMAGES_DIR="/colon_example"
MASKS_DIR="/colon_example/masks"
JSON_PATH="/API_calls/json_files/masks_metadata.json"
OUT_PATH="/API_calls/output_instructions/out.json"

SYSTEM_TXT="/API_calls/prompts/system_msg.txt"
USER_TXT="/API_calls/prompts/colon_prompt.txt"

GKEY="Gemini_API_key"
API_KEY="GPT_API_key"

USE_GEMINI="${1:-0}"   # pass 1 to enable

CMD=(python ../API_usage_glas_multiple.py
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

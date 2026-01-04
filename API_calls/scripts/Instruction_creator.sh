#!/usr/bin/env bash
set -euo pipefail

IMAGES_DIR="Github_code/images_examples/colon_examples"
MASKS_DIR="Github_code/images_examples/colon_examples/masks"
JSON_PATH="/API_calls/json_files/masks_metadata.json"
OUT_PATH="/API_calls/output_instructions/out.json"

SYSTEM_TXT="/API_calls/prompts/system_msg.txt"
USER_TXT="/API_calls/prompts/colon_prompt.txt"

GKEY="AIzaSyB43TeThRy_jfPh0ZMPzZeodgC1C_hCy9A"
API_KEY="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"

USE_GEMINI="${1:-0}"   # pass 1 to enable

CMD=(python ../Instruction_creator.py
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

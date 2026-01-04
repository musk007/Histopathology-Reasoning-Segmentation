set -euo pipefail

IMAGES_DIR="/images_examples/colon_example"
MASKS_DIR="/images_examples/colon_example/masks"   
JSON_PATH="/API_calls/json_files/masks_metadata.json"
OUT_PATH="/API_calls/output_instructions/out_colon.json"

SYSTEM_TXT="/API_calls/prompts/system_msg.txt"
USER_TXT="/API_calls/prompts/colon_prompt.txt"

GKEY=""
API_KEY="GPT_API_key"

USE_GEMINI="${1:-0}"

CMD=(python run_api_calls.py colon
  --images_dir "$IMAGES_DIR"
  --masks_dir "$MASKS_DIR"
  --json_path "$JSON_PATH"
  --out_path "$OUT_PATH"
  --system_msg_path "$SYSTEM_TXT"
  --user_instructions_path "$USER_TXT"
  --gpt_api_key "$API_KEY"
)

if [[ "$USE_GEMINI" == "1" ]]; then
  CMD+=(--use_gemini --gemini_api_key "$GKEY")
fi

"${CMD[@]}"

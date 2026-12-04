#!/bin/zsh
# Full Gemini pipeline (same design as GPT): 1) generation with revised Prompt B (B2) + open client + ask-once, then error-turn labels;
# 2) model extraction; 3) population evaluation (budget curve). One key prompt; resumable (re-run the same command after any stop).
# Usage: zsh run_gemini_pipeline.sh [GEN_MODEL] [EXTRACT_MODEL]     defaults: gemini-3.1-flash-lite  gemini-3.5-flash
cd experiments/conversation_generation || exit 1
GEN="${1:-gemini-3.1-flash-lite}"; EXT="${2:-gemini-3.5-flash}"
read -s "KEYIN?Paste your Gemini key, then press Enter: " && echo
[[ -n "$KEYIN" ]] || { echo "Empty key. Stopping."; exit 1; }
export GEMINI_API_KEY="$KEYIN"; unset KEYIN
PY=python3; OUT=PromptB_gemini_output_b2_open_once
echo "== Stage 1: generation ($GEN) =="
$PY -I -B src/generate_chat_B.py --provider gemini --model "$GEN" --client-open --policy-prompt B2 --clarify-once --ids-file private/ids_all_214.json --workers 6 --out-dir private/$OUT --max-calls 14000 \
  || { echo "NOT FINISHED at stage 1 (credits, rate limit or errors). Re-run the same command to resume."; exit 1; }
$PY -I -B src/label_error_turns.py $OUT ${OUT}_labels || exit 1
echo "== Stage 2: extraction ($EXT) =="
$PY -I -B src/extract_model.py --provider gemini --model "$EXT" --ids-file private/ids_all_214.json --src $OUT --max-calls 300 --workers 6 \
  || { echo "NOT FINISHED at stage 2. Re-run the same command to resume."; exit 1; }
echo "== Stage 3: evaluation =="
$PY -I -B src/eval_extraction_all.py "$EXT" --src $OUT && $PY -I -B src/eval_extraction_all.py --selftest --src $OUT \
  && echo "Finished OK: Gemini pipeline done. Tell Claude: gemini pipeline done."

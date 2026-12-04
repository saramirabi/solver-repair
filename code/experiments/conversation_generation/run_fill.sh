#!/bin/zsh
# Regenerates only the conversations whose injected error is missing, with a second small model (default gpt-5-mini), then merges.
# Usage: zsh run_fill.sh [FILL_MODEL] [BASE_FOLDER]     defaults: gpt-5-mini  conv_gpt-4.1-mini_t10
cd experiments/conversation_generation || exit 1
PY=python3
FILL="${1:-gpt-5-mini}"; BASE="${2:-conv_gpt-4.1-mini_t10}"; OUT=conv_${FILL}_t10_fill
$PY -I -B src/prepare_fill.py $BASE
read -s "OPENAI_API_KEY?Paste your OpenAI key, then press Enter: " && echo
export OPENAI_API_KEY
[[ "$OPENAI_API_KEY" == sk-* ]] || { echo "That doesn't look like a key. Stopping."; exit 1; }
$PY -I -B src/generate.py --provider openai --model "$FILL" --max-turns 10 --statements private/statements_fill.jsonl --workers 8 --max-calls 8000 --out-dir private/$OUT
$PY -I -B src/validate_conversations.py $OUT
$PY -I -B src/merge_final.py $BASE $OUT
echo "Finished. Tell Claude: fill finished."

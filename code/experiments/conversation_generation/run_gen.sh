#!/bin/zsh
# Usage:  zsh run_gen.sh MODEL smoke    -> 15 conversations (3 per family)
#         zsh run_gen.sh MODEL full     -> all 299 (resumable)
# Optional price check: IN_PRICE=0.25 OUT_PRICE=2 zsh run_gen.sh MODEL smoke     ($ per million tokens, for the cost estimate only)
MODEL="$1"; MODE="$2"
[ -z "$MODEL" ] || [ -z "$MODE" ] && { echo "usage: zsh run_gen.sh MODEL smoke|full"; exit 1; }
cd experiments/conversation_generation || exit 1
PY=python3
read -s "OPENAI_API_KEY?Paste your OpenAI key, then press Enter: " && echo
export OPENAI_API_KEY
[[ "$OPENAI_API_KEY" == sk-* ]] || { echo "That doesn't look like a key (should start with sk-). Stopping."; exit 1; }
SAFE=$(echo "$MODEL" | tr '/' '_')
if [ "$MODE" = "smoke" ]; then
  $PY -I -B src/generate.py --provider openai --model "$MODEL" --statements private/statements_smoke15.jsonl --workers 5 --max-calls 900 --out-dir private/conv_${SAFE}_smoke
  $PY -I -B src/cost_report.py conv_${SAFE}_smoke
else
  $PY -I -B src/generate.py --provider openai --model "$MODEL" --workers 8 --max-calls 12000 --out-dir private/conv_${SAFE}
  $PY -I -B src/cost_report.py conv_${SAFE}
fi
echo "Finished. Tell Claude: $MODEL $MODE finished."

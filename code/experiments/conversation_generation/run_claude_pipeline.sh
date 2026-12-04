#!/bin/zsh
# Full Claude pipeline (same design as GPT and Gemini): 1) generation with revised Prompt B (B2) + open client + ask-once, then error-turn labels;
# 2) model extraction; 3) population evaluation (budget curve). One key prompt; resumable (re-run the same command after any stop).
# A few conversations may be refused by the model (e.g. the fertilizer problem); up to 10 missing conversations are tolerated and listed.
# Usage: zsh run_claude_pipeline.sh [GEN_MODEL] [EXTRACT_MODEL]     defaults: claude-haiku-5-5  claude-sonnet-5-5
cd experiments/conversation_generation || exit 1
GEN="${1:-claude-haiku-5-5}"; EXT="${2:-claude-sonnet-5-5}"
read -s "KEYIN?Paste your Anthropic key, then press Enter: " && echo
[[ "$KEYIN" == sk-ant-* ]] || { echo "That doesn't look like an Anthropic key (sk-ant-...). Stopping."; exit 1; }
export ANTHROPIC_API_KEY="$KEYIN"; unset KEYIN
PY=python3; OUT=PromptB_claude_output_b2_open_once
echo "== Stage 1: generation ($GEN) =="
$PY -I -B src/generate_chat_B.py --provider anthropic --model "$GEN" --client-open --policy-prompt B2 --clarify-once --ids-file private/ids_all_214.json --workers 6 --out-dir private/$OUT --max-calls 14000
HAVE=$(ls private/$OUT/*.json 2>/dev/null | wc -l | tr -d ' ')
if [ "$HAVE" -lt 204 ]; then echo "NOT FINISHED at stage 1: only $HAVE of 214 conversations saved (credits, rate limit or errors). Re-run the same command to resume."; exit 1; fi
$PY -I - <<PYEOF
import json,os
ids=json.load(open("private/ids_all_214.json")); have=[i for i in ids if os.path.exists("private/$OUT/%s.json"%i)]
json.dump(have,open("private/ids_claude_available.json","w")); print("conversations available:",len(have),"| missing:",[i for i in ids if i not in have])
PYEOF
$PY -I -B src/label_error_turns.py $OUT ${OUT}_labels || exit 1
echo "== Stage 2: extraction ($EXT) =="
$PY -I -B src/extract_model.py --provider anthropic --model "$EXT" --ids-file private/ids_claude_available.json --src $OUT --max-calls 300 --workers 6 \
  || { echo "NOT FINISHED at stage 2. Re-run the same command to resume."; exit 1; }
echo "== Stage 3: evaluation =="
$PY -I -B src/eval_extraction_all.py "$EXT" --src $OUT --ids-file ids_claude_available.json && $PY -I -B src/eval_extraction_all.py --selftest --src $OUT --ids-file ids_claude_available.json \
  && echo "Finished OK: Claude pipeline done. Tell Claude: claude pipeline done."

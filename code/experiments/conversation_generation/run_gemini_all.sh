#!/bin/zsh
# Generates all 214 conversations with Gemini (chat-role format), 6 in parallel, then adds the turn-level error labels.
# Resumable: already-saved conversations are skipped; re-run the same command after any stop.
cd experiments/conversation_generation || exit 1
MODEL="${1:-gemini-3.1-flash-lite}"
read -s "GEMINI_API_KEY?Paste your Gemini key, then press Enter: " && echo
export GEMINI_API_KEY
[[ -n "$GEMINI_API_KEY" ]] || { echo "Empty key. Stopping."; exit 1; }
PY=python3
$PY -I -B src/generate_chat.py --provider gemini --model "$MODEL" --ids-file private/ids_all_214.json --workers 6 --out-dir private/Gemini_output --max-turns 10 --max-calls 8000
if [ $? -eq 0 ]; then
  $PY -I -B src/label_error_turns.py Gemini_output Gemini_output_labels && echo "Finished OK: conversations generated and labelled. Tell Claude: gemini all done."
else
  echo "NOT FINISHED (quota, rate limit or errors). Re-run the same command to resume, then tell Claude the last line printed."
fi

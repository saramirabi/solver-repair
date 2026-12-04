#!/bin/zsh
# Claude conversations (chat-role format, same prompts and statements as the GPT and Gemini runs).
# Usage: zsh run_claude.sh one [MODEL]    -> one conversation (G0a0ff247fe7a) for a quality check
#        zsh run_claude.sh all [MODEL]    -> all 214, 6 in parallel, then adds the turn-level error labels (resumable)
cd experiments/conversation_generation || exit 1
MODE="${1:-one}"; MODEL="${2:-claude-haiku-5-5}"
read -s "ANTHROPIC_API_KEY?Paste your Anthropic key, then press Enter: " && echo
export ANTHROPIC_API_KEY
[[ "$ANTHROPIC_API_KEY" == sk-ant-* ]] || { echo "That doesn't look like an Anthropic key (sk-ant-...). Stopping."; exit 1; }
PY=python3
if [[ "$MODE" == "one" ]]; then
  $PY -I -B src/generate_chat.py --provider anthropic --model "$MODEL" --ids G0a0ff247fe7a --out-dir private/Claude_output --max-turns 10 --max-calls 60 \
    && echo "Finished OK. Tell Claude: claude conversation generated." || echo "FAILED (see message above). Tell Claude the last line."
else
  $PY -I -B src/generate_chat.py --provider anthropic --model "$MODEL" --ids-file private/ids_all_214.json --workers 6 --out-dir private/Claude_output --max-turns 10 --max-calls 8000
  if [ $? -eq 0 ]; then
    $PY -I -B src/label_error_turns.py Claude_output Claude_output_labels && echo "Finished OK: conversations generated and labelled. Tell Claude: claude all done."
  else
    echo "NOT FINISHED (credits, rate limit or errors). Re-run the same command to resume, then tell Claude the last line."
  fi
fi

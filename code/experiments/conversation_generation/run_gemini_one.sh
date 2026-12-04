#!/bin/zsh
# Generates ONE conversation with Gemini (same chat-role format, same statement as the first GPT one). Key is asked hidden, never saved.
cd experiments/conversation_generation || exit 1
MODEL="${1:-gemini-2.5-flash}"
read -s "GEMINI_API_KEY?Paste your Gemini key, then press Enter: " && echo
export GEMINI_API_KEY
[[ -n "$GEMINI_API_KEY" ]] || { echo "Empty key. Stopping."; exit 1; }
python3 -I -B src/generate_chat.py --provider gemini --model "$MODEL" --ids G0a0ff247fe7a --out-dir private/Gemini_output --max-turns 10 --max-calls 60 \
  && echo "Finished OK. Tell Claude: gemini conversation generated." || {
  echo "FAILED with model $MODEL. Model ids your key can use (flash):"
  curl -s "https://generativelanguage.googleapis.com/v1beta/models?key=$GEMINI_API_KEY&pageSize=200" | grep '"name"' | sed 's/.*models\/\(.*\)".*/\1/' | grep -i flash
  echo "Re-run:  zsh run_gemini_one.sh <model-id>"; }

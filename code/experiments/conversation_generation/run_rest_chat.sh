#!/bin/zsh
# Generates the remaining 204 conversations (chat-role format), 8 in parallel. Resumable: re-run the same command to continue after any stop.
cd experiments/conversation_generation || exit 1
read -s "OPENAI_API_KEY?Paste your OpenAI key, then press Enter: " && echo
export OPENAI_API_KEY
[[ "$OPENAI_API_KEY" == sk-* ]] || { echo "That doesn't look like a key. Stopping."; exit 1; }
python3 -I -B src/generate_chat.py --model gpt-4.1-mini --ids-file private/ids_remaining_204.json --workers 8 --out-dir private/conv_chat_one --max-turns 10 --max-calls 8000 \
  && echo "Finished OK. Tell Claude: all conversations generated." || echo "NOT FINISHED (quota, cap or errors). Re-run the same command to resume, then tell Claude the last line printed."

#!/bin/zsh
# Generates ONE conversation (chat-role format) for G0a0ff247fe7a. Asks for your key (hidden); never writes it anywhere.
cd experiments/conversation_generation || exit 1
read -s "OPENAI_API_KEY?Paste your OpenAI key, then press Enter: " && echo
export OPENAI_API_KEY
[[ "$OPENAI_API_KEY" == sk-* ]] || { echo "That doesn't look like a key. Stopping."; exit 1; }
python3 -I -B src/generate_chat.py --model gpt-4.1-mini --ids G0a0ff247fe7a --out-dir private/conv_chat_one --max-turns 10 --max-calls 60
echo "Finished. Tell Claude: one conversation generated."

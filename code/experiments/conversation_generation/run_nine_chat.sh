#!/bin/zsh
# Generates 9 more conversations (chat-role format). Asks for your key (hidden); never writes it anywhere.
cd experiments/conversation_generation || exit 1
read -s "OPENAI_API_KEY?Paste your OpenAI key, then press Enter: " && echo
export OPENAI_API_KEY
[[ "$OPENAI_API_KEY" == sk-* ]] || { echo "That doesn't look like a key. Stopping."; exit 1; }
python3 -I -B src/generate_chat.py --model gpt-4.1-mini --ids G00490a86d10d G00d781277946 G05b268bedd13 G0641c1d80ec8 G0978a080085e G0d168f2bd094 G16f499c4e82c G18def1f0bdd3 G1addfc247f0c --out-dir private/conv_chat_one --max-turns 10 --max-calls 400 \
  && echo "Finished OK. Tell Claude: nine conversations generated." || echo "FAILED. Do not treat as finished; tell Claude."

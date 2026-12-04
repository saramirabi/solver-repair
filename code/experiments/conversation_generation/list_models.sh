#!/bin/zsh
# Lists the OpenAI model IDs your account can use (only IDs, nothing else). Key is asked hidden and never saved.
read -s "OPENAI_API_KEY?Paste your OpenAI key, then press Enter: " && echo
export OPENAI_API_KEY
[[ "$OPENAI_API_KEY" == sk-* ]] || { echo "That doesn't look like a key. Stopping."; exit 1; }
curl -s https://api.openai.com/v1/models -H "Authorization: Bearer $OPENAI_API_KEY" | grep '"id"' | sed 's/.*"id": "\(.*\)".*/\1/' | grep -i -E 'gpt|^o[0-9]' | sort

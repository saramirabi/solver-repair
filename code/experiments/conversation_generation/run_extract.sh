#!/bin/zsh
# Step 1 of the 'verify what matters' plan: extract the LP from the conversations that Prompt B missed (30), with GPT, then score and solve.
# Usage: zsh run_extract.sh [MODEL]   (default gpt-5.5). Key is asked hidden and never saved. Resumable.
cd experiments/conversation_generation || exit 1
MODEL="${1:-gpt-5.5}"
read -s "KEYIN?Paste your OpenAI key, then press Enter: " && echo
[[ -n "$KEYIN" ]] || { echo "Empty key. Stopping."; exit 1; }
export OPENAI_API_KEY="$KEYIN"; unset KEYIN
PY=python3
$PY -I -B src/extract_model.py --model "$MODEL" --ids-file private/ids_missed30.json --src PromptB_openai_output_b2_open_once --max-calls 40 \
  && $PY -I -B src/eval_extraction.py "$MODEL" && echo "Finished OK. Tell Claude: extraction done."

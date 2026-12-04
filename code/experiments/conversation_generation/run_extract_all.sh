#!/bin/zsh
# Step 3: extraction (GPT) on all 214 conversations of the B2 run, then the population evaluation and budget curve.
# Usage: zsh run_extract_all.sh [MODEL]   (default gpt-5.5). Resumable (the 30 done earlier are skipped). Key is asked hidden, never saved.
cd experiments/conversation_generation || exit 1
MODEL="${1:-gpt-5.5}"
read -s "KEYIN?Paste your OpenAI key, then press Enter: " && echo
[[ -n "$KEYIN" ]] || { echo "Empty key. Stopping."; exit 1; }
export OPENAI_API_KEY="$KEYIN"; unset KEYIN
PY=python3
$PY -I -B src/extract_model.py --model "$MODEL" --ids-file private/ids_all_214.json --src PromptB_openai_output_b2_open_once --max-calls 260 --workers 6 \
  && $PY -I -B src/eval_extraction_all.py "$MODEL" && echo "Finished OK. Tell Claude: extraction on all 214 done."

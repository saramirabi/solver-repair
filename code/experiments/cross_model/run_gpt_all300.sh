#!/bin/zsh
# Runs gpt-5.5 on ALL 300 problems (600 conditions) with Prompt A, then Prompt B. Resumes: completed calls are skipped.
# Stop the earlier run first (Ctrl+C in the terminal where it is running), then run this script.
cd experiments/cross_model || exit 1
PY=python3
MODEL="gpt-5.5"
read -s "OPENAI_API_KEY?Paste your OpenAI key, then press Enter: " && echo
export OPENAI_API_KEY
[[ "$OPENAI_API_KEY" == sk-* ]] || { echo "That doesn't look like a key (should start with sk-). Stopping."; exit 1; }
for P in A B; do
  echo "== Prompt $P: all 600 conditions (completed ones are skipped) =="
  $PY -I -B src/run_judge.py --provider openai --model $MODEL --prompt $P --cases inputs/cases_all_600.jsonl --max-calls 700 --no-temperature
  $PY -I -B src/run_judge.py --provider openai --model $MODEL --prompt $P --cases inputs/cases_all_600.jsonl --max-calls 700 --no-temperature   # second pass retries any errored calls
done
echo "Done. Tell Claude: GPT runs finished."

#!/bin/zsh
# One-step runner for the GPT part of the cross-model experiment.
# Run this in the Terminal panel. It asks for your key (hidden), keeps it only in this process, and never writes it anywhere.
cd experiments/cross_model || exit 1
PY=python3
MODEL="gpt-5.5"

read -s "OPENAI_API_KEY?Paste your OpenAI key, then press Enter: " && echo
export OPENAI_API_KEY
[[ "$OPENAI_API_KEY" == sk-* ]] || { echo "That doesn't look like a key (should start with sk-). Stopping."; exit 1; }

echo "== Smoke test: 5 calls, Prompt A =="
$PY -I -B src/run_judge.py --provider openai --model $MODEL --prompt A --limit 5 --max-calls 5 --no-temperature || exit 1
BAD=$($PY -I -c "
import json
rs=[json.loads(x) for x in open('outputs/openai__${MODEL}__promptA.jsonl')]
print(sum(1 for r in rs if r.get('error') or not r.get('valid')))")
if [ "$BAD" != "0" ]; then
  echo "Smoke test had $BAD failed or invalid calls. Not continuing. Tell Claude to read outputs/openai__${MODEL}__promptA.jsonl"
  exit 1
fi
echo "Smoke test OK. Running all of Prompt A (414 cases)..."
$PY -I -B src/run_judge.py --provider openai --model $MODEL --prompt A --max-calls 414 --no-temperature
echo "Running all of Prompt B (414 cases)..."
$PY -I -B src/run_judge.py --provider openai --model $MODEL --prompt B --max-calls 414 --no-temperature
echo "Done. Tell Claude: GPT runs finished."

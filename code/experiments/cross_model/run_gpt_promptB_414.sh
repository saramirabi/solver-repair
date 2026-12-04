#!/bin/zsh
# GPT (gpt-5.5) on the 414 numeric cases with Prompt B only (frozen, hash-checked). Resumable: completed calls are skipped.
# Asks for your OpenAI key (hidden); keeps it only in this process.
cd experiments/cross_model || exit 1
PY=python3
MODEL="gpt-5.5"
read -s "OPENAI_API_KEY?Paste your OpenAI key, then press Enter: " && echo
export OPENAI_API_KEY
[[ "$OPENAI_API_KEY" == sk-* ]] || { echo "That doesn't look like a key (should start with sk-). Stopping."; exit 1; }
echo "== Smoke test: 5 calls, Prompt B =="
$PY -I -B src/run_judge.py --provider openai --model $MODEL --prompt B --limit 5 --max-calls 5 --no-temperature || exit 1
echo "== Prompt B: all 414 cases =="
$PY -I -B src/run_judge.py --provider openai --model $MODEL --prompt B --max-calls 450 --no-temperature
$PY -I -B src/run_judge.py --provider openai --model $MODEL --prompt B --max-calls 450 --no-temperature    # second pass retries errored calls
$PY -I - <<'PYEOF'
import json
rs=[json.loads(x) for x in open('outputs/openai__gpt-5.5__promptB.jsonl')]
ok={r['case_id'] for r in rs if r.get('error') is None and r.get('valid')}
print(f"Prompt B valid cases: {len(ok)} of 414")
PYEOF
echo "Done. Tell Claude: GPT Prompt B finished."

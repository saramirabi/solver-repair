#!/bin/zsh
# FULL RUN: all 299 conversations with gpt-5.5. Run ONLY after the smoke test cost was approved. Resumable (finished conversations are skipped).
# Reasoning effort can be lowered to cut cost: edit EFFORT below (for example "low"), or leave empty for the default.
cd experiments/conversation_generation || exit 1
PY=python3
EFFORT=""
read -s "OPENAI_API_KEY?Paste your OpenAI key, then press Enter: " && echo
export OPENAI_API_KEY
[[ "$OPENAI_API_KEY" == sk-* ]] || { echo "That doesn't look like a key (should start with sk-). Stopping."; exit 1; }
EXTRA=()
[ -n "$EFFORT" ] && EXTRA=(--reasoning-effort "$EFFORT")
$PY -I -B src/generate.py --provider openai --model gpt-5.5 --workers 8 --max-calls 12000 "${EXTRA[@]}"
$PY -I -B src/cost_report.py
echo "Done. Tell Claude: generation finished."

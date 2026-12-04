#!/bin/zsh
# GPT Prompt B matched clean control: 5-case pilot (one per error family) -> automatic gate -> remaining eligible cases (checkpointed, resumable), then statistics, tables, plots and the LaTeX subsection.
# Same GPT model, frozen Prompt B2, clarify-once, open client and 10-turn cap as the existing policy arm; GPT only. Validation v2.1 (frozen, hash-verified) plus policy checks.
# The key is asked hidden and never saved or logged. Resume after any stop: run the same command again (completed conversations are skipped).
# Optional first argument "pilot" stops after the pilot so you can inspect pilot_validation_report.md before the full run.
cd experiments/conversation_generation || exit 1
PY=python3
read -s "KEYIN?Paste your OpenAI key, then press Enter: " && echo
[[ "$KEYIN" == sk-* && "$KEYIN" != sk-ant-* ]] || { echo "That doesn't look like an OpenAI key (sk-...). Stopping."; exit 1; }
export OPENAI_API_KEY="$KEYIN"; unset KEYIN
EXTRA=""; [[ "$1" == "pilot" ]] && EXTRA="--pilot-only"
$PY -I -B src/policy_clean_pipeline.py run --validation v2.1 --workers 4 --rate 4 --batch-size 50 --max-calls 12000 $EXTRA || { echo "NOT FINISHED. Re-run the same command to resume, then tell Claude the last line."; exit 1; }
[[ "$1" == "pilot" ]] && { echo "Pilot done. Tell Claude: promptb pilot done."; exit 0; }
$PY -I -B src/policy_clean_pipeline.py report --validation v2.1 && $PY -I -B src/policy_pair_stats.py && echo "Finished OK. Tell Claude: promptb clean control done."

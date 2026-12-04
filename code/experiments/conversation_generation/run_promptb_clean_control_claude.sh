#!/bin/zsh
# Claude Prompt B matched clean control (same design as the GPT and Gemini runs): pilot -> gate -> remaining eligible cases (resumable), then statistics.
# Same Claude model as the existing Claude policy arm; frozen Prompt B2, clarify-once, open client, 10-turn cap; validation v2.1 + policy checks.
# Pilot gate tolerates REVIEW (the Claude client often says "the problem statement"); INVALID or failed generation still stops the run. Declared before running: see results/study2/claude_promptb_clean/pilot_gate_deviation.md
# The key is asked hidden and never saved or logged. First argument "pilot" stops after the 5-case pilot.
cd experiments/conversation_generation || exit 1
PY=python3
read -s "KEYIN?Paste your Anthropic key, then press Enter: " && echo
[[ "$KEYIN" == sk-ant-* ]] || { echo "That doesn't look like an Anthropic key (sk-ant-...). Stopping."; exit 1; }
export ANTHROPIC_API_KEY="$KEYIN"; unset KEYIN
export PB_PROVIDER=anthropic PB_PILOT_ALLOW_REVIEW=1
EXTRA=""; [[ "$1" == "pilot" ]] && EXTRA="--pilot-only"
$PY -I -B src/policy_clean_pipeline.py run --validation v2.1 --workers 4 --rate 4 --batch-size 50 --max-calls 12000 $EXTRA || { echo "NOT FINISHED. Re-run the same command to resume, then tell Claude the last line."; exit 1; }
[[ "$1" == "pilot" ]] && { echo "Pilot done. Tell Claude: claude promptb pilot done."; exit 0; }
$PY -I -B src/policy_clean_pipeline.py report --validation v2.1 && $PY -I -B src/policy_pair_stats.py && echo "Finished OK. Tell Claude: claude promptb clean control done."

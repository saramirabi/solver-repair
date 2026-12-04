#!/bin/zsh
# Gemini Prompt B matched clean control (same design as the GPT run): pilot -> automatic gate -> remaining eligible cases (resumable), then statistics.
# Same Gemini model that generated the existing Gemini policy arm; frozen Prompt B2, clarify-once, open client, 10-turn cap; validation v2.1 + policy checks (phase-aware continuation).
# The key is asked hidden and never saved or logged. First argument "pilot" stops after the 5-case pilot.
cd experiments/conversation_generation || exit 1
PY=python3
read -s "KEYIN?Paste your Gemini key, then press Enter: " && echo
[[ -n "$KEYIN" && "$KEYIN" != sk-* ]] || { echo "That looks empty or like an OpenAI/Anthropic key. Stopping."; exit 1; }
export GEMINI_API_KEY="$KEYIN"; unset KEYIN
export PB_PROVIDER=gemini
export PB_PILOT_ALLOW_REVIEW=1   # pilot gate tolerates REVIEW (wording check only); INVALID or failed generation still stops the run
EXTRA=""; [[ "$1" == "pilot" ]] && EXTRA="--pilot-only"
$PY -I -B src/policy_clean_pipeline.py run --validation v2.1 --workers 4 --rate 4 --batch-size 50 --max-calls 12000 $EXTRA || { echo "NOT FINISHED. Re-run the same command to resume, then tell Claude the last line."; exit 1; }
[[ "$1" == "pilot" ]] && { echo "Pilot done. Tell Claude: gemini promptb pilot done."; exit 0; }
$PY -I -B src/policy_clean_pipeline.py report --validation v2.1 && $PY -I -B src/policy_pair_stats.py && echo "Finished OK. Tell Claude: gemini promptb clean control done."

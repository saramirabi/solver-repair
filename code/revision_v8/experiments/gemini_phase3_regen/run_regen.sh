#!/bin/zsh
# Phase-aware regeneration of the 11 Gemini baseline pairs (about 100 to 200 short calls to gemini-3.1-flash-lite, capped at 300). Key asked hidden, never saved.
cd revision_v8/experiments/gemini_phase3_regen || exit 1
read -s "KEYIN?Paste your Gemini key, then press Enter: " && echo
[[ -n "$KEYIN" && "$KEYIN" != sk-* ]] || { echo "That looks empty or like an OpenAI/Anthropic key. Stopping."; exit 1; }
export GEMINI_API_KEY="$KEYIN"; unset KEYIN
python3 -I -B regen.py | tee /dev/stderr | grep -q "^Done\.$" && python3 -I -B analyse_regen.py && echo "Tell Claude: gemini regeneration done." || echo "NOT finished: see the message above."

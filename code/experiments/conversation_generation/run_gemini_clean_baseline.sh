#!/bin/zsh
# Matched clean GEMINI baseline: pilot (G0a0ff247fe7a) -> gate -> batch of all other eligible conversations (checkpointed, resumable), then reports, the comparison dataset and the GPT/Gemini comparison.
# Original Gemini baseline agent only (frozen Optigem prompts, the model of the erroneous baseline run); no Prompt 2 / Prompt B / judge. Validation v2 is frozen (hash-verified at start).
# Key is asked hidden and never saved or logged. Resume after any stop: run the same command again (completed conversations are skipped, no duplicate API calls).
cd experiments/conversation_generation || exit 1
PY=python3
read -s "KEYIN?Paste your Gemini key, then press Enter: " && echo
[[ -n "$KEYIN" ]] || { echo "Empty key. Stopping."; exit 1; }
export GEMINI_API_KEY="$KEYIN"; unset KEYIN
$PY -I -B src/clean_pipeline.py run --provider gemini --validation v2 --pilot-id G0a0ff247fe7a --workers 4 --rate 6 --batch-size 50 --max-calls 9000 || { echo "NOT FINISHED. Re-run the same command to resume, then tell Claude the last line."; exit 1; }
$PY -I -B src/clean_pipeline.py report --provider gemini --validation v2 && $PY -I -B src/build_clean_comparison.py --provider gemini --dir results/study2/gemini_baseline_clean && $PY -I -B src/clean_pair_stats.py && echo "Finished OK. Tell Claude: gemini clean baseline done."

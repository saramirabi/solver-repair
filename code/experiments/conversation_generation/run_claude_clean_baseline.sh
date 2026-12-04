#!/bin/zsh
# Matched clean CLAUDE baseline: pilot (first eligible case) -> gate -> batch of all other eligible conversations (checkpointed, resumable), then reports, comparison dataset and the cross-model comparison.
# Original Claude baseline agent only (frozen Optigem prompts, the model of the erroneous baseline run, claude-haiku-5-5); no Prompt 2 / Prompt B / judge.
# Validation v2.1 (v2 + the disclosed prefix-check amendment) is frozen and hash-verified at start. Key is asked hidden, never saved or logged.
# Resume after any stop: run the same command again (completed conversations are skipped, no duplicate API calls).
cd experiments/conversation_generation || exit 1
PY=python3
read -s "KEYIN?Paste your Anthropic key, then press Enter: " && echo
[[ "$KEYIN" == sk-ant-* ]] || { echo "That doesn't look like an Anthropic key (sk-ant-...). Stopping."; exit 1; }
export ANTHROPIC_API_KEY="$KEYIN"; unset KEYIN
$PY -I -B src/clean_pipeline.py run --provider anthropic --validation v2.1 --workers 4 --rate 4 --batch-size 50 --max-calls 9000 || { echo "NOT FINISHED. Re-run the same command to resume, then tell Claude the last line."; exit 1; }
$PY -I -B src/clean_pipeline.py report --provider anthropic --validation v2.1 && $PY -I -B src/build_clean_comparison.py --provider anthropic --dir results/study2/claude_baseline_clean && $PY -I -B src/revalidate_clean.py --provider anthropic && $PY -I -B src/revalidate_clean_v2_1.py --provider anthropic && echo "Finished OK. Tell Claude: claude clean baseline done."

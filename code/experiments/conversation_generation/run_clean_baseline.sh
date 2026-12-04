#!/bin/zsh
# Matched clean GPT baseline, scalable run: pilot (G0a0ff247fe7a) -> gate -> batch of all other eligible conversations (checkpointed, resumable), then reports and the comparison dataset.
# Original baseline agent only (frozen Optigem prompts, gpt-4.1-mini); no Prompt 2 / Prompt B / judge. Key is asked hidden and never saved or logged.
# Resume after any stop: run the same command again (completed conversations are skipped, no duplicate API calls).
cd experiments/conversation_generation || exit 1
PY=python3
read -s "KEYIN?Paste your OpenAI key, then press Enter: " && echo
[[ "$KEYIN" == sk-* ]] || { echo "That doesn't look like an OpenAI key (sk-...). Stopping."; exit 1; }
export OPENAI_API_KEY="$KEYIN"; unset KEYIN
$PY -I -B src/clean_pipeline.py run --workers 4 --rate 6 --batch-size 50 --max-calls 9000 || { echo "NOT FINISHED. Re-run the same command to resume, then tell Claude the last line."; exit 1; }
$PY -I -B src/clean_pipeline.py report && $PY -I -B src/build_clean_comparison.py && echo "Finished OK. Tell Claude: clean baseline done."

#!/bin/zsh
# Baseline-dialogue extraction (Phase 1). Usage: zsh run_extract_baseline.sh GPT|Gemini|Claude   (about 214 calls to the extractor model of that dialogue source)
cd revision_v8/experiments/baseline_decision_recovery || exit 1
D="$1"; case $D in GPT) V=OPENAI_API_KEY; N=OpenAI;; Gemini) V=GEMINI_API_KEY; N=Gemini;; Claude) V=ANTHROPIC_API_KEY; N=Anthropic;; *) echo "usage: zsh run_extract_baseline.sh GPT|Gemini|Claude"; exit 1;; esac
read -s "KEYIN?Paste your $N key, then press Enter: " && echo
[[ -n "$KEYIN" ]] || { echo "Empty key. Stopping."; exit 1; }
if [[ "$D" == GPT && "$KEYIN" == sk-ant-* ]] || [[ "$D" == Claude && "$KEYIN" != sk-ant-* ]] || [[ "$D" == Gemini && "$KEYIN" == sk-* ]]; then echo "That key does not look like a $N key. Stopping."; exit 1; fi
export $V="$KEYIN"; unset KEYIN
python3 -I -B extract_baseline.py --dialogues $D --workers 4 --max-calls 260 | tee /dev/stderr | grep -q "^Done\.$" && echo "Tell Claude: $D baseline extraction done." || echo "NOT finished: see the message above, then re-run the same command."

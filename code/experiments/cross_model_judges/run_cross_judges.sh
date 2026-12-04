#!/bin/zsh
# Cross-model judge evaluation (Phase 4). Usage: zsh run_cross_judges.sh openai|gemini|anthropic
# Sends 900 frozen judge inputs (450 matched pairs x erroneous/clean target answer) to ONE judge model. Key asked hidden, never saved or logged. Resumable.
cd experiments/cross_model_judges || exit 1
J="$1"; case $J in openai) V=OPENAI_API_KEY;; gemini) V=GEMINI_API_KEY;; anthropic) V=ANTHROPIC_API_KEY;; *) echo "usage: zsh run_cross_judges.sh openai|gemini|anthropic"; exit 1;; esac
read -s "KEYIN?Paste your $J key, then press Enter: " && echo
[[ -n "$KEYIN" ]] || { echo "Empty key. Stopping."; exit 1; }
if [[ "$J" == openai && "$KEYIN" == sk-ant-* ]] || [[ "$J" == anthropic && "$KEYIN" != sk-ant-* ]] || [[ "$J" == gemini && "$KEYIN" == sk-* ]]; then echo "That key does not look like a $J key. Stopping."; exit 1; fi
export $V="$KEYIN"; unset KEYIN
python3 -I -B run_judges.py --judge $J --workers 4 --rate 4 --max-calls 1100 && echo "Done. Tell Claude: $J judge done."

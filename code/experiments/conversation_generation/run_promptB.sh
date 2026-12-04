#!/bin/zsh
# Conversations where the questioning agent is driven by Prompt B (frozen, verbatim) after every client answer.
# Usage: zsh run_promptB.sh all_b2_once [PROVIDER] [MODEL] -> ALL 214 with B2 + open client + clarify-once (existing conversations skipped), then labels
#        zsh run_promptB.sh first_b2_once [PROVIDER] [MODEL] -> B2 + open client + each flagged issue clarified only once, into private/PromptB_<provider>_output_b2_open_once
#        zsh run_promptB.sh first_b2 [PROVIDER] [MODEL] -> revised Prompt B (B2) + open client, only G0a0ff247fe7a, into private/PromptB_<provider>_output_b2_open
#        zsh run_promptB.sh first_open [PROVIDER] [MODEL] -> v3: client prompt reframed to answer openly, only G0a0ff247fe7a, into private/PromptB_<provider>_output_v3_open
#        zsh run_promptB.sh first [PROVIDER] [MODEL]  -> v2 design, only G0a0ff247fe7a, into private/PromptB_<provider>_output_v2
#        zsh run_promptB.sh one [PROVIDER] [MODEL]   -> 2 conversations to check (G00490a86d10d numeric, G0a0ff247fe7a direction)
#        zsh run_promptB.sh all [PROVIDER] [MODEL]   -> all 214, 6 in parallel, then adds the error-turn labels (resumable)
# PROVIDER: openai (default, gpt-4.1-mini) | gemini | anthropic.  Key is asked hidden and never saved.
cd experiments/conversation_generation || exit 1
MODE="${1:-one}"; PROV="${2:-openai}"; MODEL="${3:-gpt-4.1-mini}"
case $PROV in openai) V=OPENAI_API_KEY;; gemini) V=GEMINI_API_KEY;; anthropic) V=ANTHROPIC_API_KEY;; *) echo "unknown provider"; exit 1;; esac
read -s "KEYIN?Paste your $PROV key, then press Enter: " && echo
[[ -n "$KEYIN" ]] || { echo "Empty key. Stopping."; exit 1; }
export $V="$KEYIN"; unset KEYIN
PY=python3
OUT=PromptB_${PROV}_output
if [[ "$MODE" == "all_b2_once" ]]; then
  OUT2=${OUT}_b2_open_once
  $PY -I -B src/generate_chat_B.py --provider $PROV --model "$MODEL" --client-open --policy-prompt B2 --clarify-once --ids-file private/ids_all_214.json --workers 6 --out-dir private/$OUT2 --max-calls 14000
  if [ $? -eq 0 ]; then
    $PY -I -B src/label_error_turns.py $OUT2 ${OUT2}_labels && echo "Finished OK: generated and labelled. Tell Claude: prompt B2 all done."
  else
    echo "NOT FINISHED (credits, rate limit or errors). Re-run the same command to resume, then tell Claude the last line."
  fi
elif [[ "$MODE" == "first_b2_once" ]]; then
  $PY -I -B src/generate_chat_B.py --provider $PROV --model "$MODEL" --client-open --policy-prompt B2 --clarify-once --ids G0a0ff247fe7a --out-dir private/${OUT}_b2_open_once --max-calls 120 \
    && echo "Finished OK. Tell Claude: prompt B2 clarify-once conversation generated." || echo "FAILED (see message above). Tell Claude the last line."
elif [[ "$MODE" == "first_b2" ]]; then
  $PY -I -B src/generate_chat_B.py --provider $PROV --model "$MODEL" --client-open --policy-prompt B2 --ids G0a0ff247fe7a --out-dir private/${OUT}_b2_open --max-calls 120 \
    && echo "Finished OK. Tell Claude: prompt B2 conversation generated." || echo "FAILED (see message above). Tell Claude the last line."
elif [[ "$MODE" == "first_open" ]]; then
  $PY -I -B src/generate_chat_B.py --provider $PROV --model "$MODEL" --client-open --ids G0a0ff247fe7a --out-dir private/${OUT}_v3_open --max-calls 120 \
    && echo "Finished OK. Tell Claude: prompt B v3 open-client conversation generated." || echo "FAILED (see message above). Tell Claude the last line."
elif [[ "$MODE" == "first" ]]; then
  $PY -I -B src/generate_chat_B.py --provider $PROV --model "$MODEL" --ids G0a0ff247fe7a --out-dir private/${OUT}_v2 --max-calls 120 \
    && echo "Finished OK. Tell Claude: prompt B v2 conversation generated." || echo "FAILED (see message above). Tell Claude the last line."
elif [[ "$MODE" == "one" ]]; then
  $PY -I -B src/generate_chat_B.py --provider $PROV --model "$MODEL" --ids G00490a86d10d G0a0ff247fe7a --out-dir private/$OUT --max-calls 200 \
    && echo "Finished OK. Tell Claude: prompt B conversations generated." || echo "FAILED (see message above). Tell Claude the last line."
else
  $PY -I -B src/generate_chat_B.py --provider $PROV --model "$MODEL" --ids-file private/ids_all_214.json --workers 6 --out-dir private/$OUT --max-calls 12000
  if [ $? -eq 0 ]; then
    $PY -I -B src/label_error_turns.py $OUT ${OUT}_labels && echo "Finished OK: generated and labelled. Tell Claude: prompt B all done."
  else
    echo "NOT FINISHED (credits, rate limit or errors). Re-run the same command to resume, then tell Claude the last line."
  fi
fi

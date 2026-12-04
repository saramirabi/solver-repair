#!/bin/zsh
# ONE-PASTE PIPELINE (v2). Tries small models one after another on a 10-conversation smoke test (2 per error family); the first one that
# passes the checks generates all 299 conversations. If no small model works, it tries a PREMIUM agent (gpt-5.5) with a small client,
# which costs more: it continues only if the projected cost is under the cap. The key is asked once (hidden) and never saved.
#   CAP=40   cost cap in dollars for a full run (default 40)       MODEL=<id>  force one small model       AGENT=<id>  force the premium agent
cd experiments/conversation_generation || exit 1
PY=python3
CAP="${CAP:-40}"; FAILED=private/failed_models.txt; touch $FAILED
read -s "OPENAI_API_KEY?Paste your OpenAI key, then press Enter: " && echo
export OPENAI_API_KEY
[[ "$OPENAI_API_KEY" == sk-* ]] || { echo "That doesn't look like a key (should start with sk-). Stopping."; exit 1; }
LIST=$(curl -s https://api.openai.com/v1/models -H "Authorization: Bearer $OPENAI_API_KEY" | grep '"id"' | sed 's/.*"id": "\(.*\)".*/\1/')
[ -z "$LIST" ] && { echo "Could not list models (check the key and credits)."; exit 1; }
if [ -n "$MODEL" ]; then CANDS=("$MODEL"); else CANDS=("${(@f)$(echo "$LIST" | SKIP_FILE=$FAILED $PY -I -B src/pick_model.py)}"); fi
echo "Candidate small models: ${CANDS[@]}"

run_smoke () {   # $1 client model, $2 agent model ("" = same)
  local M="$1" A="$2" TAG; TAG=$(echo "${M}${A:+__agent_$A}_t10" | tr '/' '_')
  echo "== Smoke test: client=$M agent=${A:-same} =="
  AM=(); [ -n "$A" ] && AM=(--agent-model "$A")
  $PY -I -B src/generate.py --provider openai --model "$M" "${AM[@]}" --max-turns 10 --statements private/statements_smoke10.jsonl --workers 5 --max-calls 1500 --out-dir private/conv_${TAG}_smoke
  $PY -I -B src/validate_conversations.py conv_${TAG}_smoke > /dev/null
  SMOKE_TAG=$TAG
  $PY -I -B src/gate_smoke.py conv_${TAG}_smoke $CAP
}
run_full () {    # $1 client model, $2 agent model, $3 tag
  local M="$1" A="$2" TAG="$3"; AM=(); [ -n "$A" ] && AM=(--agent-model "$A")
  echo "== Full run: all 299 conversations (client=$M agent=${A:-same}) =="
  $PY -I -B src/generate.py --provider openai --model "$M" "${AM[@]}" --max-turns 10 --workers 8 --max-calls 20000 --out-dir private/conv_${TAG}
  $PY -I -B src/validate_conversations.py conv_${TAG}
  echo "Finished. Tell Claude: generation finished (client=$M agent=${A:-same})."
}

for M in "${CANDS[@]}"; do
  [ -z "$M" ] && continue
  if run_smoke "$M" ""; then run_full "$M" "" "$SMOKE_TAG"; exit 0; fi
  echo "$M" >> $FAILED
  echo "-- $M did not pass. Trying the next candidate. --"
done

# fallback: premium agent + small client
CLIENT=$(echo "$LIST" | SKIP_FILE=/dev/null $PY -I -B src/pick_model.py | head -1)
AGENT="${AGENT:-gpt-5.5}"
echo "== No small model passed on its own. Trying agent=$AGENT with client=$CLIENT (more expensive, cap \$$CAP) =="
if CLIENT_IN=0.5 CLIENT_OUT=4 AGENT_IN=5 AGENT_OUT=30 run_smoke "$CLIENT" "$AGENT"; then
  CLIENT_IN=0.5 CLIENT_OUT=4 AGENT_IN=5 AGENT_OUT=30 run_full "$CLIENT" "$AGENT" "$SMOKE_TAG"; exit 0
fi
echo "Nothing passed the checks (or the projected cost is over \$$CAP). Stopping before any large spend. Tell Claude: smoke tests stopped."
exit 1

#!/bin/zsh
# LIVE generation of ONE matched clean GPT baseline conversation (G0a0ff247fe7a): original baseline agent (frozen Optigem prompts), gpt-4.1-mini, original statement for the client,
# prefix copied from the existing erroneous baseline, corrected answer at the same turn. No judge / Prompt B. Key is asked hidden and never saved. About 20 API calls.
cd experiments/conversation_generation || exit 1
PY=python3; CID="${1:-G0a0ff247fe7a}"
read -s "KEYIN?Paste your OpenAI key, then press Enter: " && echo
[[ "$KEYIN" == sk-* ]] || { echo "That doesn't look like an OpenAI key. Stopping."; exit 1; }
export OPENAI_API_KEY="$KEYIN"; unset KEYIN
$PY -I -B src/clean_matched.py generate --ids "$CID" --max-calls 60 --out private/clean_matched_gpt || { echo "FAILED. Tell Claude the last line."; exit 1; }
# pairing manifest + summary (no API)
$PY -I -B - <<PYEOF
import json,sys
sys.path.insert(0,"src"); import clean_matched as CM
from pathlib import Path
out=CM.OUT; rec=json.load(open(out/"conversations"/"$CID.json")); val=json.load(open(out/"conversations"/"${CID}_validation.json"))
man=dict(conv_id=rec["conv_id"],problem_id=rec["problem_id"],family=rec["family"],erroneous_baseline="private/GPT_output/$CID.json",original_statement="private/statements_original.jsonl",injected=rec["injected"],correct=rec["correct"],
 target_client_turn=rec["target_client_turn"],target_message_index=rec["target_message_index"],agent_turns_erroneous=val["agent_turns_erroneous"],agent_turns_clean=val["agent_turns_clean"],
 prefix_identical=[c["result"] for c in val["checks"] if c["check"].startswith("dialogue prefix")][0],validation_status=val["validation_status"],config=rec["config"],generation_status=rec["generation_status"])
(out/"manifest.jsonl").write_text(json.dumps(man)+"\n"); print("manifest written")
PYEOF
$PY -I -B src/eval_clean_matched_prep.py
echo "Finished OK. Tell Claude: clean conversation generated."

"""Scoped loader for EVALUATION-partition conversations under approval A-E300 (GENERATOR SIDE ONLY).
Parsing is identical to lib6.load_authorised_turns (Task 2C-6); access requires the approval record and is logged
(conversation id + UTC time + purpose; no content). Never imported by any policy module.
"""

from __future__ import annotations

import datetime
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "step5b_task2c6"))
import lib6  # noqa: E402

CM, C1 = lib6.CM, lib6.C1
APPROVAL = HERE / "A-E300_approval.json"
LOG = HERE / "evaluator_only" / "sealed_access_log.jsonl"


def load_evaluation_turns(conv, purpose):
    if not APPROVAL.exists() or json.loads(APPROVAL.read_text()).get("approval_id") != "A-E300":
        raise PermissionError("A-E300 approval record missing")
    if conv["partition"] != "EVALUATION" or conv["alignment_tier"] not in ("TIER1_ID_AND_CONTENT", "TIER2_CONTENT_ONLY"):
        raise PermissionError(f"{conv['conversation_id']} outside A-E300 scope ({conv['partition']}, {conv['alignment_tier']})")
    with open(LOG, "a") as f:
        f.write(json.dumps({"conversation_id": conv["conversation_id"], "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                            "purpose": purpose}) + "\n")
    if conv["source"] == "gemini":
        z = zipfile.ZipFile(CM.PATHS["gemini_zip"])
        obj, _ = C1.parse_gemini_json(z.read(conv["file"]))
        msgs = obj["obj"] if isinstance(obj, dict) and "obj" in obj else obj
        if isinstance(msgs, dict):
            msgs = msgs.get("obj", msgs)
        turns, k, prev = [], 0, None
        for mi, m in enumerate(msgs):
            key = next(iter(m))
            if key == "Agent":
                prev = m[key]
            elif key == "Client":
                k += 1
                turns.append({"k": k, "message_index": mi, "question": prev, "answer": m[key], "turn_label": None})
        return turns, None
    z = zipfile.ZipFile(CM.PATHS["gpt_zip"])
    text = z.read(conv["file"]).decode("utf-8")
    g = C1.parse_gpt(text)
    turns, k, prev = [], 0, None
    for mi, m in enumerate(g["messages"]):
        if m["speaker"] == "Agent":
            prev = m["text"]
            continue
        k += 1
        turns.append({"k": k, "message_index": mi, "question": prev, "answer": m["text"], "turn_label": m["turn"]})
    return turns, text

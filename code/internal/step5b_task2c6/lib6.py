"""Task 2C-6 shared helpers. Read-only; imports earlier-stage code without modifying it.

AUTHORISED-ONLY LOADER: unlike the Task 2C-3 loader (which parses every archive member into memory), this loader opens
only the archive members of conversations whose content access is AUTHORIZED_DEVELOPMENT in the Task 2C-5 inventory.
"""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
IJCAI = HERE.parents[1]
T2C5 = IJCAI / "internal" / "step5b_task2c5"
sys.path.insert(0, str(T2C5))
import lib5  # noqa: E402

lib4, CM, ML = lib5.lib4, lib5.CM, lib5.ML
C1 = CM.C1
SEED6 = "step5b-task2c6-v1"


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def hk(*p) -> str:
    return hashlib.sha256("|".join([SEED6, *map(str, p)]).encode()).hexdigest()


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def inventory():
    return json.loads((T2C5 / "injection_inventory.json").read_text())


def authorised_conversations(inv=None):
    inv = inv or inventory()
    return [c for c in inv["conversations"] if c["content_access"] == "AUTHORIZED_DEVELOPMENT"]


def load_authorised_turns(conv):
    """Client turns of ONE authorised conversation, read directly from its archive member."""
    if conv["content_access"] != "AUTHORIZED_DEVELOPMENT":
        raise PermissionError(f"{conv['conversation_id']} is sealed")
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


def turn_id(conv_id, t):
    return f"{conv_id}:c{t['k']}" if conv_id.startswith("gemini") else f"{conv_id}:t{t['turn_label']}"

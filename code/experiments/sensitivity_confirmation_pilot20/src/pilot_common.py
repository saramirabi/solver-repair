"""Shared paths and EVALUATION-SIDE helpers for the sensitivity-confirmation pilot (pilot20).

Firewall: this module touches frozen evaluation data and the sealed archives. It must never be imported by any
LIVE module (src/live_*.py). tests/test_firewall.py enforces this statically and at run time.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import sys
import zipfile
from pathlib import Path

PILOT = Path(__file__).resolve().parents[1]
ROOT = PILOT.parents[1]                      # .
INTERNAL = ROOT / "internal"
E300 = INTERNAL / "step5c_eval300_PENDING_APPROVAL"
T6 = INTERNAL / "step5c_task6_independent_evaluation"
T1 = INTERNAL / "step5c_task1_controlled_injection_100"

EVAL_ONLY = PILOT / "evaluation_only"
LIVE_IN = PILOT / "live_input"
LIVE_OUT = PILOT / "live_output"
AUDIT = PILOT / "audit"
SEED = 2027

for p in (INTERNAL / "step4", INTERNAL / "step4" / "src", INTERNAL / "step5b" / "src", INTERNAL / "step5b_task2c6", T1):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def jl(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def dump_jsonl(p, rows):
    Path(p).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def hkey(*parts) -> str:
    return hashlib.sha256("|".join(str(x) for x in parts).encode()).hexdigest()


# ------------------------------------------------------------------ frozen Eval300 records (read-only)
def frozen_records():
    labels = {r["problem_id"]: r for r in jl(T6 / "consequence_labels_300.jsonl")}
    specs = {r["intervention_id"]: r for r in jl(E300 / "evaluator_only" / "injection_specifications_300.jsonl")}
    sel = {r["problem_id"]: r for r in jl(E300 / "evaluator_only" / "selected_300.jsonl")}
    claude = {r["condition_id"]: r for r in jl(E300 / "claude_policy" / "claude_policy_decisions.jsonl")}
    inj = {r["condition_id"]: r for r in jl(E300 / "injected_conversations.jsonl")}
    clean = {r["condition_id"]: r for r in jl(E300 / "clean_control_conversations.jsonl")}
    return labels, specs, sel, claude, inj, clean


FROZEN_INPUTS = [T6 / "consequence_labels_300.jsonl", T6 / "consequence_label_freeze_manifest.json",
                 E300 / "evaluator_only" / "injection_specifications_300.jsonl", E300 / "evaluator_only" / "selected_300.jsonl",
                 E300 / "claude_policy" / "claude_policy_decisions.jsonl", E300 / "injected_conversations.jsonl",
                 E300 / "clean_control_conversations.jsonl", E300 / "injection_dataset_freeze_manifest_300.json",
                 E300 / "predictions_freeze_manifest_300.json"]


# ------------------------------------------------------------------ sealed full conversations (logged to THIS pilot's log)
def load_full_turns(conversation_id: str, purpose: str):
    """Full original conversation turns from the sealed archive. Same parsing as the frozen sealed_loader, but the
    access is logged in pilot20's own evaluation_only log so no frozen file is touched."""
    import lib6  # noqa: E402
    inv = {c["conversation_id"]: c for c in lib6.inventory()["conversations"]}
    conv = inv[conversation_id]
    if conv["partition"] != "EVALUATION" or conv["alignment_tier"] not in ("TIER1_ID_AND_CONTENT", "TIER2_CONTENT_ONLY"):
        raise PermissionError(f"{conversation_id} outside the Eval300 scope")
    with open(EVAL_ONLY / "sealed_access_log.jsonl", "a") as f:
        f.write(json.dumps({"conversation_id": conversation_id, "purpose": purpose,
                            "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}) + "\n")
    CM, C1 = lib6.CM, lib6.C1
    if conv["source"] == "gemini":
        obj, _ = C1.parse_gemini_json(zipfile.ZipFile(CM.PATHS["gemini_zip"]).read(conv["file"]))
        msgs = obj["obj"] if isinstance(obj, dict) and "obj" in obj else obj
        if isinstance(msgs, dict):
            msgs = msgs.get("obj", msgs)
        out = []
        for m in msgs:
            key = next(iter(m))
            out.append({"speaker": ROLE.get(key, "generator"), "raw_role": key, "text": m[key]})
        return out
    g = C1.parse_gpt(zipfile.ZipFile(CM.PATHS["gpt_zip"]).read(conv["file"]).decode("utf-8"))
    return [{"speaker": ROLE.get(m["speaker"], "generator"), "raw_role": m["speaker"], "text": m["text"]} for m in g["messages"]]


# FIX (12 Nov 2026): v1 of this loader mapped every non-"Agent" role to "user", so the generator roles "Summary" and
# "Missing Information" were treated as user turns. Only "Client" is the user (as in the frozen sealed_loader).
# Impact audit: audit/loader_bug_audit.json.
ROLE = {"Agent": "agent", "Client": "user"}

#!/usr/bin/env python3
"""EVALUATION PREPARATION ONLY (kept separate from generation). Reads private/clean_matched_gpt/manifest.jsonl and the paired dialogues, and writes a per-pair feature table for the later comparison:
clarification-style questions on the target topic, total confirmation-style questions, agent turns, whether the agent asked about the target value after the target turn.
It computes NO new consequence labels and never feeds anything to a questioning agent. Existing frozen labels are joined by problem id only when the analysis is run."""
import csv, json, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]; OUT = HERE / "private" / "clean_matched_gpt"
LENIENT = re.compile(r"did you mean|are you sure|unusual|unexpected|mistake|typo|usually|typically|negative|a loss|incorrect|really want|confirm|clarify|double-check|make sure|is that correct|just to be sure|verify", re.I)
rows = []
for line in open(OUT / "manifest.jsonl"):
    m = json.loads(line)
    if m.get("generation_status") != "OK": continue
    clean = json.load(open(OUT / "conversations" / f"{m['conv_id']}.json"))["dialogue"]; err = json.load(open(HERE / "private" / "GPT_output" / f"{m['conv_id']}.json"))["dialogue"]; t = m["target_message_index"]
    q = lambda D: sum(bool(LENIENT.search(x["Agent"])) and "?" in x["Agent"] for x in D if "Agent" in x)
    after = lambda D: [x["Agent"] for x in D[t + 1:] if "Agent" in x][:1]
    rows.append(dict(conv_id=m["conv_id"], family=m["family"], agent_turns_erroneous=sum("Agent" in x for x in err), agent_turns_clean=sum("Agent" in x for x in clean), confirm_questions_erroneous=q(err), confirm_questions_clean=q(clean),
                     next_agent_reply_is_confirmation_erroneous=bool(any(LENIENT.search(a) and "?" in a for a in after(err))), next_agent_reply_is_confirmation_clean=bool(any(LENIENT.search(a) and "?" in a for a in after(clean)))))
with open(OUT / "eval_prep_pairs.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["conv_id"]); w.writeheader(); w.writerows(rows)
print(f"{len(rows)} generated pair(s) prepared -> {OUT/'eval_prep_pairs.csv'}")

#!/usr/bin/env python3
"""Merges a base run and a fill run into the final conversation set. For each problem: use the base conversation if it contains the
injected error, else the fill conversation if it does, else leave it out (reported). Records the generator model per conversation.
Usage: merge_final.py <base_folder> <fill_folder>. Prints counts only."""
import collections, csv, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]
base, fill = sys.argv[1], sys.argv[2]
key = json.loads((HERE.parent / "error_types_solver" / "evaluation_only" / "conversation_key.json").read_text())
def rep(folder):
    p = HERE / "private" / f"validation_report_{folder}.csv"
    return {r["conv_id"]: r for r in csv.DictReader(open(p))} if p.exists() else {}
def conv(folder, cid):
    p = HERE / "private" / folder / f"{cid}.json"
    return json.loads(p.read_text()) if p.exists() else None
RB, RF = rep(base), rep(fill)
out, src = [], collections.Counter(); missing = collections.Counter()
for cid, k in key.items():
    for name, R in ((base, RB), (fill, RF)):
        r = R.get(cid)
        if r and r.get("status") == "OK" and r.get("error_present_in_client_text") == "True":
            s = conv(name, cid)
            out.append({"conversation_id": cid, "generator_model": s.get("model"), "run": name, "family": k["family"],
                        "messages": [{"speaker": "agent" if "Agent" in m else "user", "text": list(m.values())[0]} for m in s["dialogue"]]})
            src[name] += 1; break
    else:
        missing[k["family"]] += 1
(HERE / "private" / "conversations_final.jsonl").write_text("".join(json.dumps(o) + "\n" for o in out))
fam = collections.Counter(o["family"] for o in out)
print("final conversations:", len(out), "of", len(key), "| by run:", dict(src), "| by family:", dict(fam), "| without the error (left out):", dict(missing))

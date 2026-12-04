#!/usr/bin/env python3
"""EVALUATION SIDE. Checks each generated conversation: finished by the agent's farewells, and the injected error really appears
in the client's messages. Writes validation_report.csv and conversations_final.jsonl (Agent/Client messages only, no generator
summaries). Prints counts only."""
import csv, json, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]
ET = HERE.parent / "error_types_solver"
sys.path.insert(0, str(ET))
import textrules as TR  # noqa: E402
D_NAME = sys.argv[1] if len(sys.argv) > 1 else "conversations_raw"
key = json.loads((ET / "evaluation_only" / "conversation_key.json").read_text())
rows, final = [], []
for cid, k in key.items():
    p = HERE / "private" / D_NAME / f"{cid}.json"
    if not p.exists():
        rows.append({"conv_id": cid, "family": k["family"], "status": "MISSING"}); continue
    s = json.loads(p.read_text()); D = s["dialogue"]
    client = " ".join(m["Client"] for m in D if "Client" in m)
    ctoks = {TR.norm(t[2]) for t in TR.tokens(client)}
    present, leaked = [], []
    for e in k["edits"]:
        if e["kind"] == "objective_sense":
            new_dir = "minimi" if "max" in e["old_raw"].lower() else "maximi"
            old_dir = "maximi" if new_dir == "minimi" else "minimi"
            present.append(new_dir in client.lower()); leaked.append(old_dir in client.lower())
            continue
        old_n = TR.norm(e["old_raw"])
        newtxt = TR.render_token(e["old_raw"], e["new_raw"], e["family"]) if e["family"] != "SIGN" else None
        if e["family"] == "SIGN":
            present.append(bool(re.search(r"-\s?\$?" + re.escape(old_n), client)))
        else:
            present.append(TR.norm(newtxt) in ctoks)
        leaked.append(old_n in ctoks and e["family"] != "SWAP")
    rows.append({"conv_id": cid, "family": k["family"], "status": "OK" if s.get("done") and not s.get("error") else "INCOMPLETE",
                 "turns": len(D), "agent_farewell_p1": s["flags"].get("p1_ended_by_agent"), "agent_farewell_p3": s["flags"].get("p3_ended_by_agent"),
                 "turn_cap_reached": s["flags"].get("turn_cap_reached", False),
                 "error_present_in_client_text": all(present), "original_value_also_present": any(leaked), "n_calls": s["n_calls"]})
    if rows[-1]["status"] == "OK":
        final.append({"conversation_id": cid, "messages": [{"speaker": "agent" if "Agent" in m else "user", "text": list(m.values())[0]} for m in D]})
keys = list(dict.fromkeys(x for r in rows for x in r))
with open(HERE / "private" / f"validation_report_{D_NAME}.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
(HERE / "private" / f"conversations_final_{D_NAME}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in final))
import collections
print("conversations:", len(rows), "| status", dict(collections.Counter(r["status"] for r in rows)),
      "| both farewells", sum(bool(r.get("agent_farewell_p1") and r.get("agent_farewell_p3")) for r in rows),
      "| error present", sum(bool(r.get("error_present_in_client_text")) for r in rows),
      "| by family:", {f: sum(1 for r in rows if r["family"] == f and r.get("error_present_in_client_text")) for f in sorted({r["family"] for r in rows})})

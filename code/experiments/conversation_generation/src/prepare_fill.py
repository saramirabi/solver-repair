#!/usr/bin/env python3
"""Lists the conversations of a finished run whose injected error does NOT appear in the client's messages and writes
private/statements_fill.jsonl (same statements, to be regenerated with a second model). Prints counts only."""
import csv, json, sys, collections
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]
base = sys.argv[1]                                              # e.g. conv_gpt-4.1-mini_t10
R = {r["conv_id"]: r for r in csv.DictReader(open(HERE / "private" / f"validation_report_{base}.csv"))}
E = [json.loads(x) for x in open(HERE / "private" / "statements_erroneous.jsonl")]
need = [e for e in E if R.get(e["conv_id"], {}).get("error_present_in_client_text") != "True"]
(HERE / "private" / "statements_fill.jsonl").write_text("".join(json.dumps(e) + "\n" for e in need))
key = json.loads((HERE.parent / "error_types_solver" / "evaluation_only" / "conversation_key.json").read_text())
print("conversations needing regeneration:", len(need), dict(collections.Counter(key[e["conv_id"]]["family"] for e in need)))

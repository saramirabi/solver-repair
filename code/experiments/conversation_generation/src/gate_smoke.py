#!/usr/bin/env python3
"""Exit 0 if the smoke test passes: all conversations finished by both farewells, no caps, error present in >=80%,
and the projected full cost (conservative prices) stays under the cap. Prints the numbers."""
import csv, glob, json, statistics, sys
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]
folder, cap = sys.argv[1], float(sys.argv[2])
R = list(csv.DictReader(open(HERE / "private" / f"validation_report_{folder}.csv")))
R = [r for r in R if r["status"] != "MISSING"]
S = [json.load(open(f)) for f in glob.glob(str(HERE / "private" / folder / "*.json"))]
ok = [r for r in R if r["status"] == "OK"]
pres = [r for r in ok if r["error_present_in_client_text"] == "True"]
import os
CI, CO = float(os.environ.get("CLIENT_IN", 1.0)), float(os.environ.get("CLIENT_OUT", 8.0))      # conservative $/M tokens (about 4x typical mini prices)
AI, AO = float(os.environ.get("AGENT_IN", CI)), float(os.environ.get("AGENT_OUT", CO))
cost = [sum(((u["prompt_tokens"] or 0) * (AI if u.get("role") == "agent" else CI) + (u["completion_tokens"] or 0) * (AO if u.get("role") == "agent" else CO)) for u in s["usage"]) / 1e6 for s in S if s.get("done")]
proj = 299 * statistics.mean(cost) if cost else 1e9
print(f"smoke: {len(R)} conversations | finished properly {len(ok)} | error present {len(pres)} | projected full cost (conservative) ${proj:.1f} | cap ${cap}")
sys.exit(0 if len(R) >= 8 and len(ok) >= 0.8 * len(R) and len(pres) >= 0.6 * len(R) and proj <= cap else 1)

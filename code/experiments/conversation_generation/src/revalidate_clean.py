#!/usr/bin/env python3
"""Re-validate SAVED clean conversations with validation v2 (no API call, nothing overwritten). Output: results/study2/validation_v2/<model>_revalidation.{json,md}.
Shows how v2 changes the previously reported v1 statuses (audit trail)."""
import argparse, collections, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean_pipeline as P, clean_validation_v2 as V2
ap = argparse.ArgumentParser(); ap.add_argument("--provider", default="openai"); a = ap.parse_args()
P.configure(a.provider); S = P.load_sources(); D = P.OUT / "conversations"; out = HERE / "results" / "study2" / "validation_v2"; rows = []
for f in sorted(D.glob("*.json")):
    if f.name.endswith("_validation.json") or "_MOCK" in f.name: continue
    cid = f.stem; rec = json.load(open(f)); base = json.load(open(P.BASE_DIR / f"{cid}.json")); meta = P.build_meta(cid, S)
    v1 = json.load(open(D / f"{cid}_validation.json")); v2 = V2.validate_clean_v2(rec, base, meta, S["orig"][cid])
    rows.append(dict(conv_id=cid, family=meta["family"], v1=v1["validation_status"], v2=v2["validation_status"], v1_flags=[c["check"] for c in v1["checks"] if c["result"] != "PASS"], v2_flags=[(c["check"], c["detail"][:80]) for c in v2["checks"] if c["result"] != "PASS"]))
(out / f"{P.PROVIDERS[a.provider]['label'].lower()}_revalidation.json").write_text(json.dumps(rows, indent=1))
tr = collections.Counter((r["v1"], r["v2"]) for r in rows); lab = P.PROVIDERS[a.provider]["label"]
L = [f"# {lab}: previously reported (v1) vs parameter-aware (v2) validation of the saved clean conversations", "", f"{len(rows)} conversations re-validated; the v1 outputs in the {lab} results directory are untouched.", "", "| v1 status | v2 status | Count |", "|---|---|---|"] + [f"| {a_} | {b_} | {n} |" for (a_, b_), n in sorted(tr.items())]
L += ["", "## The conversations flagged by v1 (failed or review)", "", "| Conversation | Family | v1 | v2 | v2 remaining flags |", "|---|---|---|---|---|"] + [f"| {r['conv_id']} | {r['family']} | {r['v1']} | {r['v2']} | {'; '.join(c + ' (' + d + ')' for c, d in r['v2_flags']) or 'none'} |" for r in rows if r["v1"] != "VALID_PAIR"]
new = [r for r in rows if r["v1"] == "VALID_PAIR" and r["v2"] != "VALID_PAIR"]
L += ["", f"## Conversations valid under v1 but flagged by v2 (stricter checks added in v2): {len(new)}", ""] + [f"- {r['conv_id']} ({r['family']}): {r['v2']}: {'; '.join(c for c, _ in r['v2_flags'])}" for r in new]
(out / f"{lab.lower()}_revalidation.md").write_text("\n".join(L) + "\n"); print("\n".join(L))

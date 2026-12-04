#!/usr/bin/env python3
"""Apply validation v2.1 (post-hoc) to SAVED clean conversations of a provider; no API call; outputs under results/study2/validation_v2/ only."""
import argparse, collections, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean_pipeline as P, clean_validation_v2_1 as V21, clean_validation_v2 as V2
ap = argparse.ArgumentParser(); ap.add_argument("--provider", required=True); a = ap.parse_args(); P.configure(a.provider); S = P.load_sources(); D = P.OUT / "conversations"; rows = []
for f in sorted(D.glob("*.json")):
    if f.name.endswith("_validation.json") or "_MOCK" in f.name: continue
    cid = f.stem; rec = json.load(open(f)); base = json.load(open(P.BASE_DIR / f"{cid}.json")); meta = P.build_meta(cid, S); old = json.load(open(D / f"{cid}_validation.json")); new = V21.validate_clean_v2_1(rec, base, meta, S["orig"][cid])
    rows.append(dict(conv_id=cid, family=meta["family"], stored=old["validation_status"], v2_1=new["validation_status"], flags=[c["check"][:70] for c in new["checks"] if c["result"] != "PASS"]))
lab = P.PROVIDERS[a.provider]["label"].lower(); out = HERE / "results" / "study2" / "validation_v2"; (out / f"{lab}_revalidation_v2_1.json").write_text(json.dumps(rows, indent=1))
tr = collections.Counter((r["stored"], r["v2_1"]) for r in rows)
L = [f"# {lab}: stored validation vs v2.1 (POST-HOC amendment)", "", f"{len(rows)} saved conversations; stored statuses are untouched (GPT: v1; Gemini: frozen v2).", "", "| Stored | v2.1 | Count |", "|---|---|---|"] + [f"| {x} | {y} | {n} |" for (x, y), n in sorted(tr.items())]
(out / f"{lab}_revalidation_v2_1.md").write_text("\n".join(L) + "\n"); print("\n".join(L))

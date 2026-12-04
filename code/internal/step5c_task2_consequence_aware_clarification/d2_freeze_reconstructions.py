#!/usr/bin/env python3
"""Archive and freeze the blind reconstructions (R1, R2), check provenance against the permitted text, and measure
coverage WITHOUT Gold IR. Run: python3 -I -B d2_freeze_reconstructions.py <scratch_recon_dir>
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from d1_models import to_linear, validate_provenance  # noqa: E402

SRC = Path(sys.argv[1])
(HERE / "reconstruction_io").mkdir(exist_ok=True)
for f in ("r1_input.json", "r2_input.json", "r1_models.jsonl", "r2_models.jsonl"):
    shutil.copy(SRC / f, HERE / "reconstruction_io" / f)
cov = {}
for tr, inp, outp, name in (("R1", "r1_input.json", "r1_models.jsonl", "dialogue_only_reconstructed_models.jsonl"),
                            ("R2", "r2_input.json", "r2_models.jsonl", "task_informed_reconstructed_models.jsonl")):
    cases = {c["case_id"]: c for c in json.loads((HERE / "reconstruction_io" / inp).read_text())["cases"]}
    rows, seen = [], set()
    for line in (HERE / "reconstruction_io" / outp).read_text().splitlines():
        if not line.strip():
            continue
        try:
            m = json.loads(line)
        except json.JSONDecodeError:
            continue
        cid = m.get("case_id")
        if cid not in cases or cid in seen:
            continue
        seen.add(cid)
        c = cases[cid]
        text = (c.get("problem_statement") or "") + "\n" + "\n".join(f"{t['agent']}\n{t['user']}" for t in c.get("dialogue_so_far", [])) + "\n" + (c["agent_question"] or "")
        bad = validate_provenance(m, text)
        # values whose span is not verbatim are removed (kept missing), never repaired
        if bad:                                   # null every value whose span is not verbatim (never repaired)
            from d1_models import span_ok
            for t in m.get("objective", {}).get("coefficients", []):
                if t.get("value") is not None and not (t.get("span") and span_ok(t["span"], text)):
                    t["value"] = None
            for con in m.get("constraints", []):
                for t in con.get("terms", []) or []:
                    if t.get("value") is not None and not (t.get("span") and span_ok(t["span"], text)):
                        t["value"] = None
                for k in ("rhs", "fraction", "factor"):
                    d = con.get(k)
                    if isinstance(d, dict) and d.get("value") is not None and not (d.get("span") and span_ok(d["span"], text)):
                        d["value"] = None
            if "sense_span" in bad:
                m["objective"]["sense"] = None
        lin, why = to_linear(m)
        n_null = sum(1 for t in m.get("objective", {}).get("coefficients", []) if t.get("value") is None) + \
            sum(1 for con in m.get("constraints", []) for t in (con.get("terms") or []) if t.get("value") is None) + \
            sum(1 for con in m.get("constraints", []) for k in ("rhs", "fraction", "factor") if isinstance(con.get(k), dict) and con[k].get("value") is None)
        rows.append({"case_id": cid, "track": tr, "model": m, "provenance_violations": bad, "provenance_ok": not bad,
                     "n_missing_values_before_answer": n_null, "complete_before_answer": lin is not None, "incomplete_reason": why,
                     "n_asked_slots": len(m.get("asked_slots") or []), "provenance": f"CLAUDE_CODE_SUBAGENT_BLIND_RECONSTRUCTION ({tr})"})
    for cid in cases:
        if cid not in seen:
            rows.append({"case_id": cid, "track": tr, "model": None, "provenance_ok": False, "complete_before_answer": False,
                         "incomplete_reason": "no reconstruction returned", "n_asked_slots": 0})
    (HERE / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    cov[tr] = {"n_cases": len(cases), "returned": len(seen), "provenance_ok": sum(r["provenance_ok"] for r in rows),
               "complete_before_answer": sum(r["complete_before_answer"] for r in rows),
               "with_asked_slots": sum(r["n_asked_slots"] > 0 for r in rows),
               "missing_values_before_answer_total": sum(r.get("n_missing_values_before_answer", 0) for r in rows),
               "sha256": hashlib.sha256((HERE / name).read_bytes()).hexdigest()}
(HERE / "model_reconstruction_coverage.json").write_text(json.dumps({"about": "Coverage measured without Gold IR; frozen before any gold comparison.", **cov}, indent=1) + "\n")
print(json.dumps(cov, indent=0))

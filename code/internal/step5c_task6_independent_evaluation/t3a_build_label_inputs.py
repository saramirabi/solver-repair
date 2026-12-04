#!/usr/bin/env python3
"""Builds the RESTRICTED label-input bundle (labelling/label_inputs/) containing only what the label generator may use:
injection specifications (reference + injected values), gold-problem references, and the clean answers (for the clean
control check). It never opens prediction, policy-output, harness or key files.
Run: python3 -I -B t3a_build_label_inputs.py
"""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent / "step5c_eval300_PENDING_APPROVAL"
OUT = HERE / "labelling/label_inputs"
SPEC_FIELDS = ("intervention_id", "conversation_id", "problem_id", "category", "nominal_family", "changes", "protocol_scope", "integer_model")


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    specs = [{k: s[k] for k in SPEC_FIELDS} for s in jl(E / "evaluator_only/injection_specifications_300.jsonl")]
    gold = {s["problem_id"]: s["gold_problem"] for f in ("selected_300.jsonl", "reserve_300.jsonl") for s in jl(E / "evaluator_only" / f)}
    gold = {s["problem_id"]: gold[s["problem_id"]] for s in specs}
    clean = {c["conversation_id"]: c["answer"] for c in jl(E / "clean_control_conversations.jsonl")}
    (OUT / "specs.jsonl").write_text("".join(json.dumps(s) + "\n" for s in specs))
    (OUT / "gold_refs.json").write_text(json.dumps(gold, indent=1) + "\n")
    (OUT / "clean_answers.json").write_text(json.dumps(clean, indent=1, ensure_ascii=False) + "\n")
    man = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(OUT.iterdir()) if f.name != "bundle_manifest.json"}
    (OUT / "bundle_manifest.json").write_text(json.dumps({"sources": ["evaluator_only/injection_specifications_300.jsonl", "evaluator_only/selected_300.jsonl",
                                                                      "evaluator_only/reserve_300.jsonl", "clean_control_conversations.jsonl (answers only)"],
                                                          "files": man}, indent=1) + "\n")
    print(len(specs), len(gold), len(clean))


if __name__ == "__main__":
    main()

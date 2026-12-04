#!/usr/bin/env python3
"""Readiness checks to run immediately before any evaluation run. Pure function readiness(cfg, dataset, root_override=None)
returns a list of checks; main() prints them. For the sealed dataset it checks configuration only (no content read).

Run: python3 -I -B evaluation_readiness_checks.py --dataset dev100
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
POLICY_FILES = ["policy_adapter.py", "b2_frozen.py", "b6v2_policies.py", "evidence_rules_v2.py"]
FORBIDDEN_IN_POLICY = re.compile(r"consequence_labels|injection_specifications|selected_conversations|gold_context|load_gold|gold_problem|"
                                 r"task_informed|problem_statement|simulated_user|private_condition_keys|import evaluator|from evaluator|evaluator\.|open\(|read_text|jsonl")
FORBIDDEN_FIELDS = {"specification", "family", "category", "consequence_class", "gold", "reference_value", "clean_answer", "later_turns", "problem_statement", "label"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def readiness(cfg, dataset, policy_sources=None):
    R = []

    def add(i, n, ok, d=""):
        R.append({"id": i, "name": n, "result": "PASS" if ok else "FAIL", "detail": str(d)[:300]})
    reg = json.loads((HERE / cfg["policy_registry"]).read_text())
    bad = [(p["policy_id"], f) for p in reg["policies"] for f, h in (p.get("source_hashes") or {}).items() if sha((HERE / f).resolve()) != h]
    add("R1", "Policy sources match the registry hashes (no change after freeze)", not bad, bad[:5])
    src = policy_sources or {f: (HERE / f).read_text() for f in POLICY_FILES}
    hits = {f: sorted(set(FORBIDDEN_IN_POLICY.findall(s))) for f, s in src.items()}
    add("R2", "Policy-side Task 5 modules reference no labels, specifications, Gold IR, statements, simulator or evaluator and read no files", not any(hits.values()), hits)
    pols = set(cfg["policies"])
    regd = {p["policy_id"]: p for p in reg["policies"]}
    add("R3", "Every configured policy is registered and deployable", pols <= set(regd) and all(regd[p]["deployable"] for p in pols), sorted(pols - set(regd)))
    ds = cfg["datasets"][dataset]
    if ds.get("sealed"):
        add("R4", "Sealed dataset: content NOT read (approval required before selection)", True, "configuration-only check")
        return R
    root = (HERE / ds["root"]).resolve()
    conds = [c for f in ds["condition_files"] for c in jl(root / f)]
    extra = sorted({k for c in conds for k in c} - {"condition_id", "conversation_id", "problem_id", "source", "site_client_turn", "dialogue_prefix", "question",
                                                    "n_later_turns_excluded", "condition", "answer"})
    leak = sorted({k for c in conds for k in c if k.lower() in FORBIDDEN_FIELDS})
    add("R4", "Condition files carry only agent-facing fields plus ids (no labels/spec/gold/clean answer/later turns)", not extra and not leak, extra + leak)
    fut = [c["condition_id"] for c in conds if "site_client_turn" in c and any((t.get("client_turn") or 0) >= c["site_client_turn"] for t in c["dialogue_prefix"])]
    add("R5", "No future turns in any prefix", not fut, fut[:5])
    probs = {}
    for c in conds:
        probs.setdefault(c["problem_id"], []).append(c["condition_id"])
    add("R6", "Each problem has exactly one injected and one clean condition", all(sorted(x[-3:] for x in v) == ["EAN", "INJ"] for v in probs.values()),
        [p for p, v in probs.items() if len(v) != 2][:5])
    if dataset != "dev100" and (HERE / ds["root"]).exists():
        dev = {json.loads(l)["problem_id"] for l in open(HERE.parent / "step5c_task1_controlled_injection_100/injected_conversations.jsonl")}
        ov = sorted(set(probs) & dev)
        add("R7", "No development problem reused in this dataset", not ov, ov[:5])
    else:
        add("R7", "No development problem reused (dev100 is the development set itself; check applies to independent datasets)", True, "n/a for dev100")
    a = ds.get("artifacts", {})
    if a.get("r1_models"):
        r1 = {p["conversation_id"] for p in jl(root / a["r1_models"])}
        miss = sorted({c["conversation_id"] for c in conds} - r1)
        add("R8", "Upstream R1 reconstruction present for every conversation", not miss, miss[:5])
    else:
        add("R8", "Upstream artifacts not configured for this dataset (policies receive None; documented)", True)
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dev100")
    a = ap.parse_args()
    cfg = yaml.safe_load((HERE / "evaluation_config.yaml").read_text())
    R = readiness(cfg, a.dataset)
    for c in R:
        print(f"{c['id']} {c['result']}  {c['name']}" + (f" [{c['detail']}]" if c["result"] == "FAIL" else ""))
    print(f"{sum(c['result'] == 'PASS' for c in R)}/{len(R)} PASS")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Step 5B Task 2C-3 — read-only validation of all audit deliverables. Writes validation_results.json.
Exit code 0 iff every check passes.   python3 -I internal/step5b_task2c3/validate_audit.py
"""

from __future__ import annotations

import csv
import json
import math
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import C1, HERE, IJCAI, PATHS, hkey, load_gold_all, sha256_file, verify_sources  # noqa: E402

PROTECTED_GLOBS = ["internal/step4/**/*", "internal/step5a_task6/**/*", "internal/step5a_task7/**/*",
                   "internal/step5a_task7a/**/*", "internal/step5b/**/*", "internal/step5b_task2b/**/*",
                   "internal/step5b_task2c1/**/*", "internal/step5b_task2c2/**/*",
                   "external/nl4opt-competition/generation_data/*.jsonl", "step*.md", "step*.json", "README.md"]
DECISION_FIELDS = ["reviewer_id", "review_date", "decision_interpretation", "decision_mapping_status",
                   "decision_correctness_status", "decision_intervention_eligibility", "decision_treatment",
                   "answers_to_questions", "rationale", "confidence", "needs_second_reviewer"]


def protected_hashes():
    out = {}
    for g in PROTECTED_GLOBS:
        for p in sorted(IJCAI.glob(g)):
            if p.is_file() and "__pycache__" not in p.parts:
                out[str(p.relative_to(IJCAI))] = sha256_file(p)
    return out


def load_outputs():
    return {
        "cases": json.loads((HERE / "human_review_cases.json").read_text()),
        "csv": list(csv.DictReader(open(HERE / "human_review_template.csv"))),
        "cands": [json.loads(l) for l in (HERE / "error_candidate_inventory.jsonl").read_text().splitlines() if l.strip()],
        "inv": json.loads((HERE / "full_corpus_inventory.json").read_text()),
        "plan": json.loads((HERE / "sampling_plan.json").read_text()),
        "feas": json.loads((HERE / "sample_feasibility.json").read_text()),
        "recon": json.loads((HERE / "task2c2_reconciliation.json").read_text()),
    }


def reselect(cands, cfg):
    """Independent re-implementation of the prespecified selection rule."""
    out = {}
    for part in ("DEVELOPMENT", "EVALUATION"):
        g = defaultdict(list)
        for c in cands:
            if c["sampling"]["in_frame"] and c["partition"] == part:
                g[c["sampling"]["stratum"]].append(c)
        used, sel = set(), []
        for s in sorted(g):
            items = sorted(g[s], key=lambda c: hkey("sample", c["turn_id"]))
            q = min(max(cfg["min_per_stratum"], math.ceil(cfg["within_stratum_fraction"] * len(items))), cfg["max_per_stratum"], len(items))
            if "NO_MODEL_CONTENT" in s:
                q = min(q, cfg["no_model_content_cap"])
            k = 0
            for c in items:
                if k >= q:
                    break
                if cfg["one_turn_per_conversation"] and c["cluster_conversation"] in used:
                    continue
                sel.append(c["turn_id"])
                used.add(c["cluster_conversation"])
                k += 1
        out[part] = sorted(sel)
    return out


def run_checks(o, baseline, archives=True):
    checks = []

    def add(cid, desc, ok, detail=None):
        checks.append({"id": cid, "check": desc, "result": "PASS" if ok else "FAIL", "detail": detail})

    queue = json.loads((PATHS["t2c2"] / "manual_review_queue.json").read_text())
    qids = [i["turn_id"] for i in queue["items"]]
    cids = [c["turn_id"] for c in o["cases"]["cases"]]
    must = {"gemini:train:43:c4", "gemini:train:377:c3", "gemini:train:391:c4", "gemini:train:462:c2",
            "gemini:train:616:c5", "gemini:train:674:c6", "gpt:5:t5"}
    add("T1", "All seven human-review cases included (match the Task 2C-2 queue and the brief's list)",
        sorted(cids) == sorted(qids) and set(cids) == must and len(cids) == 7, {"cases": cids})
    filled_json = [c["turn_id"] for c in o["cases"]["cases"] if any(v not in ("", None) for v in c["human_decision"].values())]
    filled_csv = [r["case_id"] for r in o["csv"] if any((r.get(f) or "") != "" for f in DECISION_FIELDS)]
    add("T2", "Human-decision fields remain unfilled (JSON and CSV)", not filled_json and not filled_csv and len(o["csv"]) > 0,
        {"filled_json": filled_json, "filled_csv": filled_csv, "csv_rows": len(o["csv"])})

    ids = [c["candidate_id"] for c in o["cands"]]
    add("T3", "Candidate turn IDs are unique", len(ids) == len(set(ids)), {"n": len(ids)})

    bad_ref = []
    if archives:
        gz, pz = zipfile.ZipFile(PATHS["gemini_zip"]), zipfile.ZipFile(PATHS["gpt_zip"])
        cache = {}
        for c in o["cands"]:
            f = c["dialogue_file"]
            if f not in cache:
                if c["source"] == "gemini":
                    obj, _ = C1.parse_gemini_json(gz.read(f))
                    cache[f] = [next(iter(m.values())) if "Client" in m else None for m in obj]
                else:
                    cache[f] = [m["text"] if m["speaker"] == "Client" else None
                                for m in C1.parse_gpt(pz.read(f).decode("utf-8"))["messages"]]
            msgs = cache[f]
            if c["message_index"] >= len(msgs) or msgs[c["message_index"]] != c["user_answer"]:
                bad_ref.append(c["candidate_id"])
    add("T4", "Every candidate references a real canonical dialogue turn (verbatim re-read from the archive)",
        archives and not bad_ref, {"mismatches": bad_ref[:20], "n_bad": len(bad_ref)})

    gold = load_gold_all()
    bad_gold = [c["candidate_id"] for c in o["cands"] if c["gold_record"] and
                gold.get((c["gold_record"]["split"], c["gold_record"]["line"]), (None,))[0] != c["gold_record"]["hash_id"]]
    tier_bad = [c["candidate_id"] for c in o["cands"] if c["gold_record"] and c["alignment_tier"] not in ("TIER1_ID_AND_CONTENT", "TIER2_CONTENT_ONLY")]
    add("T5", "Every Gold-IR alignment uses a valid official identifier (split, line, hash_id) and an accepted tier",
        not bad_gold and not tier_bad, {"bad_hash": bad_gold[:20], "untiered_with_gold": tier_bad[:20]})

    pres = [c["candidate_id"] for c in o["cands"] if c["verification_status"] != "UNVERIFIED_CANDIDATE"
            or c["intervention_eligibility"] != "NOT_ASSESSED" or c["semantic_interpretation"] is not None]
    add("T6", "Discovery labels never presented as verified correctness or eligibility", not pres, pres[:20])

    amb = [c["candidate_id"] for c in o["cands"] if c["mechanical_evidence"] and
           c["mechanical_evidence"]["mappability_estimate"] in ("AMBIGUOUS", "POTENTIALLY_MAPPABLE")
           and c["intervention_eligibility"].startswith("ELIGIBLE")]
    add("T7", "Ambiguous / potentially-mappable candidates are not promoted to eligible interventions", not amb, amb)

    keys = Counter((c["dialogue_key"], c["message_index"]) for c in o["cands"])
    decomp = [c["candidate_id"] for c in o["cands"] if c["decomposition"]["parent_turn_id"] is not None]
    add("T8", "No answer duplicated as an independent observation (one record per answer turn; no decomposed children)",
        all(v == 1 for v in keys.values()) and not decomp, {"duplicates": [k for k, v in keys.items() if v > 1][:20]})

    src = verify_sources()
    add("T9", "All canonical source hashes unchanged", all(v["ok"] for v in src.values()), src)
    now = protected_hashes()
    changed = sorted(k for k in (baseline or {}) if baseline.get(k) != now.get(k))
    added_missing = sorted(set(baseline or {}) ^ set(now))
    add("T10", "All protected project files unchanged (baseline vs now)", baseline is not None and not changed and not added_missing,
        {"compared": len(baseline or {}), "changed": changed, "added_or_missing": added_missing})

    inv = o["inv"]
    n_files_gem = sum(1 for n in zipfile.ZipFile(PATHS["gemini_zip"]).namelist() if "/dialogues/Conversation_" in n)
    n_files_gpt = sum(1 for n in zipfile.ZipFile(PATHS["gpt_zip"]).namelist() if n.endswith(".txt"))
    n_inv = len(inv["dialogues"])
    turns_inv = sum(v for k, v in inv["client_turns"].items() if k.startswith("all:"))
    turns_dlg = sum(e.get("n_client_turns", 0) for e in inv["dialogues"])
    add("T11", "Corpus inventory reconciles with source records (dialogue files; client turns)",
        n_inv == n_files_gem + n_files_gpt and turns_inv == turns_dlg,
        {"archive_dialogue_files": n_files_gem + n_files_gpt, "inventory_dialogues": n_inv,
         "client_turns_inventory": turns_inv, "client_turns_by_dialogue": turns_dlg})

    re_sel = reselect(o["cands"], o["plan"]["config"])
    add("T12", "Sampling is deterministic: independent re-implementation reproduces the selection",
        re_sel == {k: o["plan"]["selected"][k] for k in ("DEVELOPMENT", "EVALUATION")},
        {k: len(v) for k, v in re_sel.items()})

    usable = [c for c in o["cands"] if c["alignment_tier"] != "UNCERTAIN" and c["mechanical_evidence"]]
    recount = dict(Counter(c["mechanical_evidence"]["mappability_estimate"] for c in usable))
    add("T13", "Feasibility counts reproducible from the candidate inventory",
        recount == o["feas"]["by_mappability_estimate"] and len(o["cands"]) == o["feas"]["levels"]["candidates_total"],
        {"recount": recount})
    add("T14", "Task 2C-2 reconciliation has no discrepancy", not o["recon"]["discrepancies"], o["recon"]["discrepancies"])
    prov = all("NOT human-verified" in c["provisional_judgment_provenance"] for c in o["cases"]["cases"])
    add("T15", "Provisional judgments labelled as AI-analyst, not human-verified; zero human-confirmed errors claimed",
        prov and o["feas"]["levels"]["human_confirmed_errors"] == 0)
    return checks


def main() -> int:
    base_p = HERE / "protected_baseline_sha256.json"
    baseline = json.loads(base_p.read_text())["files"] if base_p.exists() else None
    checks = run_checks(load_outputs(), baseline)
    out = {"checks": checks, "n_pass": sum(c["result"] == "PASS" for c in checks), "n_fail": sum(c["result"] == "FAIL" for c in checks)}
    (HERE / "validation_results.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    for c in checks:
        print(f"{c['result']:4} {c['id']:4} {c['check']}")
    return 0 if out["n_fail"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

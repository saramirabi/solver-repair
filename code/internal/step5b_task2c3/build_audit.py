#!/usr/bin/env python3
"""Step 5B Task 2C-3 — reconciliation, human-review package, full-corpus inventory, deterministic candidate
discovery, sampling plan and feasibility estimates. Read-only on every source; writes only to this directory.

No LLM / RoBERTa / classifier. No consequence evaluation, no corrupted models, no solver runs.
Gold-model solvability is taken from the HISTORICAL Step 4 smoke-solve records.

  python3 -I internal/step5b_task2c3/build_audit.py && python3 -I internal/step5b_task2c3/validate_audit.py
"""

from __future__ import annotations

import csv
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (C1, HERE, IJCAI, ML, PATHS, PILOT, SEED, hkey, load_gold_all, load_overrides,  # noqa: E402
                    record_context, verify_sources)

CONTENT_THRESHOLD = 0.6
EXTREME_FACTOR = 1000          # |value| > EXTREME_FACTOR * max |gold value| in the record
SAMPLING = {"seed": SEED, "development_fraction": 0.25, "within_stratum_fraction": 0.15, "min_per_stratum": 2,
            "max_per_stratum": 25, "no_model_content_cap": 2, "one_turn_per_conversation": True,
            "exclude_pilot_problems": True, "frame_requires": ["alignment tier 1 or 2", "gold model OPTIMAL in Step 4 records"]}


# =========================================================================================================
# A. 2C-2 reconciliation
# =========================================================================================================
def reconcile_2c2():
    t = [json.loads(l) for l in (PATHS["t2c1"] / "candidate_answer_turns.jsonl").read_text().splitlines()]
    recs = [json.loads(l) for l in (PATHS["t2c2"] / "answer_parameter_mappings.jsonl").read_text().splitlines()]
    inj = [r for r in recs if r["role"] == "injected"]
    queue = json.loads((PATHS["t2c2"] / "manual_review_queue.json").read_text())
    observed = {
        "pilot_problems": len({x["nl4opt_line"] for x in t}),
        "pilot_conversations": len({x["dialogue_id"] for x in t}),
        "pilot_client_answer_turns": len(t),
        "injected_error_turns": sum(bool(x["annotations"].get("injection_tag")) for x in t),
        "validator_only_incorrect_turns": sum(x["correctness_annotation_status"] == "UNCERTAIN_VALIDATOR_ONLY_INCORRECT" for x in t),
        "adjudicated_controls": sum(r["role"] == "control" for r in recs),
        "total_task2c2_adjudicated_turns": len(recs),
        "injected_judged_incorrect": sum(r["correctness_status"] == "VERIFIED_INCORRECT" for r in inj),
        "injected_judged_correct": sum(r["correctness_status"] == "VERIFIED_CORRECT" for r in inj),
        "injected_undetermined": sum(r["correctness_status"] == "UNDETERMINED" for r in inj),
        "clearly_eligible_isolated_interventions": sum(r["intervention_eligibility"] in ("ELIGIBLE_SINGLE_PARAMETER", "ELIGIBLE_OBJECTIVE_SENSE") for r in recs),
        "multi_parameter_requiring_protocol_decision": sum(r["intervention_eligibility"] == "MULTI_PARAMETER_REQUIRES_PROTOCOL" for r in recs),
        "human_review_queue": queue["n_items"],
    }
    expected = {"pilot_problems": 13, "pilot_conversations": 14, "pilot_client_answer_turns": 141, "injected_error_turns": 14,
                "validator_only_incorrect_turns": 2, "adjudicated_controls": 19, "total_task2c2_adjudicated_turns": 35,
                "injected_judged_incorrect": 5, "injected_judged_correct": 1, "injected_undetermined": 8,
                "clearly_eligible_isolated_interventions": 1, "multi_parameter_requiring_protocol_decision": 1,
                "human_review_queue": 7}
    return {"observed": observed, "expected_from_brief": expected,
            "discrepancies": {k: {"expected": expected[k], "observed": observed[k]} for k in expected if expected[k] != observed[k]},
            "status_note": "All Task 2C-2 correctness judgments are PROVISIONAL AI-analyst adjudications; none is human-verified."}


# =========================================================================================================
# B. Human-review package
# =========================================================================================================
REVIEW_FIELDS = ["reviewer_id", "review_date", "decision_interpretation", "decision_mapping_status",
                 "decision_correctness_status", "decision_intervention_eligibility", "decision_treatment",
                 "answers_to_questions", "rationale", "confidence", "needs_second_reviewer"]


def build_review_package(gold):
    queue = json.loads((PATHS["t2c2"] / "manual_review_queue.json").read_text())
    recs = {r["turn_id"]: r for r in map(json.loads, (PATHS["t2c2"] / "answer_parameter_mappings.jsonl").read_text().splitlines())}
    cases = []
    for item in queue["items"]:
        r = recs[item["turn_id"]]
        h, rec = gold[("train", r["nl4opt_line"])]
        cases.append({
            "case_id": f"HR-{len(cases) + 1:02d}", "turn_id": r["turn_id"], "source": r["source"],
            "nl4opt_split": "train", "nl4opt_line": r["nl4opt_line"], "hash_id": h, "dialogue_id": r["dialogue_id"],
            "agent_question": r["system_question"], "user_answer": r["user_answer"],
            "preceding_context": r["preceding_context"], "official_problem_statement": rec["document"],
            "gold_ir_objective": rec["obj_declaration"], "gold_ir_constraints": rec["const_declarations"],
            "relevant_gold_parameters": [o for cl in r["claims"] for o in cl["occurrences"]],
            "existing_annotations": r["existing_annotations"],
            "plausible_interpretations": r["interpretations_considered"],
            "provisional_ai_analyst_judgment": {k: r[k] for k in ("mapping_status", "correctness_status",
                                                                  "intervention_eligibility", "gold_relation", "rationale", "confidence")},
            "provisional_judgment_provenance": "AI analyst (Claude), Task 2C-2; NOT human-verified",
            "unresolved_issue": r["unresolved_ambiguity"],
            "questions_for_reviewer": [{"qid": f"Q{i + 1}", "question": q} for i, q in enumerate(r["review_questions"])],
            "human_decision": {f: "" for f in REVIEW_FIELDS},
        })
    return queue, cases


def write_review_template(cases):
    with open(HERE / "human_review_template.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "turn_id", "nl4opt_line", "question_id", "question", "provisional_mapping_status",
                    "provisional_correctness_status", "provisional_intervention_eligibility"] + REVIEW_FIELDS)
        for c in cases:
            p = c["provisional_ai_analyst_judgment"]
            for q in c["questions_for_reviewer"]:
                w.writerow([c["case_id"], c["turn_id"], c["nl4opt_line"], q["qid"], q["question"], p["mapping_status"],
                            p["correctness_status"], p["intervention_eligibility"]] + [""] * len(REVIEW_FIELDS))


# =========================================================================================================
# C. Corpus inventory, alignment, turns
# =========================================================================================================
def load_dialogues():
    gz = zipfile.ZipFile(PATHS["gemini_zip"])
    pat = re.compile(r"LP/(train|dev|test)/(dialogues|validation)/(?:Conversation|Validation)_ProblemStatement_?"
                     r"(?:dev|test)?(\d+)(?:_(?:dev|test))?(?:_val)?\.json$")
    gem = {}
    for n in sorted(i.filename for i in gz.infolist() if not i.is_dir()):
        m = pat.search(n)
        if not m:
            continue
        split, kind, num = m.group(1), m.group(2), int(m.group(3))
        obj, status = C1.parse_gemini_json(gz.read(n))
        gem.setdefault((split, num), {})[kind] = {"path": n, "parse": status, "obj": obj}
    pds = {}
    for line in gz.read("Gemini_Opt_Dialogues-main/LP/pds.txt").decode("utf-8").splitlines():
        mm = re.match(r"\s*Problem\s+(\d+)\s*=\s*(.*)$", line)
        if mm:
            pds[int(mm.group(1))] = mm.group(2).strip()
    pz = zipfile.ZipFile(PATHS["gpt_zip"])
    gpt = {}
    for i in pz.infolist():
        m = re.search(r"Conversation_ProblemStatement(\d+)\.txt$", i.filename)
        if m:
            gpt[int(m.group(1))] = {"path": i.filename, **C1.parse_gpt(pz.read(i.filename).decode("utf-8"))}
    return gem, pds, gpt


def gemini_turns(rec):
    msgs = rec["dialogues"]["obj"]
    val = (rec.get("validation") or {}).get("obj") or []
    trip, cur = [], None
    for e in val:
        k = next(iter(e))
        if k == "question":
            cur = {"question": e[k]}
            trip.append(cur)
        elif cur is not None and k in ("answer", "validator", "noisy_type"):
            cur[k] = e[k]
    out, prev_q, k = [], None, 0
    for mi, m in enumerate(msgs):
        key = next(iter(m))
        if key == "Agent":
            prev_q = (mi, m[key])
        elif key == "Client":
            k += 1
            txt = m[key]
            tag, raw = C1.inject_tag(txt)
            vt = trip[k - 1] if k - 1 < len(trip) else None
            paired = bool(vt and C1.norm_ws(vt.get("answer", "")) == C1.norm_ws(C1.strip_tag(txt)) and prev_q
                          and C1.norm_ws(vt.get("question", "")) == C1.norm_ws(prev_q[1]))
            out.append({"k": k, "message_index": mi, "question": prev_q[1] if prev_q else None, "answer": txt,
                        "injection_tag": tag, "injection_tag_raw": raw, "validator_paired": paired,
                        "validator_verdict": C1.validator_verdict(vt.get("validator")) if paired else None})
    return out


def gpt_turns(g):
    inj = {mm["turn"]: mm["type"] for mm in g["inject_meta"]}
    out, prev_q, k = [], None, 0
    for mi, m in enumerate(g["messages"]):
        if m["speaker"] == "Agent":
            prev_q = (mi, m["text"])
            continue
        k += 1
        tag, raw = C1.inject_tag(m["text"])
        if not tag and m["turn"] in inj:
            tag, raw = inj[m["turn"]], "meta line"
        if not tag and m["noisy_speaker"]:
            tag, raw = "UNSPECIFIED", "noisy speaker label"
        out.append({"k": k, "turn_label": m["turn"], "message_index": mi, "question": prev_q[1] if prev_q else None,
                    "answer": m["text"], "injection_tag": tag, "injection_tag_raw": raw, "validator_paired": False,
                    "validator_verdict": None})
    return out


# =========================================================================================================
# D. Mechanical candidate features (discovery evidence only; never correctness)
# =========================================================================================================
def norm_num(v: Fraction) -> str:
    return str(int(v)) if v.denominator == 1 else repr(float(v))


def in_statement(q, doc_numbers) -> bool:
    cands = {norm_num(q.value)}
    if q.scale_word:
        cands.add(norm_num(q.value / ML.SCALE[q.scale_word]))
    return bool(cands & doc_numbers)


def mechanical_features(answer, question, ctx):
    qs = ML.extract_quantities(answer)
    feats, n_dev, n_match = [], 0, 0
    for q in qs:
        hits = ML.match_quantity(q, ctx["occ"], ctx["units"])
        ins = in_statement(q, ctx["doc_numbers"])
        dev = not hits and not ins
        n_dev += dev
        n_match += bool(hits)
        feats.append({"raw": q.raw, "value": str(q.value), "percent": q.percent, "scale_word": q.scale_word,
                      "hedged": q.hedged, "gold_occurrence_matches": [h["occ_id"] for h in hits],
                      "appears_in_statement": ins, "deviates_from_gold": dev,
                      "flag_negative": dev and q.value < 0,
                      "flag_extreme_large": dev and abs(q.value) > EXTREME_FACTOR * Fraction(repr(ctx["max_abs_gold"])),
                      "flag_percent_without_gold_percent": dev and q.percent and not any(
                          str(o.raw).endswith("%") or o.kind == "ratio_limit" for o in ctx["occ"])})
    sense = ML.stated_sense(answer)
    sense_conflict = sense in ("maximize", "minimize") and sense != ctx["gold_sense"]
    relation = bool(C1.RELATION_RE.search(answer))
    low_a, low_q = answer.lower(), (question or "").lower()
    locus_a = [n for n in ctx["names"] if re.search(r"\b" + re.escape(n.lower()) + r"\b", low_a)]
    locus_q = [n for n in ctx["names"] if re.search(r"\b" + re.escape(n.lower()) + r"\b", low_q)]
    hedged = any(f["hedged"] for f in feats) or bool(C1.HEDGE_RE.search(C1.strip_tag(answer)))
    if not qs and not sense and not relation:
        cls = "NO_MODEL_CONTENT"
    elif n_dev:
        cls = "NUMERIC_DEVIATION"
    elif sense_conflict:
        cls = "SENSE_CONFLICT"
    elif qs:
        cls = "NUMERIC_CONSISTENT"
    else:
        cls = "WORDING_ONLY_CONSISTENT"
    if cls == "NO_MODEL_CONTENT":
        mapp, pcount = "CLEARLY_UNMAPPABLE", None
    elif cls == "NUMERIC_DEVIATION":
        if hedged or sense_conflict or not (locus_a or locus_q):
            mapp = "AMBIGUOUS"
        else:
            mapp = "POTENTIALLY_MAPPABLE"
        pcount = "SINGLE" if n_dev == 1 else "MULTI"
    elif cls == "SENSE_CONFLICT":
        mapp, pcount = ("AMBIGUOUS" if hedged else "POTENTIALLY_MAPPABLE"), "SINGLE"
    else:
        mapp, pcount = "NO_MECHANICAL_DEVIATION", None
    return {"quantities": feats, "n_quantities": len(qs), "n_deviating": n_dev, "n_matching_gold": n_match,
            "stated_sense": sense, "gold_sense": ctx["gold_sense"], "sense_conflict": sense_conflict,
            "relation_wording": relation, "hedged": hedged, "locus_names_in_answer": locus_a,
            "locus_names_in_question": locus_q, "mechanical_class": cls, "mappability_estimate": mapp,
            "parameter_count_estimate": pcount,
            "requires_manual_review": mapp in ("POTENTIALLY_MAPPABLE", "AMBIGUOUS"),
            "plausibility_flags": sorted({k for f in feats for k in ("flag_negative", "flag_extreme_large",
                                                                     "flag_percent_without_gold_percent") if f[k]})}


# =========================================================================================================
# main
# =========================================================================================================
def main() -> int:
    src = verify_sources()
    if not all(v["ok"] for v in src.values()):
        print("SOURCE HASH MISMATCH — stopping", json.dumps(src, indent=1))
        return 2
    gold = load_gold_all()
    overrides = load_overrides(PATHS["overrides"])
    all_docs = [{"split": s, "line": l, "hash": h, "document": r["document"], "vars": r.get("vars", []),
                 "nums": C1.numbers(r["document"])} for (s, l), (h, r) in sorted(gold.items())]
    doc_by = {(d["split"], d["line"]): d for d in all_docs}

    # ---- A
    recon = reconcile_2c2()
    # ---- B
    queue, cases = build_review_package(gold)
    (HERE / "human_review_cases.json").write_text(json.dumps(
        {"about": "Seven Task 2C-2 cases prepared for HUMAN review. All 'provisional_ai_analyst_judgment' fields come from "
                  "the AI analyst and are NOT human-verified. All 'human_decision' fields are intentionally empty.",
         "source_queue": "internal/step5b_task2c2/manual_review_queue.json", "n_cases": len(cases), "cases": cases},
        indent=1, ensure_ascii=False, default=str) + "\n")
    write_review_template(cases)

    # ---- C: dialogues, alignment, solvability
    gem, pds, gpt = load_dialogues()
    smoke = {(r["split"], r["line"]): r for r in map(json.loads, (PATHS["step4_results"] / "smoke_solves.jsonl").read_text().splitlines())}
    conv_idx = {}
    for s in ("train", "dev", "test"):
        for r in map(json.loads, (PATHS["step4_results"] / f"conversion_index_{s}.jsonl").read_text().splitlines()):
            conv_idx[(s, r["line"])] = r
    dialogues = []
    for (split, num), rec in sorted(gem.items()):
        d = rec.get("dialogues")
        entry = {"dialogue_key": f"gemini:{split}:{num}", "source": "gemini", "split": split, "local_id": num,
                 "file": d["path"] if d else None, "parse": d["parse"] if d else "missing",
                 "has_validation": "validation" in rec}
        if not d or d["obj"] is None:
            entry["alignment"] = {"tier": "UNALIGNED", "reason": "unparseable or missing dialogue"}
            dialogues.append(entry)
            continue
        text = " ".join(next(iter(m.values())) for m in d["obj"] if ("Client" in m or "Agent" in m))
        ranks = C1.rank_against(text, all_docs)
        best, second = ranks[0], ranks[1]
        al = {"best": {"split": best[1], "line": best[2], "score": round(best[0], 3)},
              "margin": round(best[0] - second[0], 3)}
        if split == "train":
            own = next(r for r in ranks if r[1] == "train" and r[2] == num)
            pos = ranks.index(own) + 1
            pds_ok = C1.norm_ws(pds.get(num, "")) == C1.norm_ws(gold[("train", num)][1]["document"])
            ok = pos == 1 and own[0] >= CONTENT_THRESHOLD and best[0] - second[0] > 0 and pds_ok and d["parse"] == "ok"
            al.update(id_rule_target={"split": "train", "line": num}, id_rule_rank=pos, pds_statement_exact=pds_ok)
            al["tier"] = "TIER1_ID_AND_CONTENT" if ok else "UNCERTAIN"
            al["target"] = {"split": "train", "line": num} if ok else None
            if not ok:
                al["reason"] = ("recovered/malformed JSON" if d["parse"] != "ok" else
                                f"content rank {pos} for ID-rule target (best: {best[1]}#{best[2]})")
        else:
            ok = best[1] == split and best[0] >= CONTENT_THRESHOLD and best[0] - second[0] > 0
            hyp = num + 1 if split == "dev" else num
            al.update(step3_hypothesis_line=hyp, consistent_with_step3_hypothesis=(best[2] == hyp))
            al["tier"] = "TIER2_CONTENT_ONLY" if ok else "UNCERTAIN"
            al["target"] = {"split": split, "line": best[2]} if ok else None
            if not ok:
                al["reason"] = "content best match fails threshold / margin / split"
        entry["alignment"] = al
        dialogues.append(entry)
    for n, g in sorted(gpt.items()):
        text = " ".join(m["text"] for m in g["messages"])
        ranks = C1.rank_against(text, all_docs)
        own = next(r for r in ranks if r[1] == "train" and r[2] == n)
        pos = ranks.index(own) + 1
        ok = pos == 1 and own[0] >= CONTENT_THRESHOLD and ranks[0][0] - ranks[1][0] > 0
        dialogues.append({"dialogue_key": f"gpt:{n}", "source": "gpt", "split": "train", "local_id": n, "file": g["path"],
                          "parse": "ok", "has_validation": False,
                          "alignment": {"tier": "TIER1_ID_AND_CONTENT" if ok else "UNCERTAIN", "id_rule_target": {"split": "train", "line": n},
                                        "id_rule_rank": pos, "target": {"split": "train", "line": n} if ok else None,
                                        "best": {"split": ranks[0][1], "line": ranks[0][2], "score": round(ranks[0][0], 3)},
                                        "margin": round(ranks[0][0] - ranks[1][0], 3)}})
    # duplicate targets
    tgt = defaultdict(list)
    for e in dialogues:
        t = e["alignment"].get("target")
        if t:
            tgt[(t["split"], t["line"], e["source"])].append(e["dialogue_key"])
    dups = {f"{k[2]}:{k[0]}#{k[1]}": v for k, v in tgt.items() if len(v) > 1}
    for e in dialogues:
        t = e["alignment"].get("target")
        if t and len(tgt[(t["split"], t["line"], e["source"])]) > 1:
            e["alignment"]["duplicate_target"] = True
            e["alignment"]["duplicate_target_record"] = t
            e["alignment"]["target"] = None          # demoted: no Gold-IR link may survive (fix found by validation T5)
            e["alignment"]["tier"] = "UNCERTAIN"
            e["alignment"]["reason"] = "two dialogues of the same source align to the same official record"
    for e in dialogues:
        t = e["alignment"].get("target")
        if t:
            key = (t["split"], t["line"])
            ci, sm = conv_idx.get(key, {}), smoke.get(key, {})
            e["gold"] = {"hash_id": gold[key][0], "conversion_status": ci.get("status"),
                         "historical_solve_status": "OPTIMAL" if sm.get("scipy_status") == 0 else
                         ("NOT_SOLVED" if not sm else f"NOT_OPTIMAL(scipy_status={sm.get('scipy_status')})")}

    # ---- turns + candidates
    ctx_cache = {}

    def ctx_for(key):
        if key not in ctx_cache:
            h, rec = gold[key]
            ctx_cache[key] = record_context(key[0], key[1], h, rec, overrides)
        return ctx_cache[key]

    turn_stats = Counter()
    candidates = []
    dlg_by_key = {e["dialogue_key"]: e for e in dialogues}
    for e in dialogues:
        if e["source"] == "gemini":
            rec = gem[(e["split"], e["local_id"])]
            if not rec.get("dialogues") or rec["dialogues"]["obj"] is None:
                continue
            turns = gemini_turns(rec)
            prefix = f"gemini:{e['split']}:{e['local_id']}"
        else:
            turns = gpt_turns(gpt[e["local_id"]])
            prefix = f"gpt:{e['local_id']}"
        e["n_client_turns"] = len(turns)
        tier = e["alignment"]["tier"]
        for t in turns:
            tid = f"{prefix}:c{t['k']}" if e["source"] == "gemini" else f"{prefix}:t{t['turn_label']}"
            turn_stats[("all", e["source"], e["split"])] += 1
            s_inj = bool(t["injection_tag"])
            s_val = (not s_inj) and t["validator_verdict"] == "Incorrect"
            target = e["alignment"].get("target")
            s_gold, feats = False, None
            if target and tier != "UNCERTAIN":
                c = ctx_for((target["split"], target["line"]))
                if c["status"] == "ok":
                    feats = mechanical_features(t["answer"], t["question"], c)
                    s_gold = feats["n_deviating"] > 0
            if s_inj:
                turn_stats[("injected", e["source"], e["split"])] += 1
            elif s_val:
                turn_stats[("validator_only_incorrect", e["source"], e["split"])] += 1
            else:
                turn_stats[("no_error_annotation", e["source"], e["split"])] += 1
            if not (s_inj or s_val or s_gold):
                continue
            signals = [s for s, on in (("INJECTION_TAG", s_inj), ("VALIDATOR_ONLY_INCORRECT", s_val),
                                        ("GOLD_NUMERIC_DEVIATION", s_gold)) if on]
            line_key = (target["split"], target["line"]) if target else None
            candidates.append({
                "candidate_id": tid, "turn_id": tid, "source": e["source"], "dialogue_key": e["dialogue_key"],
                "dialogue_file": e["file"], "message_index": t["message_index"], "client_turn_index": t["k"],
                "split_of_dialogue": e["split"], "alignment_tier": tier,
                "gold_record": ({"split": line_key[0], "line": line_key[1], "hash_id": gold[line_key][0]} if line_key else None),
                "cluster_problem": f"{line_key[0]}#{line_key[1]}" if line_key else f"unaligned:{e['dialogue_key']}",
                "cluster_conversation": e["dialogue_key"],
                "is_pilot_problem": bool(line_key and line_key[0] == "train" and line_key[1] in PILOT),
                "gold_historical_solve_status": (e.get("gold") or {}).get("historical_solve_status"),
                "model_type": (ctx_for(line_key)["model_type"] if line_key and ctx_for(line_key)["status"] == "ok" else None),
                "agent_question": t["question"], "user_answer": t["answer"],
                "discovery_signals": signals,
                "annotation_provenance": {"injection_tag": t["injection_tag"], "injection_tag_raw": t["injection_tag_raw"],
                                          "injection_meaning": "generator intent (not proof of a mathematical error)",
                                          "validator_verdict": t["validator_verdict"], "validator_paired": t["validator_paired"],
                                          "validator_meaning": "model-predicted (not ground truth)"},
                "mechanical_evidence": feats,
                "semantic_interpretation": None,
                "verification_status": "UNVERIFIED_CANDIDATE",
                "intervention_eligibility": "NOT_ASSESSED",
                "decomposition": {"unit": "answer_turn", "parent_turn_id": None,
                                  "note": "Any later per-parameter decomposition must reference this record as parent; "
                                          "decomposed items are not independent observations."},
            })
    candidates.sort(key=lambda c: (c["source"], c["split_of_dialogue"], c["dialogue_key"], c["client_turn_index"]))

    # ---- E: calibration on the pilot (2C-2 provisional adjudications)
    recs2 = {r["turn_id"]: r for r in map(json.loads, (PATHS["t2c2"] / "answer_parameter_mappings.jsonl").read_text().splitlines())}
    calib = []
    for c in candidates:
        if c["turn_id"] in recs2 and recs2[c["turn_id"]]["role"] in ("injected", "validator_only"):
            r = recs2[c["turn_id"]]
            calib.append({"turn_id": c["turn_id"], "mechanical_class": c["mechanical_evidence"]["mechanical_class"],
                          "mappability_estimate": c["mechanical_evidence"]["mappability_estimate"],
                          "parameter_count_estimate": c["mechanical_evidence"]["parameter_count_estimate"],
                          "task2c2_correctness": r["correctness_status"], "task2c2_eligibility": r["intervention_eligibility"],
                          "task2c2_mapping": r["mapping_status"]})
    cal_tab = Counter((x["mappability_estimate"], x["task2c2_eligibility"]) for x in calib)

    # ---- F: sampling plan (prespecified; never looks at consequences)
    def partition(c):
        if c["is_pilot_problem"]:
            return "PILOT_DEVELOPMENT"
        if c["gold_record"] is None:
            return "UNALIGNED"
        u = int(hkey("partition", c["gold_record"]["split"], c["gold_record"]["hash_id"])[:8], 16) / 0xFFFFFFFF
        return "DEVELOPMENT" if u < SAMPLING["development_fraction"] else "EVALUATION"

    for c in candidates:
        c["partition"] = partition(c)
    frame = [c for c in candidates if c["alignment_tier"] in ("TIER1_ID_AND_CONTENT", "TIER2_CONTENT_ONLY")
             and c["gold_historical_solve_status"] == "OPTIMAL" and not c["is_pilot_problem"] and c["mechanical_evidence"]]

    def stratum(c):
        me = c["mechanical_evidence"]
        sig = c["annotation_provenance"]["injection_tag"] or ("VALIDATOR_ONLY" if "VALIDATOR_ONLY_INCORRECT" in c["discovery_signals"] else "GOLD_DEVIATION_ONLY")
        return "|".join([c["source"], c["alignment_tier"].split("_")[0], str(sig), me["mechanical_class"], str(c["model_type"])])

    plan = {"config": SAMPLING, "frame_size": len(frame), "partitions": {}, "strata": {}, "selected": {}}
    for part in ("DEVELOPMENT", "EVALUATION"):
        pf = [c for c in frame if c["partition"] == part]
        groups = defaultdict(list)
        for c in pf:
            groups[stratum(c)].append(c)
        used_conv, sel = set(), []
        strat_info = {}
        for s in sorted(groups):
            g = sorted(groups[s], key=lambda c: hkey("sample", c["turn_id"]))
            quota = max(SAMPLING["min_per_stratum"], math.ceil(SAMPLING["within_stratum_fraction"] * len(g)))
            quota = min(quota, SAMPLING["max_per_stratum"], len(g))
            if "NO_MODEL_CONTENT" in s:
                quota = min(quota, SAMPLING["no_model_content_cap"])
            picked = []
            for c in g:
                if len(picked) >= quota:
                    break
                if SAMPLING["one_turn_per_conversation"] and c["cluster_conversation"] in used_conv:
                    continue
                picked.append(c["turn_id"])
                used_conv.add(c["cluster_conversation"])
            strat_info[s] = {"frame": len(g), "quota": quota, "selected": len(picked)}
            sel += picked
        plan["partitions"][part] = {"frame": len(pf), "problems": len({c["cluster_problem"] for c in pf}),
                                    "conversations": len({c["cluster_conversation"] for c in pf}), "selected": len(sel)}
        plan["strata"][part] = strat_info
        plan["selected"][part] = sorted(sel)
    sel_all = set(plan["selected"]["DEVELOPMENT"]) | set(plan["selected"]["EVALUATION"])
    for c in candidates:
        c["sampling"] = {"in_frame": c in frame, "stratum": stratum(c) if c["mechanical_evidence"] else None,
                         "selected_for_adjudication": c["turn_id"] in sel_all}

    # ---- inventory + feasibility outputs
    n_dlg = Counter((e["source"], e["split"]) for e in dialogues)
    tiers = Counter((e["source"], e["split"], e["alignment"]["tier"]) for e in dialogues)
    solv = Counter((e["source"], e["split"], (e.get("gold") or {}).get("historical_solve_status")) for e in dialogues
                   if e["alignment"]["tier"] != "UNCERTAIN" and e.get("gold"))
    inventory = {
        "sources": src,
        "unit_definitions": {"problem": "official NL4OPT record (split, line, hash_id)", "conversation": "one dialogue file",
                             "answer_turn": "one client message", "candidate": "an answer turn with >= 1 discovery signal"},
        "dialogues_by_source_split": {f"{s}:{p}": n for (s, p), n in sorted(n_dlg.items())},
        "parsed_ok_or_recovered": {f"{s}:{p}": sum(1 for e in dialogues if e["source"] == s and e["split"] == p and e["parse"] != "missing" and not str(e["parse"]).startswith("unparseable")) for (s, p) in sorted(n_dlg)},
        "alignment_tiers": {f"{s}:{p}:{t}": n for (s, p, t), n in sorted(tiers.items())},
        "uncertain_alignments": [{"dialogue": e["dialogue_key"], "reason": e["alignment"].get("reason")} for e in dialogues if e["alignment"]["tier"] in ("UNCERTAIN", "UNALIGNED")],
        "duplicate_alignment_targets": dups,
        "aligned_dialogues_by_gold_solvability": {f"{s}:{p}:{v}": n for (s, p, v), n in sorted(solv.items(), key=str)},
        "client_turns": {f"{a}:{s}:{p}": n for (a, s, p), n in sorted(turn_stats.items())},
        "distinct_aligned_problems": len({(e["alignment"]["target"]["split"], e["alignment"]["target"]["line"]) for e in dialogues if e["alignment"].get("target") and e["alignment"]["tier"] != "UNCERTAIN"}),
        "dialogues": dialogues,
        "notes": ["Absence of an error annotation is NOT evidence that an answer is correct.",
                  "Gold solvability is the historical Step 4 smoke-solve status (no new solves).",
                  "TIER2 (dev/test) alignment rests on content evidence only (no generator ID rule)."],
    }
    (HERE / "full_corpus_inventory.json").write_text(json.dumps(inventory, indent=1, default=str) + "\n")
    with open(HERE / "error_candidate_inventory.jsonl", "w") as f:
        for c in candidates:
            f.write(json.dumps(c, ensure_ascii=False, default=str) + "\n")

    def tally(cs, key):
        return dict(Counter(key(c) for c in cs))
    usable = [c for c in candidates if c["alignment_tier"] != "UNCERTAIN" and c["mechanical_evidence"]]
    nonpilot = [c for c in usable if not c["is_pilot_problem"]]
    feas = {
        "about": "CANDIDATE counts from deterministic discovery; none is a verified error. Calibration uses the 13-problem pilot's "
                 "PROVISIONAL AI-analyst adjudications (Task 2C-2), n is tiny; projections are indicative only.",
        "levels": {
            "problems_with_aligned_dialogues": inventory["distinct_aligned_problems"],
            "conversations_aligned": sum(1 for e in dialogues if e["alignment"]["tier"] in ("TIER1_ID_AND_CONTENT", "TIER2_CONTENT_ONLY")),
            "answer_turns_total": sum(v for k, v in turn_stats.items() if k[0] == "all"),
            "candidates_total": len(candidates),
            "candidates_aligned_with_features": len(usable),
            "candidates_nonpilot_aligned": len(nonpilot),
            "provisionally_verified_errors": recon["observed"]["injected_judged_incorrect"],
            "human_confirmed_errors": 0,
            "eligible_interventions_provisional": recon["observed"]["clearly_eligible_isolated_interventions"],
        },
        "by_signal": tally(usable, lambda c: "+".join(c["discovery_signals"])),
        "by_mechanical_class": tally(usable, lambda c: c["mechanical_evidence"]["mechanical_class"]),
        "by_mappability_estimate": tally(usable, lambda c: c["mechanical_evidence"]["mappability_estimate"]),
        "by_mappability_and_parameter_count": tally(usable, lambda c: f"{c['mechanical_evidence']['mappability_estimate']}:{c['mechanical_evidence']['parameter_count_estimate']}"),
        "requires_manual_review": sum(c["mechanical_evidence"]["requires_manual_review"] for c in usable),
        "plausibility_flags": tally([c for c in usable if c["mechanical_evidence"]["plausibility_flags"]], lambda c: ",".join(c["mechanical_evidence"]["plausibility_flags"])),
        "injected_only_by_mappability": tally([c for c in usable if "INJECTION_TAG" in c["discovery_signals"]], lambda c: c["mechanical_evidence"]["mappability_estimate"]),
        "by_source_tier": tally(usable, lambda c: f"{c['source']}:{c['alignment_tier']}"),
        "distinct_problems_with_potentially_mappable": len({c["cluster_problem"] for c in usable if c["mechanical_evidence"]["mappability_estimate"] == "POTENTIALLY_MAPPABLE"}),
        "distinct_problems_with_potentially_mappable_injected": len({c["cluster_problem"] for c in usable if c["mechanical_evidence"]["mappability_estimate"] == "POTENTIALLY_MAPPABLE" and "INJECTION_TAG" in c["discovery_signals"]}),
        "calibration_pilot": {"records": calib, "mappability_vs_task2c2_eligibility": {f"{a} -> {b}": n for (a, b), n in sorted(cal_tab.items())}},
    }
    pm_inj = [c for c in usable if c["mechanical_evidence"]["mappability_estimate"] == "POTENTIALLY_MAPPABLE" and "INJECTION_TAG" in c["discovery_signals"]]
    cal_pm = [x for x in calib if x["mappability_estimate"] == "POTENTIALLY_MAPPABLE"]
    cal_pm_ok = [x for x in cal_pm if x["task2c2_eligibility"] in ("ELIGIBLE_SINGLE_PARAMETER", "ELIGIBLE_OBJECTIVE_SENSE", "MULTI_PARAMETER_REQUIRES_PROTOCOL")]
    feas["indicative_projection"] = {
        "pilot_potentially_mappable_candidates": len(cal_pm),
        "pilot_of_which_mappable_after_adjudication": len(cal_pm_ok),
        "corpus_potentially_mappable_injected_candidates": len(pm_inj),
        "naive_ratio_projection": (round(len(pm_inj) * len(cal_pm_ok) / len(cal_pm)) if cal_pm else None),
        "caveat": "Ratio from a pilot of a handful of cases; do NOT treat as an estimate with known precision. Requires the adjudication batch in the sampling plan.",
    }
    (HERE / "sample_feasibility.json").write_text(json.dumps(feas, indent=1, default=str) + "\n")
    plan["strata_definition"] = "source | alignment tier | injection type or signal | mechanical class | model type"
    plan["partition_rule"] = "problem-level: sha256(seed|partition|split|hash_id) < development_fraction -> DEVELOPMENT; pilot problems -> PILOT_DEVELOPMENT; all turns and both sources of a problem share one partition"
    plan["selection_rule"] = "within each stratum: order by sha256(seed|sample|turn_id); take quota = clamp(ceil(fraction*n), min, max) (NO_MODEL_CONTENT strata capped), at most one turn per conversation per partition"
    plan["outcome_blindness"] = "No consequence, regret, feasibility or solver output of any corrupted model is computed or used; only historical gold-model solvability (a property of the gold model) restricts the frame."
    (HERE / "sampling_plan.json").write_text(json.dumps(plan, indent=1, default=str) + "\n")
    (HERE / "task2c2_reconciliation.json").write_text(json.dumps(recon, indent=1) + "\n")
    print(json.dumps(recon["discrepancies"]), "| cases", len(cases), "| dialogues", len(dialogues), "| candidates", len(candidates))
    print("tiers:", inventory["alignment_tiers"])
    print("levels:", feas["levels"])
    print("mappability:", feas["by_mappability_and_parameter_count"])
    print("injected mappability:", feas["injected_only_by_mappability"], "| problems w/ PM injected:", feas["distinct_problems_with_potentially_mappable_injected"])
    print("calibration:", feas["calibration_pilot"]["mappability_vs_task2c2_eligibility"])
    print("projection:", feas["indicative_projection"])
    print("sampling:", plan["frame_size"], plan["partitions"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

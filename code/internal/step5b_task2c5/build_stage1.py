#!/usr/bin/env python3
"""Task 2C-5 stage 1: injection inventory (1,121 conversations), evaluation seal manifest, partition/access
accounting, and extraction of DEVELOPMENT injected-error targets.

Run: python3 -I -B build_stage1.py
"""

from __future__ import annotations

import collections
import json
import re
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib5 import (AUTHORIZED, BA, CM, PATHS, DecisionError, frozen_partition, hk, lib4, lib4a,  # noqa: E402
                  load_candidates_metadata, load_jsonl, sha)

C1 = CM.C1
TRAILING_PAREN = re.compile(r"\(([^()]{1,80})\)\)?\s*[.!]?\s*$")
TAG_LEXICON = re.compile(r"inconsisten|exaggerat|confusion|non-?sequitur|incomplete|too much information|misinterpret|"
                         r"illogical|distract|wrong number", re.I)


def v2_tag(answer):
    """Version-2 annotation detector (authorised conversations only): a trailing parenthetical whose content is a
    generator type label. Returns the raw label or None."""
    m = TRAILING_PAREN.search(answer)
    return m.group(1).strip() if m and TAG_LEXICON.search(m.group(1)) else None


def v2_label(raw):
    r = raw.upper()
    for key, lab in (("TOO MUCH", "TOO MUCH INFORMATION"), ("NON", "NON-SEQUITUR"), ("SEQUITUR", "NON-SEQUITUR"),
                     ("EXAGGERAT", "EXAGGERATED"), ("CONFUSION", "CONFUSION"), ("INCOMPLETE", "INCOMPLETE"),
                     ("DISTRACT", "DISTRACTION"), ("INCONSISTENT", "INCONSISTENT"), ("ILLOGICAL", "INCONSISTENT"),
                     ("MISINTERPRET", "INCONSISTENT"), ("WRONG NUMBER", "INCONSISTENT")):
        if key in r:
            return lab
    return "OTHER"


def dump(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n")


def norm_tag(t):
    return None if t is None else re.sub(r"\s+", " ", str(t)).strip().upper()


def build():
    corpus = json.loads(PATHS["corpus"].read_text())
    plan = json.loads(PATHS["plan"].read_text())
    meta = load_candidates_metadata()
    by_conv = collections.defaultdict(list)
    for m in meta.values():
        by_conv[m["dialogue_key"]].append(m)
    gz = zipfile.ZipFile(CM.PATHS["gemini_zip"])
    pz = zipfile.ZipFile(CM.PATHS["gpt_zip"])
    gem, _, gpt = BA.load_dialogues()
    gold = CM.load_gold_all()
    pilot_lines = set(lib4.ML.PILOT)

    # ------------------------------------------------------------------ inventory
    convs = []
    for d in corpus["dialogues"]:
        key = d["dialogue_key"]
        cands = by_conv.get(key, [])
        tgt = (d.get("alignment") or {}).get("target")
        hash_id = (d.get("gold") or {}).get("hash_id") if tgt else None
        recorded = {c["partition"] for c in cands}
        is_pilot = bool(tgt) and tgt["split"] == "train" and tgt["line"] in pilot_lines
        part = recorded.pop() if len(recorded) == 1 else frozen_partition(tgt["split"] if tgt else None, hash_id, is_pilot)
        if recorded:
            raise DecisionError(f"{key}: candidates span several partitions")
        tags = sorted([c for c in cands if "INJECTION_TAG" in c["discovery_signals"]], key=lambda c: c["message_index"])
        member = d["file"]
        zf = gz if d["source"] == "gemini" else pz
        file_sha = lib4.hashlib.sha256(zf.read(member)).hexdigest() if member in zf.namelist() else None
        meta_events = None
        if d["source"] == "gpt":
            meta_events = gpt[d["local_id"]]["inject_meta"]           # source-level metadata, not answer text
        rec = {"conversation_id": key, "source": d["source"], "nl4opt_split_of_file": d["split"],
               "file": member, "file_sha256": file_sha, "parse": d["parse"],
               "alignment_tier": (d.get("alignment") or {}).get("tier"),
               "gold_problem": {"split": tgt["split"], "line": tgt["line"], "hash_id": hash_id} if tgt and hash_id else None,
               "partition": part, "partition_source": "Task 2C-3 candidate record" if cands else "frozen Task 2C-3 rule re-applied (no candidates recorded)",
               "content_access": "AUTHORIZED_DEVELOPMENT" if part in AUTHORIZED else "SEALED_METADATA_ONLY",
               "n_client_turns": d.get("n_client_turns"),
               "injection_annotations": [{"turn_id": c["turn_id"], "client_turn": c["client_turn_index"],
                                          "message_index": c["message_index"], "label": norm_tag(c["injection_tag"]),
                                          "label_raw": c["injection_tag_raw"],
                                          "annotation_source": "GPT_INJECT_META_LINE" if c["injection_tag_raw"] == "meta line"
                                          else "IN_TEXT_TRAILING_TAG",
                                          "answer_sha256": c["answer_sha256"]} for c in tags],
               "gpt_inject_meta_events": meta_events,
               "validator_only_incorrect_turns": sorted(c["turn_id"] for c in cands if "VALIDATOR_ONLY_INCORRECT" in c["discovery_signals"]),
               "gold_deviation_only_turns": sorted(c["turn_id"] for c in cands if c["discovery_signals"] == ["GOLD_NUMERIC_DEVIATION"])}
        n = len(tags)
        rec["annotation_status"] = {0: "NO_IDENTIFIABLE_TARGET", 1: "EXACTLY_ONE"}.get(n, "MULTIPLE")
        if meta_events is not None:
            meta_turns = sorted(e["turn"] for e in meta_events)
            rec["gpt_meta_vs_tag"] = {"meta_turns": meta_turns, "n_meta_events": len(meta_events),
                                      "consistent": len(meta_events) == n}
        convs.append(rec)

    # version-2 annotation scan: AUTHORISED conversations only (content access); sealed ones keep the recorded v1 tags
    turns_by = {}
    for rec in convs:
        if rec["content_access"] != "AUTHORIZED_DEVELOPMENT":
            rec["annotations_v2"] = None
            rec["v2_note"] = "SEALED: content not scanned; recorded (v1) annotations only, which may be incomplete"
            continue
        src = rec["conversation_id"].split(":")[0]
        turns = lib4a.dialogue_turns({"source": src, "dialogue_key": rec["conversation_id"]}, gem, gpt)
        turns_by[rec["conversation_id"]] = turns
        recorded = {a["client_turn"]: a for a in rec["injection_annotations"]}
        v2 = []
        for t in turns:
            raw = v2_tag(t["answer"])
            if t["k"] in recorded:
                v2.append({**recorded[t["k"]], "detected_by": "RECORDED_V1"})
            elif raw:
                tid = f"{rec['conversation_id']}:c{t['k']}" if src == "gemini" else f"{rec['conversation_id']}:{t.get('turn_label')}"
                v2.append({"turn_id": tid, "client_turn": t["k"], "message_index": t["message_index"],
                           "label": v2_label(raw), "label_raw": raw, "annotation_source": "IN_TEXT_TRAILING_TAG",
                           "answer_sha256": sha(t["answer"]), "detected_by": "RECOVERED_V2_PARSER"})
        rec["annotations_v2"] = v2
        rec["annotation_status_v2"] = {0: "NO_IDENTIFIABLE_TARGET", 1: "EXACTLY_ONE"}.get(len(v2), "MULTIPLE")
        if not v2:
            rec["zero_tag_investigation"] = {"trailing_parentheticals": [
                {"client_turn": t["k"], "text": TRAILING_PAREN.search(t["answer"]).group(1)}
                for t in turns if TRAILING_PAREN.search(t["answer"])]}

    n_by = collections.Counter(r["annotation_status"] for r in convs)
    multi = [r for r in convs if r["annotation_status"] == "MULTIPLE" or r.get("annotation_status_v2") == "MULTIPLE"]
    inv = {"about": "One record per canonical conversation (1,121 = 1,101 Gemini + 20 GPT). Injection ANNOTATIONS are "
                    "the trailing generator tag in the user answer (Gemini, GPT) or the GPT inject-meta line, as "
                    "recorded by Task 2C-3. They identify which answer to examine; they are not correctness labels. "
                    "Validator predictions and mechanically detected deviations are listed separately.",
           "n_conversations": len(convs), "by_source": dict(collections.Counter(r["source"] for r in convs)),
           "annotation_status_counts": dict(n_by),
           "annotation_status_counts_note": "v1 = annotations recorded by the Task 2C-1/2C-3 parser for all 1,121 conversations.",
           "authorised_v2_status_counts": dict(collections.Counter(r["annotation_status_v2"] for r in convs if r["annotations_v2"] is not None)),
           "authorised_v1_vs_v2": {"n_conversations": sum(r["annotations_v2"] is not None for r in convs),
                                   "v1_annotations": sum(len(r["injection_annotations"]) for r in convs if r["annotations_v2"] is not None),
                                   "v2_annotations": sum(len(r["annotations_v2"]) for r in convs if r["annotations_v2"] is not None),
                                   "recovered_by_v2": [a["turn_id"] for r in convs if r["annotations_v2"] for a in r["annotations_v2"] if a["detected_by"] == "RECOVERED_V2_PARSER"]},
           "n_injection_annotations": sum(len(r["injection_annotations"]) for r in convs),
           "multiple_annotation_conversations": [{"conversation_id": r["conversation_id"], "partition": r["partition"],
                                                  "annotations": r["annotations_v2"] if r["annotations_v2"] is not None else r["injection_annotations"]} for r in multi],
           "annotation_status_by_partition": {f"{a}|{b}": v for (a, b), v in sorted(collections.Counter(
               (r["partition"], r["annotation_status"]) for r in convs).items())},
           "label_distribution": dict(collections.Counter(a["label"] for r in convs for a in r["injection_annotations"])),
           "gpt_meta_line_consistency": {r["conversation_id"]: r["gpt_meta_vs_tag"] for r in convs if r["source"] == "gpt"},
           "distinctions": {
               "injection_event": "generator act; directly recorded only for GPT (inject_meta). For Gemini the event is inferred from the in-text tag.",
               "injection_label": "the type tag (e.g. EXAGGERATED) attached to the answer",
               "validator_prediction": "Gemini validator Correct/Incorrect (LLM output); supplementary only",
               "natural_error_signal": "Task 2C-3 GOLD_NUMERIC_DEVIATION without tag (mechanical screen; unverified)"},
           "realization_note": "Whether an injection produced an observable error can only be judged from content; this is "
                               "done for authorised DEVELOPMENT targets (development_injected_target_adjudications.jsonl).",
           "conversations": convs}
    dump("injection_inventory.json", inv)

    # ------------------------------------------------------------------ seal manifest + accounting
    eval188 = plan["selected"]["EVALUATION"]
    seal = []
    for tid in eval188:
        m = meta[tid]
        seal.append({"turn_id": tid, "conversation_id": m["dialogue_key"], "problem_id": m["cluster_problem"],
                     "source": m["source"], "partition": m["partition"], "is_injection_annotated": "INJECTION_TAG" in m["discovery_signals"],
                     "injection_label_recorded": norm_tag(m["injection_tag"]), "answer_sha256": m["answer_sha256"],
                     "provenance": "Task 2C-3 error_candidate_inventory.jsonl (metadata fields only)"})
    dump("evaluation_seal_manifest.json", {
        "about": "Cohort A: the 188 frozen Task 2C-3 EVALUATION candidates. Sealed: built from metadata fields and content "
                 "hashes only; no answer text or conversation content was read.",
        "n": len(seal), "n_injection_annotated": sum(s["is_injection_annotated"] for s in seal),
        "turn_ids_sha256": sha("\n".join(eval188)), "records": seal})

    probs = collections.defaultdict(set)
    for r in convs:
        if r["gold_problem"]:
            probs[(r["gold_problem"]["split"], r["gold_problem"]["hash_id"])].add(r["partition"])
    overlap = {f"{k[0]}:{k[1]}": sorted(v) for k, v in probs.items() if len({p for p in v if p != "PILOT_DEVELOPMENT"} | ({"DEVELOPMENT"} if "PILOT_DEVELOPMENT" in v else set())) > 1}
    # near-duplicate statements across different official records (offline Gold reference, not dialogue content)
    docs = collections.defaultdict(list)
    for (split, line), (h, rec) in gold.items():
        docs[re.sub(r"\W+", " ", rec["document"].lower()).strip()].append((split, line, h))
    part_of = {(r["gold_problem"]["split"], r["gold_problem"]["hash_id"]): r["partition"] for r in convs if r["gold_problem"]}
    dup = []
    for txt, recs in docs.items():
        if len(recs) > 1:
            parts = sorted({part_of.get((s, h), "NOT_IN_CORPUS") for s, _, h in recs})
            dup.append({"records": [f"{s}#{l}" for s, l, _ in recs], "partitions": parts,
                        "cross_partition": len({p for p in parts if p in ("DEVELOPMENT", "EVALUATION", "PILOT_DEVELOPMENT")}) > 1})
    tag_turns = [a for r in convs for a in r["injection_annotations"]]
    cohort = collections.Counter()
    for r in convs:
        for a in r["injection_annotations"]:
            if a["turn_id"] in set(eval188):
                cohort["A_frozen_evaluation_188"] += 1
            elif r["content_access"] == "AUTHORIZED_DEVELOPMENT":
                cohort["C_development_audit"] += 1
            else:
                cohort["B_newly_discovered_sealed:" + r["partition"]] += 1
    acc = {"about": "Who may be analysed now. Content access follows the frozen Task 2C-3 partition policy: DEVELOPMENT "
                    "and PILOT_DEVELOPMENT content may be inspected; EVALUATION, UNALIGNED and unpartitioned content stays "
                    "sealed. No conversation was moved or relabelled.",
           "conversations_by_partition": dict(collections.Counter(r["partition"] for r in convs)),
           "conversations_by_access": dict(collections.Counter(r["content_access"] for r in convs)),
           "injection_annotations_by_cohort": dict(cohort), "n_injection_annotations": len(tag_turns),
           "cohort_definitions": {
               "A": "Original frozen evaluation cohort: the 188 Task 2C-3 EVALUATION candidates (sealed).",
               "B": "Newly discovered injected-error targets outside DEVELOPMENT (EVALUATION partition not in the 188, UNALIGNED): sealed, metadata only; analysis needs a pre-registered split decision.",
               "C": "DEVELOPMENT audit cohort: injection-annotated answers in DEVELOPMENT / PILOT_DEVELOPMENT conversations (inspected here)."},
           "problem_level_partition_overlap": overlap,
           "duplicate_official_statements": {"n_groups": len(dup), "cross_partition_groups": [x for x in dup if x["cross_partition"]]},
           "unaligned_note": "UNALIGNED conversations (uncertain alignment or duplicate targets) have no problem and therefore no partition; they are neither DEVELOPMENT nor EVALUATION and need an explicit decision.",
           "proposed_split_decision_required_for": dict(collections.Counter(r["partition"] for r in convs if r["content_access"] != "AUTHORIZED_DEVELOPMENT" and r["injection_annotations"]))}
    dump("partition_access_accounting.json", acc)

    # ------------------------------------------------------------------ development targets
    targets = []
    for r in convs:
        if r["content_access"] != "AUTHORIZED_DEVELOPMENT":
            continue
        for a in r["annotations_v2"]:
            m = meta.get(a["turn_id"])
            c = {"source": r["source"], "dialogue_key": r["conversation_id"], "message_index": a["message_index"],
                 "turn_id": a["turn_id"]}
            pre, n_later = lib4a.prefix(c, gem, gpt)
            tgt = pre[-1]
            if m is not None and tgt["answer"] != m["_answer"]:
                raise DecisionError(f"{a['turn_id']}: canonical text != inventory text")
            gp = r["gold_problem"]
            h, rec = gold[(gp["split"], gp["line"])]
            if h != gp["hash_id"]:
                raise DecisionError(f"{a['turn_id']}: gold hash mismatch")
            raw_tag = v2_tag(tgt["answer"])
            body = TRAILING_PAREN.sub("", tgt["answer"]).rstrip() if raw_tag else tgt["answer"]
            targets.append({
                "turn_id": a["turn_id"], "conversation_id": r["conversation_id"],
                "problem_id": f"{gp['split']}#{gp['line']}", "source": r["source"], "nl4opt_split": gp["split"],
                "nl4opt_line": gp["line"], "gold_hash_id": h, "partition": r["partition"],
                "injection_category": a["label"],
                "injection_annotation": {"raw": a["label_raw"], "source": a["annotation_source"],
                                         "detected_by": a["detected_by"], "in_text_tag": raw_tag},
                "target_client_turn": tgt["k"], "target_message_index": tgt["message_index"],
                "injected_answer_verbatim": tgt["answer"], "injected_answer_without_annotation": body,
                "preceding_agent_question": tgt["question"],
                "prefix": [{"client_turn": t["k"], "agent_question": t["question"], "user_answer": t["answer"]} for t in pre[:-1]],
                "n_later_turns_not_used": n_later,
                "official_statement": rec["document"], "gold_ir_sha256": lib4.gold_ir_hash(rec),
                "validator_prediction_supplementary": (m or {}).get("validator_verdict_supplementary", tgt.get("validator_verdict")),
                "in_task2c3_candidate_inventory": m is not None,
                "multi_annotation_conversation": r["annotation_status_v2"] == "MULTIPLE",
                "alignment_tier": r["alignment_tier"]})
    (HERE / "development_injected_error_targets.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in targets))
    print(json.dumps({"inventory": inv["annotation_status_counts"], "n_ann": inv["n_injection_annotations"],
                      "access": acc["conversations_by_access"], "cohorts": acc["injection_annotations_by_cohort"],
                      "overlap": len(overlap), "dup_groups": acc["duplicate_official_statements"]["n_groups"],
                      "cross_dup": len(acc["duplicate_official_statements"]["cross_partition_groups"]),
                      "targets": len(targets), "eval188_injected": sum(s["is_injection_annotated"] for s in seal),
                      "gpt_meta": inv["gpt_meta_line_consistency"]}, indent=0, default=str))


if __name__ == "__main__":
    build()

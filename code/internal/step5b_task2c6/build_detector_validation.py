#!/usr/bin/env python3
"""Build the v3 detector test cases (from authorised DEVELOPMENT content + documented synthetic cases) and validate the
detector on every authorised conversation. Never opens sealed archive members.

Run: python3 -I -B build_detector_validation.py
"""

from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import injection_detector_v3 as D  # noqa: E402
from lib6 import authorised_conversations, inventory, load_authorised_turns, sha, turn_id  # noqa: E402

# Hand-assigned expected outcome for every DISTINCT parenthetical content observed in authorised user answers
# (Task 2C-6 analyst labelling; reviewed against the surrounding answer). None = ordinary parenthetical.
EXPECTED_OBSERVED = {
    "Exaggerated": "EXAGGERATED", "exaggerated": "EXAGGERATED", "EXAGGERATED": "EXAGGERATED",
    "Too Much Information": "TOO MUCH INFORMATION", "Too much information": "TOO MUCH INFORMATION",
    "TOO MUCH INFORMATION": "TOO MUCH INFORMATION",
    "Confusion": "CONFUSION", "CONFUSION": "CONFUSION",
    "Non-sequitur": "NON-SEQUITUR", "Non-Sequitur": "NON-SEQUITUR",
    "Incomplete": "INCOMPLETE", "Incomplete Sentence": "INCOMPLETE", "Incomplete Thought": "INCOMPLETE",
    "Incomplete, Distracting": "INCOMPLETE",
    "Inconsistent": "INCONSISTENT", "inconsistent": "INCONSISTENT", "INCONSISTENT": "INCONSISTENT",
    "Inconsistent - Misinterpretation of units": "INCONSISTENT", "INCONSISTENT - MISINTERPRETATION OF UNITS": "INCONSISTENT",
    "Inconsistent: Illogical proportion calculation": "INCONSISTENT", "Inconsistent - Illogical Proportion Calculation": "INCONSISTENT",
    "Inconsistent:  Wrong number": "INCONSISTENT", "Inconsistent: Applying fractional units to physical objects": "INCONSISTENT",
    "ILLOGICAL PROPORTION CALCULATION": "INCONSISTENT", "Illogical Proportion Calculation": "INCONSISTENT",
    "Misinterpretation of units": "INCONSISTENT",
    "Distraction": "DISTRACTION", "Distracted": "DISTRACTION",
    "L": None, "M": None, "k": None, "x1": None, "x2": None, "gondolas and buses combined": None, "around one-third": None,
    "more than half": None, "which is $55": None, "in watt": None, "I don't know about any other limitations": None,
    "A, D, E, and K": None, "B vitamins and vitamin C": None, "thiamine": None, "riboflavin": None, "niacin": None,
    "pantothenic acid": None, "pyridoxine": None, "biotin": None, "folate": None, "cobalamin": None,
}
SYNTHETIC = [  # documented synthetic cases (not corpus content); 'Error:' format is from the task brief
    {"id": "S01", "text": "The cost is $5. (Error: wrong coefficient)", "expected": [("ERROR_UNSPECIFIED", "TERMINAL", [])]},
    {"id": "S02", "text": "We have 20 units. (Error: Exaggerated value)", "expected": [("EXAGGERATED", "TERMINAL", [])]},
    {"id": "S03", "text": "We don't want to optimize anything. Confusion)", "expected": [("CONFUSION", "TERMINAL", ["MALFORMED_MISSING_OPEN"])]},
    {"id": "S04", "text": "It costs 300%. (Inconsistent))", "expected": [("INCONSISTENT", "TERMINAL", ["MALFORMED_DOUBLE_CLOSE"])]},
    {"id": "S05", "text": "Well (Confusion) the profit is $3.", "expected": [("CONFUSION", "NON_TERMINAL", [])]},
    {"id": "S06", "text": "A lot! (Exaggerated) And we never stop. (Non-sequitur)", "expected": [("EXAGGERATED", "NON_TERMINAL", []), ("NON-SEQUITUR", "TERMINAL", [])]},
    {"id": "S07", "text": "We sell (confusing) items.", "expected": []},
    {"id": "S08", "text": "Here is an (incomplete list below) of items.", "expected": []},
    {"id": "S09", "text": "Terms are non-negotiable (see Table 1).", "expected": []},
    {"id": "S10", "text": "We make chairs (x1) and tables (x2).", "expected": []},
    {"id": "S11", "text": "Minimize cost (inconsistent).", "expected": [("INCONSISTENT", "TERMINAL", [])]},
    {"id": "S12", "text": "Each costs $4 (Giving Too Much Information)", "expected": [("TOO MUCH INFORMATION", "TERMINAL", [])]},
]


def norm(anns):
    return [(a["label"], a["position"], a["malformed"]) for a in anns]


def main():
    inv = inventory()
    auth = authorised_conversations(inv)
    cases, examples = [], collections.defaultdict(list)
    results, mism = [], []
    seen_contents = collections.Counter()
    v2 = {c["conversation_id"]: sorted(a["turn_id"] for a in c["annotations_v2"]) for c in auth}
    for c in auth:
        turns, gpt_text = load_authorised_turns(c)
        meta = D.detect_gpt_metadata(gpt_text) if gpt_text is not None else None
        res = D.detect_conversation(turns, meta)
        ids = sorted({turn_id(c["conversation_id"], next(t for t in turns if t["k"] == a["client_turn"])) for a in res["annotations"]})
        if meta is not None:
            ids = sorted(set(ids) | {f"{c['conversation_id']}:t{x}" for x in res["gpt_channels"]["union_turns"]})
        results.append({"conversation_id": c["conversation_id"], "status": res["status"], "flags": res["flags"],
                        "target_turn_ids": ids, "annotations": [{k: a[k] for k in ("client_turn", "raw", "label", "qualifier", "position", "malformed", "span")} for a in res["annotations"]],
                        "gpt_channels": res["gpt_channels"], "matches_task2c5_v2": ids == v2[c["conversation_id"]]})
        if ids != v2[c["conversation_id"]]:
            mism.append({"conversation_id": c["conversation_id"], "v3": ids, "task2c5_v2": v2[c["conversation_id"]]})
        for t in turns:
            for m in re.finditer(r"\(([^()]{1,120})\)", t["answer"]):
                seen_contents[m.group(1)] += 1
                if len(examples[m.group(1)]) < 1:
                    examples[m.group(1)].append({"turn_id": turn_id(c["conversation_id"], t),
                                                 "excerpt": t["answer"][max(0, m.start() - 60):m.end() + 3]})
    # observed-format cases
    unlabelled = sorted(set(seen_contents) - set(EXPECTED_OBSERVED))
    tp = fp = fn = tn = 0
    for content, n in sorted(seen_contents.items()):
        exp = EXPECTED_OBSERVED.get(content, "UNLABELLED")
        got = D.classify_content(content)
        got_label = got["label"] if got else None
        ok = got_label == exp
        if exp is None:
            tn += got_label is None
            fp += got_label is not None
        else:
            tp += got_label == exp
            fn += got_label != exp
        cases.append({"case_id": "O" + sha(content)[:6], "source": "AUTHORISED_DEVELOPMENT", "content": content, "occurrences": n,
                      "expected_label": exp, "detected_label": got_label, "pass": ok, "example": examples[content][0]})
    syn = []
    for s in SYNTHETIC:
        got = norm(D.detect_in_answer(s["text"]))
        exp = [tuple([a, b, c]) for a, b, c in s["expected"]]
        syn.append({**s, "source": "SYNTHETIC_DOCUMENTED", "detected": got, "pass": [tuple(x) for x in got] == exp})
    (HERE / "injection_detector_test_cases.json").write_text(json.dumps({
        "about": "Every distinct parenthetical observed in authorised DEVELOPMENT/PILOT client answers (hand-labelled: label vs "
                 "ordinary text) plus documented synthetic edge cases. Excerpts are authorised DEVELOPMENT content only.",
        "detector_version": D.VERSION, "observed_cases": cases, "synthetic_cases": syn, "unlabelled_observed_contents": unlabelled},
        indent=1, ensure_ascii=False, default=list) + "\n")
    st = collections.Counter(r["status"] for r in results)
    val = {"about": "Detector v3 executed on all authorised DEVELOPMENT/PILOT conversations only (archive members of sealed "
                    "conversations were not opened).",
           "detector_version": D.VERSION, "n_conversations": len(results), "status_counts": dict(st),
           "n_target_turns": sum(len(r["target_turn_ids"]) for r in results),
           "observed_format_accuracy": {"true_positive": tp, "false_negative": fn, "true_negative": tn, "false_positive": fp,
                                        "distinct_contents": len(cases), "all_pass": all(c["pass"] for c in cases)},
           "synthetic_cases_all_pass": all(s["pass"] for s in syn),
           "agreement_with_task2c5_v2": {"identical_conversations": sum(r["matches_task2c5_v2"] for r in results), "mismatches": mism},
           "flags": dict(collections.Counter(f for r in results for f in r["flags"])),
           "multiple": [r["conversation_id"] for r in results if r["status"] == "MULTIPLE"],
           "zero": [r["conversation_id"] for r in results if r["status"] == "ZERO"],
           "gpt_channel_consistency": {r["conversation_id"]: r["gpt_channels"] for r in results if r["gpt_channels"]},
           "label_counts": dict(collections.Counter(a["label"] for r in results for a in r["annotations"])),
           "raw_format_counts": dict(collections.Counter(a["raw"].strip() for r in results for a in r["annotations"])),
           "per_conversation": results}
    (HERE / "injection_detector_validation.json").write_text(json.dumps(val, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: val[k] for k in ("n_conversations", "status_counts", "n_target_turns", "observed_format_accuracy",
                                          "synthetic_cases_all_pass", "flags", "multiple", "zero")}), mism, unlabelled,
          [s["id"] for s in syn if not s["pass"]])


if __name__ == "__main__":
    main()

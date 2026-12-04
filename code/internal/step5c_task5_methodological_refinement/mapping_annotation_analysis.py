#!/usr/bin/env python3
"""Section 3.4 — analysis of REAL human mapping annotations. Refuses to compute anything without two completed,
distinct annotator files. Never generates annotations. Writes mapping_validation_status.json.

Usage:
  python3 -I -B mapping_annotation_analysis.py                      # status only (HUMAN_VALIDATION_PENDING if no files)
  python3 -I -B mapping_annotation_analysis.py --a A.csv --b B.csv [--adjudicated ADJ.csv]
"""

import argparse
import collections
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABELS = {"CORRECT", "PARTIALLY_CORRECT", "INCORRECT", "AMBIGUOUS", "NOT_VERIFIABLE"}
FIELDS = ["role_label", "variable_label", "constraint_label", "value_label", "span_label", "new_structure_label", "ambiguity_label", "overall_label"]


def read(p):
    with open(p, newline="") as f:
        return {r["item_id"]: r for r in csv.DictReader(f)}


def check_file(rows, sample_ids):
    probs = []
    if set(rows) != sample_ids:
        probs.append(f"item set differs from the sample ({len(set(rows) ^ sample_ids)} items)")
    ann = {r.get("annotator_id", "").strip() for r in rows.values()}
    if len(ann) != 1 or "" in ann:
        probs.append("annotator_id missing or inconsistent")
    for iid, r in rows.items():
        for f in FIELDS:
            if (r.get(f) or "").strip() not in LABELS:
                probs.append(f"{iid}:{f} invalid label '{r.get(f)}'")
                break
    return probs, (ann.pop() if len(ann) == 1 else None)


def cohen_kappa(x, y):
    n = len(x)
    if n == 0:
        return None
    cats = sorted(set(x) | set(y))
    po = sum(a == b for a, b in zip(x, y)) / n
    px, py = collections.Counter(x), collections.Counter(y)
    pe = sum(px[c] * py[c] for c in cats) / n ** 2
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - m, 3), round(c + m, 3)]


def accuracy(rows, key, field):
    """Strict accuracy = CORRECT / (items not NOT_VERIFIABLE); lenient adds PARTIALLY_CORRECT and AMBIGUOUS."""
    out = {}
    strata = collections.defaultdict(list)
    for iid, r in rows.items():
        strata["ALL"].append(r[field])
        strata[key.get(iid, {}).get("stratum", "?")].append(r[field])
    for s, labs in strata.items():
        v = [l for l in labs if l != "NOT_VERIFIABLE"]
        k = sum(l == "CORRECT" for l in v)
        kl = sum(l in ("CORRECT", "PARTIALLY_CORRECT", "AMBIGUOUS") for l in v)
        out[s] = {"n_verifiable": len(v), "strict": round(k / len(v), 3) if v else None, "strict_ci95": wilson(k, len(v)),
                  "lenient": round(kl / len(v), 3) if v else None, "lenient_ci95": wilson(kl, len(v)), "not_verifiable": len(labs) - len(v)}
    return out


def analyse(a_path, b_path, adj_path=None):
    sample_ids = set(read(HERE / "mapping_annotation_template.csv"))
    key = {k["item_id"]: k for k in json.loads((HERE / "mapping_annotation_private_key.json").read_text())["items"]}
    A, B = read(a_path), read(b_path)
    pa, ida = check_file(A, sample_ids)
    pb, idb = check_file(B, sample_ids)
    if pa or pb or ida == idb:
        raise SystemExit(f"annotation files invalid: A={pa[:3]} B={pb[:3]} same_annotator={ida == idb}")
    ids = sorted(sample_ids)
    agree = {f: {"cohen_kappa": round(cohen_kappa([A[i][f] for i in ids], [B[i][f] for i in ids]), 3),
                 "raw_agreement": round(sum(A[i][f] == B[i][f] for i in ids) / len(ids), 3)} for f in FIELDS}
    disagreements = [{"item_id": i, "fields": [f for f in FIELDS if A[i][f] != B[i][f]]} for i in ids if any(A[i][f] != B[i][f] for f in FIELDS)]
    res = {"status": "AGREEMENT_COMPUTED_ADJUDICATION_PENDING", "annotators": [ida, idb], "n_items": len(ids), "agreement": agree,
           "n_items_with_disagreement": len(disagreements), "disagreements": disagreements}
    if adj_path:
        J = read(adj_path)
        pj, _ = check_file(J, sample_ids)
        if pj:
            raise SystemExit(f"adjudicated file invalid: {pj[:3]}")
        res["status"] = "HUMAN_VALIDATED"
        res["accuracy"] = {"mapping_overall": accuracy(J, key, "overall_label"), "role": accuracy(J, key, "role_label"),
                           "numeric_extraction": accuracy(J, key, "value_label"), "source_spans": accuracy(J, key, "span_label"),
                           "ambiguity_handling": accuracy(J, key, "ambiguity_label"), "variable": accuracy(J, key, "variable_label"),
                           "constraint": accuracy(J, key, "constraint_label"), "new_structure": accuracy(J, key, "new_structure_label")}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a")
    ap.add_argument("--b")
    ap.add_argument("--adjudicated")
    ap.add_argument("--out", default=str(HERE / "mapping_validation_status.json"))
    args = ap.parse_args()
    base = {"package": {"sample": "mapping_annotation_sample.csv", "template": "mapping_annotation_template.csv", "guidelines": "mapping_annotation_guidelines.md",
                        "n_items": len(read(HERE / "mapping_annotation_template.csv")), "design": "one condition per conversation (no counterpart exposure), 2 independent annotators + adjudication"},
            "machine_audit": "none performed for accuracy claims; any machine audit would be labelled MACHINE_AUDIT and is not a substitute for human validation"}
    if not (args.a and args.b):
        res = {"status": "HUMAN_VALIDATION_PENDING", "reason": "no human annotation files supplied; no agreement or accuracy computed",
               "claim_allowed": "mapping COVERAGE only (184/200); mapping ACCURACY must not be claimed"}
    else:
        res = analyse(args.a, args.b, args.adjudicated)
        res["claim_allowed"] = "accuracy with CIs" if res["status"] == "HUMAN_VALIDATED" else "inter-annotator agreement only"
    Path(args.out).write_text(json.dumps(base | res, indent=1) + "\n")
    print(json.dumps({"status": res["status"]}))


if __name__ == "__main__":
    main()

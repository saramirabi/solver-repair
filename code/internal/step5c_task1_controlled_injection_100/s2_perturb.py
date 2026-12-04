#!/usr/bin/env python3
"""Stage 2 — deterministic perturbation values (seed 2027) for the 100 selected sites. No solver is called.

Families (relative change of the user-stated value): SMALL 1-5%, MODERATE 10-25%, LARGE 50-100% (decreases capped at
90% so non-negative parameters stay positive). Assignment: within each category, sites sorted by seeded hash and
assigned SMALL/MODERATE/LARGE cyclically; sign by seeded coin. Rounding keeps the stated precision where possible;
if rounding erases the change, one more decimal is allowed (max +2), else the value moves by one unit in the last
place. Integer-valued bounds of integer variables stay integers. Percent tokens stay percentages in (0, 100).

Run: python3 -I -B s2_perturb.py
"""

from __future__ import annotations

import collections
import json
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from lib_c import ML, dump, dump_jsonl, gold_context, hk, hu, lib6, load_jsonl, parse_number  # noqa: E402

FAMILIES = {"SMALL": (0.01, 0.05), "MODERATE": (0.10, 0.25), "LARGE": (0.50, 1.00)}
SCALE = {"thousand": 10**3, "million": 10**6, "billion": 10**9}
# discrete count nouns directly after the number -> the perturbed value stays an integer (documented rule P4)
import re as _re
COUNT_NOUN = _re.compile(r"^\s*(?:\w+\s+){0,2}?(persons?|people|workers?|employees?|staff|teams?|dogs?|ships?|trucks?|vans?|cars?|"
                         r"buses|bikes?|scooters?|machines?|trips?|commercials?|ads?|containers?|customers?|managers?|interns?|engineers?|"
                         r"helicopters?|planes?|boats?|tables?|chairs?|students?|nurses?|doctors?)\b", _re.I)


def decimals(raw_num: str) -> int:
    s = raw_num.replace(",", "")
    return len(s.split(".")[1]) if "." in s else 0


def realised_family(rel):
    a = abs(rel)
    return "SMALL" if a < 0.075 else ("MODERATE" if a < 0.375 else "LARGE")


def perturb(v: Fraction, fam: str, key, integer_only: bool, d0: int, percent: bool):
    lo, hi = FAMILIES[fam]
    r = lo + (hi - lo) * hu("r", *key)
    sign = -1 if hu("sign", *key) < 0.5 else 1
    if sign < 0 and fam == "LARGE":
        r = min(r, 0.90)
    if percent and v * (1 + sign * Fraction(r)) >= 100:
        sign = -1
    target = float(v) * (1 + sign * r)
    for extra in ([0] if integer_only else [0, 1, 2]):
        d = d0 + extra
        nv = Decimal(str(round(target, d))).quantize(Decimal(1).scaleb(-d)) if d > 0 else Decimal(int(round(target)))
        if Fraction(str(nv)) != v and Fraction(str(nv)) > 0:
            return Fraction(str(nv)), d, r * sign, "rounded"
    step = Fraction(1, 10 ** d0) * sign
    nv = v + step if v + step > 0 else v - step
    return nv, d0, r * sign, "one_unit_last_place"


def fmt(v: Fraction, d: int) -> str:
    if v.denominator == 1 and d == 0:
        return str(v.numerator)
    return f"{float(v):.{max(d, 1)}f}".rstrip("0").rstrip(".") if d else str(float(v))


def main():
    sel = load_jsonl(HERE / "selected_conversations.jsonl")
    convs = {c["conversation_id"]: c for c in lib6.authorised_conversations()}
    fam_assign = {}
    for cat in sorted({s["category"] for s in sel}):
        items = sorted([s for s in sel if s["category"] == cat], key=lambda s: hk("family", s["conversation_id"]))
        for i, s in enumerate(items):
            fam_assign[s["conversation_id"]] = ["SMALL", "MODERATE", "LARGE"][i % 3]
    specs = []
    for s in sel:
        cid = s["conversation_id"]
        ctx = gold_context(s["gold_problem"])
        occ = {o.occ_id: o for o in ctx["occ"]}
        turns, _ = lib6.load_authorised_turns(convs[cid])
        t = next(x for x in turns if x["k"] == s["site"]["k"])
        site = s["site"]
        changes = []
        if s["category"] == "OBJECTIVE_SENSE":
            g = ctx["gold_sense"]
            new = "maximize" if g == "minimize" else "minimize"
            changes.append({"occ_id": "OBJ.direction", "gold_raw": occ["OBJ.direction"].raw, "gold_sense": g,
                            "new_ir_raw": new, "new_sense": new, "answer_span": None})
            fam = "NOT_APPLICABLE_SENSE"
        else:
            fam = fam_assign[cid]
            qs = {q.raw: q for q in ML.extract_quantities(t["answer"])}
            for i, (oid, span) in enumerate(zip(site["occ_ids"], site["raw_spans"])):
                o, q = occ[oid], qs[span]
                gold_raw = str(o.raw)
                percent = q.percent
                rule = site["normalisation"][i] if isinstance(site["normalisation"], list) else site["normalisation"]
                stated = q.value                       # value as stated in the answer (percent number if %)
                after = t["answer"][t["answer"].index(span) + len(span):][:40]
                count_noun = bool(COUNT_NOUN.match(after))
                integer_only = stated.denominator == 1 and (o.kind in ("variable_lower_bound", "variable_upper_bound", "sum_rhs") or count_noun)
                num_part = span.replace("$", "").replace(",", "").replace("%", "").split()[0].lstrip("-")
                d0 = decimals(num_part)
                scale = SCALE.get(q.scale_word, 1)      # perturb the mantissa of '5 million', keep the scale word
                nm, d, rel, how = perturb(stated / scale, fam, (cid, oid), integer_only, d0, percent)
                nv = nm * scale
                # IR token in the same representation as the gold token
                if "absolute->millions" in rule:
                    ir_val = nv / 10 ** 6
                else:
                    ir_val = nv
                ir_raw = (fmt(ir_val, d + (6 if "millions" in rule else 0)) + "%") if gold_raw.strip().endswith("%") else fmt(ir_val, d + (6 if "millions" in rule else 0))
                if gold_raw.strip().endswith("%") and not percent:
                    raise SystemExit(f"{cid}: gold percent token but non-percent answer")
                ctxname = "ratio_limit" if o.kind == "ratio_limit" else ("coeff" if "coefficient" in o.kind else "limit")
                parsed = parse_number(ir_raw, context=ctxname)
                expect = float(nv / 100) if percent else float(ir_val)
                if abs(parsed - expect) > 1e-9 * max(1, abs(expect)):
                    raise SystemExit(f"{cid}: converter parses {ir_raw!r} as {parsed}, expected {expect}")
                changes.append({"occ_id": oid, "occ_kind": o.kind, "gold_raw": o.raw, "gold_value": o.value,
                                "answer_span": span, "stated_value": str(stated), "new_stated_value": str(nv),
                                "new_stated_display": fmt(nm, d) + (" " + q.scale_word if q.scale_word else "") + ("%" if percent else ""),
                                "integer_only": integer_only,
                                "new_ir_raw": ir_raw, "converter_parsed_new": parsed,
                                "relative_change": float((nv - stated) / stated), "nominal_draw": rel,
                                "realised_family": realised_family(float((nv - stated) / stated)), "rounding": how,
                                "normalisation": rule})
        specs.append({"intervention_id": "CI-" + hk("iv", cid)[:8], "conversation_id": cid, "problem_id": s["problem_id"],
                      "source": s["source"], "category": s["category"], "site_client_turn": site["k"],
                      "nominal_family": fam, "changes": changes,
                      "protocol_scope": "EXTENSION_REQUIRED_MULTI_PARAMETER (outside primary v1.2)" if s["category"] == "MULTI_PARAMETER" else "V1.2_SINGLE_CHANGE",
                      "integer_model": s["integer"], "generation": "deterministic Python (seed 2027); no solver called"})
    dump_jsonl("injection_specifications.jsonl", specs)
    fams = collections.Counter((s["category"], s["nominal_family"]) for s in specs)
    mism = sum(c["realised_family"] != s["nominal_family"] for s in specs for c in s["changes"] if "realised_family" in c)
    dump("injection_generation_log.json", {"stage": "perturbation values", "n_specs": len(specs), "families": {f"{a}|{b}": v for (a, b), v in sorted(fams.items())},
                                           "realised_family_mismatches": mism, "family_ranges": FAMILIES,
                                           "text_realisation": "pending (CLAUDE_CODE_MANUAL, injected_answers_manual.json)"})
    print(len(specs), dict(fams), "family mismatches", mism)


if __name__ == "__main__":
    main()

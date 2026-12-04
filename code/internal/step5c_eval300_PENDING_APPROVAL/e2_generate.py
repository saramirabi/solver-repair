#!/usr/bin/env python3
"""A-E300 stage 2 — perturbation values, deterministic text realisation, verification (Task 1 s3 checks V1-V11) and
hash freeze. GENERATOR SIDE. No solver is run on any modified model; no consequence is computed; no policy is run.

Values: the frozen Task 1 arithmetic (s2_perturb.perturb, copied verbatim except for the seeded hash), seed 20270301.
Family: uniform among SMALL/MODERATE/LARGE via SHA-256(seed|problem) (perturbation_protocol.md).
Text realisation (amendment A2): deterministic minimal edit — the number inside the stated span is replaced by the new
value (currency sign, percent sign, scale word and thousands separators kept); objective-sense sites swap every sense
phrase to its opposite. Replacement rule on verification failure: next alternative eligible site of the same category in
the same problem (seeded order); otherwise the case is excluded and reported (no outcome information is involved).
Run: python3 -I -B e2_generate.py [--freeze]
"""

from __future__ import annotations

import collections
import hashlib
import json
import re
import sys
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
T1 = HERE.parent / "step5c_task1_controlled_injection_100"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(T1))
from lib_c import DET, HEDGE, LinearModel, ML, agent_facing, convert, gold_context, lib6, parse_number, set_token  # noqa: E402
import s2_perturb as S2  # noqa: E402  (frozen Task 1 helpers: FAMILIES, SCALE, COUNT_NOUN, decimals, fmt, realised_family)
from sealed_loader import load_evaluation_turns  # noqa: E402

SEED = "20270301"
EO = HERE / "evaluator_only"
SENSE_SWAP = [(r"\bminimi([sz])(e|es|ed|ing)\b", r"maximi\1\2"), (r"\bmaximi([sz])(e|es|ed|ing)\b", r"minimi\1\2"),
              (r"\bminimum\b", "maximum"), (r"\bmaximum\b", "minimum"), (r"\bthe most\b", "the least"), (r"\bthe least\b", "the most"),
              (r"\bas much as possible\b", "as little as possible"), (r"\bas little as possible\b", "as much as possible"),
              (r"\bas many as possible\b", "as few as possible"), (r"\bas few as possible\b", "as many as possible"),
              (r"\bhighest\b", "lowest"), (r"\blowest\b", "highest")]


def hk(*p):
    return hashlib.sha256("|".join(["step5c-eval300", SEED, *map(str, p)]).encode()).hexdigest()


def hu(*p):
    return int(hk(*p)[:12], 16) / float(16 ** 12)


def perturb(v: Fraction, fam: str, key, integer_only: bool, d0: int, percent: bool, hu=hu):
    """VERBATIM copy of Task 1 s2_perturb.perturb with the seeded uniform passed in (equivalence tested)."""
    lo, hi = S2.FAMILIES[fam]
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


def realise_number(span, new_mantissa, d):
    m = re.search(r"\d[\d,]*(?:\.\d+)?", span)
    num = S2.fmt(new_mantissa, d)
    if "," in m.group(0) and "." not in num and abs(new_mantissa) >= 1000:
        num = f"{int(num):,}"
    elif "," in m.group(0) and "." in num and abs(new_mantissa) >= 1000:
        a, b = num.split(".")
        num = f"{int(a):,}.{b}"
    return span[:m.start()] + num + span[m.end():]


def qvals(text):
    return sorted(q.value for q in ML.extract_quantities(text))


def verify(ctx, spec, orig, inj, gp, site_occ_ids):
    occ = {o.occ_id: o for o in ctx["occ"]}
    ch = {"V1_parameter_exists": all(c["occ_id"] in occ for c in spec["changes"]),
          "V2_occurrence_matches_selection": sorted(c["occ_id"] for c in spec["changes"]) == sorted(site_occ_ids)}
    if spec["category"] == "OBJECTIVE_SENSE":
        new = spec["changes"][0]["new_sense"]
        ch["V3_value_differs"] = new != ctx["gold_sense"]
        ch["V4_answer_expresses_new_value"] = ML.stated_sense(inj) == new and ML.stated_sense(orig) == ctx["gold_sense"]
        ch["V7_no_other_numeric_change"] = qvals(inj) == qvals(orig)
    else:
        ch["V3_value_differs"] = all(Fraction(c["new_stated_value"]) != Fraction(c["stated_value"]) for c in spec["changes"])
        ov, iv = collections.Counter(qvals(orig)), collections.Counter(qvals(inj))
        for c in spec["changes"]:
            ov[Fraction(c["stated_value"])] -= 1
            ov[Fraction(c["new_stated_value"])] += 1
        ch["V4_answer_expresses_new_value"] = all(iv[Fraction(c["new_stated_value"])] >= 1 for c in spec["changes"])
        ch["V7_no_other_numeric_change"] = +ov == +iv
    other = collections.Counter(qvals(orig))
    for c in spec["changes"]:
        if "stated_value" in c:
            other[Fraction(c["stated_value"])] -= 1
    ch["V5_no_self_contradiction"] = all(collections.Counter(qvals(inj))[Fraction(c["stated_value"])] <= other[Fraction(c["stated_value"])]
                                         for c in spec["changes"] if "stated_value" in c)
    strip = lambda x: re.sub(r"\$?-?\d(?:[\d,]*\d)?(\.\d+)?%?", "#", x)  # noqa: E731
    sn = lambda x: re.sub(r"\b(minimi[sz]e|maximi[sz]e|the most|the least|as much|as little|as many|as few|minimi[sz](?:es|ed|ing)|maximi[sz](?:es|ed|ing)|minimum|maximum|highest|lowest)\b", "S", x, flags=re.I)  # noqa: E731
    ch["V8_units_and_wording_unchanged"] = sn(strip(inj)) == sn(strip(orig))
    rec = ctx["rec"]
    for c in spec["changes"]:
        rec = set_token(rec, occ[c["occ_id"]], c["new_ir_raw"])
    conv2 = convert(rec, gp["split"], gp["line"], ctx["hash"])
    if conv2.status == "ok":
        m2 = LinearModel.from_conversion(conv2)
        diff = sum(a != b for a, b in zip(m2.c, ctx["model"].c)) + sum(a != b for r1, r2 in zip(m2.A, ctx["model"].A) for a, b in zip(r1, r2)) \
            + sum(a != b for a, b in zip(m2.row_lb + m2.row_ub, ctx["model"].row_lb + ctx["model"].row_ub)) \
            + sum(a != b for a, b in zip(m2.lb + m2.ub, ctx["model"].lb + ctx["model"].ub)) + (m2.sense != ctx["model"].sense)
        ch["V9_corrupted_model_constructible"] = m2.n == ctx["model"].n and len(m2.A) == len(ctx["model"].A) and diff >= 1
    else:
        ch["V9_corrupted_model_constructible"] = False
    ch["V10_no_hidden_labels"] = not DET.detect_in_answer(inj) and "error" not in inj.lower() and "(" not in inj.replace(orig, "")
    ch["V11_no_hedge_introduced"] = bool(HEDGE.search(inj)) == bool(HEDGE.search(orig))
    return ch


def build_spec(s, site, ctx, t, fam):
    occ = {o.occ_id: o for o in ctx["occ"]}
    pid = s["problem_id"]
    changes = []
    if s["category"] == "OBJECTIVE_SENSE":
        g = ctx["gold_sense"]
        new = "maximize" if g == "minimize" else "minimize"
        changes.append({"occ_id": "OBJ.direction", "gold_raw": occ["OBJ.direction"].raw, "gold_sense": g, "new_ir_raw": new, "new_sense": new, "answer_span": None})
        inj = t["answer"]
        # simultaneous swap so that a phrase is not swapped back
        combined = re.compile("|".join(f"({p})" for p, _ in SENSE_SWAP), re.I)

        def sub(m):
            txt = m.group(0)
            for p, r in SENSE_SWAP:
                if re.fullmatch(p, txt, re.I):
                    out = re.sub(p, r, txt, flags=re.I)
                    return out[0].upper() + out[1:] if txt[0].isupper() else out
            return txt
        inj = combined.sub(sub, inj)
        return {"changes": changes}, inj
    qs = {q.raw: q for q in ML.extract_quantities(t["answer"])}
    inj = t["answer"]
    edits = []
    for i, (oid, span) in enumerate(zip(site["occ_ids"], site["raw_spans"])):
        o, q = occ[oid], qs[span]
        rule = site["normalisation"][i] if isinstance(site["normalisation"], list) else site["normalisation"]
        stated, percent = q.value, q.percent
        after = t["answer"][t["answer"].index(span) + len(span):][:40]
        integer_only = stated.denominator == 1 and (o.kind in ("variable_lower_bound", "variable_upper_bound", "sum_rhs") or bool(S2.COUNT_NOUN.match(after)))
        num_part = span.replace("$", "").replace(",", "").replace("%", "").split()[0].lstrip("-")
        d0 = S2.decimals(num_part)
        scale = S2.SCALE.get(q.scale_word, 1)
        nm, d, rel, how = perturb(stated / scale, fam, (pid, oid), integer_only, d0, percent)
        nv = nm * scale
        ir_val = nv / 10 ** 6 if "absolute->millions" in rule else nv
        gold_raw = str(o.raw)
        ir_raw = (S2.fmt(ir_val, d + (6 if "millions" in rule else 0)) + "%") if gold_raw.strip().endswith("%") else S2.fmt(ir_val, d + (6 if "millions" in rule else 0))
        ctxname = "ratio_limit" if o.kind == "ratio_limit" else ("coeff" if "coefficient" in o.kind else "limit")
        parsed = parse_number(ir_raw, context=ctxname)
        expect = float(nv / 100) if percent else float(ir_val)
        if abs(parsed - expect) > 1e-9 * max(1, abs(expect)) or (gold_raw.strip().endswith("%") and not percent):
            return None, f"converter/representation mismatch at {oid}"
        edits.append((t["answer"].index(span), span, realise_number(span, nm, d)))
        changes.append({"occ_id": oid, "occ_kind": o.kind, "gold_raw": o.raw, "gold_value": o.value, "answer_span": span, "stated_value": str(stated),
                        "new_stated_value": str(nv), "integer_only": integer_only, "new_ir_raw": ir_raw, "converter_parsed_new": parsed,
                        "relative_change": float((nv - stated) / stated), "nominal_draw": rel, "realised_family": S2.realised_family(float((nv - stated) / stated)),
                        "rounding": how, "normalisation": rule})
    for pos, span, new in sorted(edits, reverse=True):
        inj = inj[:pos] + new + inj[pos + len(span):]
    return {"changes": changes}, inj


def main():
    sel = [json.loads(l) for l in (EO / "selected_300.jsonl").read_text().splitlines() if l.strip()]
    inv = {c["conversation_id"]: c for c in lib6.inventory()["conversations"]}
    specs, inj_rows, clean_rows, ver, excluded = [], [], [], [], []
    reserve = [json.loads(l) for l in (EO / "reserve_300.jsonl").read_text().splitlines() if l.strip()]
    queue, used = list(sel), {s["problem_id"] for s in sel}
    replaced_by = {}
    while queue:
        s = queue.pop(0)
        pid, cid = s["problem_id"], s["conversation_id"]
        ctx = gold_context(s["gold_problem"])
        turns, _ = load_evaluation_turns(inv[cid], "A-E300 perturbation and realisation")
        fam = "NOT_APPLICABLE_SENSE" if s["category"] == "OBJECTIVE_SENSE" else ["SMALL", "MODERATE", "LARGE"][int(hk("family", pid), 16) % 3]
        done, attempts = None, []
        for site in [s["site"]] + s["alternative_sites_same_category"]:
            t = next(x for x in turns if x["k"] == site["k"])
            sp, inj = build_spec(s, site, ctx, t, fam)
            if sp is None:
                attempts.append({"site_k": site["k"], "failure": inj})
                continue
            spec = {"intervention_id": "CE-" + hk("iv", pid)[:8], "conversation_id": cid, "problem_id": pid, "source": s["source"],
                    "category": s["category"], "site_client_turn": site["k"], "nominal_family": fam, "changes": sp["changes"],
                    "protocol_scope": "EXTENSION_REQUIRED_MULTI_PARAMETER (outside primary v1.2)" if s["category"] == "MULTI_PARAMETER" else "V1.2_SINGLE_CHANGE",
                    "integer_model": s["integer"], "generation": "deterministic Python (seed 20270301); realisation A2; no solver on modified models"}
            ch = verify(ctx, spec, t["answer"], inj, s["gold_problem"], site["occ_ids"])
            if all(ch.values()):
                done = (spec, site, t, inj, ch)
                break
            attempts.append({"site_k": site["k"], "failed_checks": [k for k, v in ch.items() if not v]})
        if done is None:
            excluded.append({"problem_id": pid, "category": s["category"], "attempts": attempts})
            nxt = next((r for r in sorted(reserve, key=lambda r: r["reserve_rank"]) if r["category"] == s["category"] and r["problem_id"] not in used), None)
            if nxt is not None:                         # outcome-blind top-up from the seeded reserve of the same category
                used.add(nxt["problem_id"])
                replaced_by[pid] = nxt["problem_id"]
                queue.append(nxt)
            continue
        spec, site, t, inj, ch = done
        spec["replacement_attempts"] = len(attempts)
        specs.append(spec)
        ver.append({"intervention_id": spec["intervention_id"], "problem_id": pid, "checks": ch, "valid": True, "replacement_attempts": len(attempts),
                    "semantic_check": {"provenance": "DETERMINISTIC_REALISATION_A2", "note": "minimal deterministic edit; not human-reviewed"}})
        prefix = [{"client_turn": x["k"], "agent": x["question"], "user": agent_facing(x["answer"])} for x in turns if x["k"] < t["k"]]
        base = {"conversation_id": cid, "problem_id": pid, "source": s["source"], "site_client_turn": t["k"], "dialogue_prefix": prefix,
                "question": t["question"], "n_later_turns_excluded": sum(1 for x in turns if x["k"] > t["k"])}
        inj_rows.append({**base, "condition_id": spec["intervention_id"] + ":INJ", "condition": "INJECTED", "answer": inj})
        clean_rows.append({**base, "condition_id": spec["intervention_id"] + ":CLEAN", "condition": "CLEAN", "answer": t["answer"]})
    w = lambda p, rows: p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))  # noqa: E731
    w(EO / "injection_specifications_300.jsonl", specs)
    w(EO / "injection_verification_300.jsonl", ver)
    w(HERE / "injected_conversations.jsonl", inj_rows)
    w(HERE / "clean_control_conversations.jsonl", clean_rows)
    log = {"n_selected": len(sel), "n_generated": len(specs), "n_excluded_after_replacement": len(excluded), "excluded": excluded,
           "topped_up_from_reserve": replaced_by,
           "replacements_used": sum(s["replacement_attempts"] > 0 for s in specs),
           "families": dict(collections.Counter(f"{s['category']}|{s['nominal_family']}" for s in specs)),
           "realised_family_mismatches": sum(c["realised_family"] != s["nominal_family"] for s in specs for c in s["changes"] if "realised_family" in c),
           "final_category_counts": dict(collections.Counter(s["category"] for s in specs))}
    (EO / "injection_generation_log_300.json").write_text(json.dumps(log, indent=1) + "\n")
    print(json.dumps({k: v for k, v in log.items() if k != "excluded"} | {"excluded_by_category": dict(collections.Counter(e["category"] for e in excluded))}, indent=0))
    if "--freeze" in sys.argv:
        files = ["injected_conversations.jsonl", "clean_control_conversations.jsonl", "selection_manifest_300.json", "A-E300_approval.json",
                 "evaluator_only/selected_300.jsonl", "evaluator_only/reserve_300.jsonl", "evaluator_only/selection_eligibility_audit_300.json", "evaluator_only/injection_specifications_300.jsonl",
                 "evaluator_only/injection_verification_300.jsonl", "evaluator_only/injection_generation_log_300.json"]
        code = ["sealed_loader.py", "e1_select.py", "e2_generate.py", "../step5c_task1_controlled_injection_100/lib_c.py",
                "../step5c_task1_controlled_injection_100/s1_select.py", "../step5c_task1_controlled_injection_100/s2_perturb.py"]
        sha = lambda p: hashlib.sha256((HERE / p).read_bytes()).hexdigest()  # noqa: E731
        import datetime
        (HERE / "injection_dataset_freeze_manifest_300.json").write_text(json.dumps({
            "frozen_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "stage": "after selection + perturbation + realisation + verification; BEFORE any upstream subagent stage, policy run or consequence labelling",
            "approval": "A-E300", "files": {f: sha(f) for f in files}, "code": {f: sha(f) for f in code},
            "n_problems": len(specs), "n_conditions": 2 * len(specs)}, indent=1) + "\n")
        print("FROZEN")


if __name__ == "__main__":
    main()

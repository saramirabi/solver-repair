"""Phase 2 (offline part): construct a precision- and roundness-matched numeric injection for every numeric single-error site of the frozen Study 1 evaluation,
recompute the consequence label with the existing evaluator, and report retention. No LLM call. Read-only on every frozen artifact; outputs are new files here.
Matching rule (per site; the frozen site, parameter, magnitude band and direction of change are kept):
  target  t = v (1 + nominal_draw)                     the frozen draw of the original injection
  keep       the original injected value if it already has the same roundness category and the same number of decimals as the clean value
  otherwise  among values w != v with w > 0, the same number of decimals as v, the same roundness category as v, (integer if the site is integer-only,)
             and |w - v| / v inside the frozen magnitude band on the same side as the original change, choose the one closest to t (ties: smaller |w|)
  UNMATCHED  if no such value exists (reported, never forced).
Roundness as in the paper: one significant digit, or two ending in 0 or 5. Sites whose stated token is normalised (percent, 'million') are not attempted.
The LLM judge and the rule policies were NOT run on the changed sites (see README.md)."""
import csv, json, sys, collections, time
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from multiprocessing import Pool
ROOT = Path("."); I = ROOT / "internal"; OUT = Path(__file__).resolve().parent / "results"; OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(I / "step5c_task1_controlled_injection_100")); from lib_c import EvalConfig, LinearModel, convert, evaluate, gold_context, set_token   # noqa: E402
BANDS = {"SMALL": (0.01, 0.05), "MODERATE": (0.10, 0.25), "LARGE": (0.50, 1.00)}
def sigdigits(x):
    s = str(x).replace(",", "").replace("$", "").rstrip("%").lstrip("-")
    if "." in s: return len(s.replace(".", "").lstrip("0"))
    return len(s.rstrip("0").lstrip("0")) or 1
def roundness(tok):
    s = str(tok).replace(",", "").replace("$", "").rstrip("%"); d = sigdigits(tok); digits = s.replace(".", "").lstrip("0").rstrip("0") if "." not in s else s.replace(".", "").strip("0")
    return "ROUND" if d <= 1 or (d == 2 and digits[-1:] in ("5", "0")) else "NONROUND"
def decimals(raw): s = str(raw).replace(",", ""); return len(s.split(".")[1]) if "." in s else 0
def fmt(w, d): return str(int(w)) if d == 0 else f"{w:.{d}f}"
def candidates(v, d, band, sign, integer_only):
    lo, hi = BANDS[band]; step = Decimal(1).scaleb(-d); v = Decimal(str(v)); a, b = (v * Decimal(str(1 + lo)), v * Decimal(str(1 + hi))) if sign > 0 else (v * Decimal(str(1 - hi)), v * Decimal(str(1 - lo)))
    if sign < 0 and band == "LARGE": a = max(a, v * Decimal("0.1"))                       # the frozen injector caps large decreases at -90%
    k0 = int((a / step).to_integral_value(rounding="ROUND_CEILING")); k1 = int((b / step).to_integral_value(rounding="ROUND_FLOOR"))
    if k1 - k0 > 200000: return None
    return [k * step for k in range(k0, k1 + 1) if k * step > 0 and k * step != v and (not integer_only or (k * step) == (k * step).to_integral_value())]
def label_of(cls): return "REQUIRED" if cls.startswith(("CONSEQUENTIAL", "NO_DECISION")) else "NOT_REQUIRED" if cls == "HARMLESS" else "EXCLUDED_OR_UNRESOLVED"
def one(job):
    pid, gp, occ_id, new_raw = job
    try:
        ctx = gold_context(gp); occ = [o for o in ctx["occ"] if o.occ_id == occ_id]
        if len(occ) != 1: return pid, "OCCURRENCE_NOT_FOUND", None
        conv = convert(set_token(ctx["rec"], occ[0], new_raw), gp["split"], gp["line"], ctx["hash"])
        if conv.status != "ok": return pid, f"CONVERSION_{conv.status}", None
        r = evaluate(ctx["model"], LinearModel.from_conversion(conv), EvalConfig()); return pid, r.get("consequence_class", "UNDETERMINED"), r.get("mode_used")
    except Exception as e: return pid, f"ERROR {repr(e)[:80]}", None  # noqa: BLE001
if __name__ == "__main__":
    E3 = I / "step5c_eval300_PENDING_APPROVAL" / "evaluator_only"; sp = {json.loads(l)["problem_id"]: json.loads(l) for l in open(E3 / "injection_specifications_300.jsonl")}; sel = {json.loads(l)["problem_id"]: json.loads(l) for l in open(E3 / "selected_300.jsonl")}
    T = [r for r in csv.DictReader(open(ROOT / "experiments" / "claude_error_analysis" / "per_error_table.csv")) if r["numeric"] == "True"]; rows = []; jobs = []
    for r in T:
        d = sp[r["problem_id"]]; ch = d["changes"][0]; v = ch["gold_raw"]; w0 = ch["new_ir_raw"]; band = d["nominal_family"]; sign = 1 if float(ch["nominal_draw"]) > 0 else -1
        row = dict(problem_id=r["problem_id"], category=r["category"], band=band, direction="UP" if sign > 0 else "DOWN", integer_only=ch["integer_only"], clean=v, original_injected=w0, clean_round=roundness(v), original_round=roundness(w0), clean_decimals=decimals(v), original_decimals=decimals(w0),
                   original_label=r["required"], original_class=r["v12_class"], judge_wrong=r["claude_wrong"], judge_clean=r["claude_clean"])
        row["original_precision_matched"] = row["clean_decimals"] == row["original_decimals"]; row["original_roundness_matched"] = row["clean_round"] == row["original_round"]
        try: Decimal(str(v)); Decimal(str(w0)); plain = True
        except Exception: plain = False  # noqa: BLE001
        if not plain: row.update(status="NOT_ATTEMPTED (token is not a plain decimal)", matched=None)
        elif ch["normalisation"] != "identity": row.update(status="NOT_ATTEMPTED (normalised token)", matched=None)
        elif row["original_precision_matched"] and row["original_roundness_matched"]: row.update(status="UNCHANGED (original already matched)", matched=w0)
        else:
            cs = candidates(v, row["clean_decimals"], band, sign, ch["integer_only"]); t = Decimal(str(float(v) * (1 + float(ch["nominal_draw"]))))
            ok = [c for c in (cs or []) if roundness(fmt(c, row["clean_decimals"])) == row["clean_round"]]
            if not ok: row.update(status="UNMATCHED (no value with the clean value's roundness and precision inside the band)", matched=None)
            else: c = min(ok, key=lambda c: (abs(c - t), c)); row.update(status="REPLACED", matched=fmt(c, row["clean_decimals"]))
        if row["matched"] is not None: row["matched_rel_change"] = float(Fraction(row["matched"]) / Fraction(v) - 1)
        if row["status"] == "REPLACED": jobs.append((r["problem_id"], sel[r["problem_id"]]["gold_problem"], ch["occ_id"], row["matched"]))
        rows.append(row)
    t0 = time.time()
    with Pool(6) as p: res = {pid: (cls, mode) for pid, cls, mode in p.map(one, jobs)}
    for row in rows:
        if row["status"] == "REPLACED": row["matched_class"], row["matched_mode"] = res[row["problem_id"]]; row["matched_label"] = label_of(row["matched_class"])
        elif row["status"].startswith("UNCHANGED"): row["matched_class"] = row["original_class"]; row["matched_label"] = row["original_label"]
    (OUT / "matched_injections.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    st = collections.Counter(r["status"].split(" (")[0] for r in rows); rep = [r for r in rows if r["status"] == "REPLACED"]; keep = [r for r in rows if r["matched"] is not None]
    S = dict(n_numeric_sites=len(rows), status=dict(st), original_roundness_matched=sum(r["original_roundness_matched"] for r in rows), original_precision_matched=sum(r["original_precision_matched"] for r in rows), original_both=sum(r["original_roundness_matched"] and r["original_precision_matched"] for r in rows),
             benchmark_size=len(keep), clean_round_share_original=sum(r["clean_round"] == "ROUND" for r in rows) / len(rows), injected_round_share_original=sum(r["original_round"] == "ROUND" for r in rows) / len(rows), injected_round_share_matched=sum(roundness(r["matched"]) == "ROUND" for r in keep) / len(keep), clean_round_share_matched_sites=sum(r["clean_round"] == "ROUND" for r in keep) / len(keep),
             label_original_on_kept=dict(collections.Counter(r["original_label"] for r in keep)), label_matched_on_kept=dict(collections.Counter(r["matched_label"] for r in keep)), label_transitions_replaced=dict(collections.Counter(f"{r['original_label']} -> {r['matched_label']}" for r in rep)),
             class_matched_replaced=dict(collections.Counter(r["matched_class"] for r in rep)), unmatched_by_band=dict(collections.Counter(r["band"] for r in rows if r["status"].startswith("UNMATCHED"))), unmatched_by_category=dict(collections.Counter(r["category"] for r in rows if r["status"].startswith("UNMATCHED"))),
             judge_predictions_reusable=sum(r["status"].startswith("UNCHANGED") for r in rows), judge_calls_needed_for_changed_sites=len(rep), judge_on_unchanged=dict(n=sum(r["status"].startswith("UNCHANGED") for r in rows), consequential=sum(r["status"].startswith("UNCHANGED") and r["original_label"] == "REQUIRED" for r in rows),
                  recall=sum(r["status"].startswith("UNCHANGED") and r["original_label"] == "REQUIRED" and r["judge_wrong"] == "CLARIFY" for r in rows), clean_clarified=sum(r["status"].startswith("UNCHANGED") and r["judge_clean"] == "CLARIFY" for r in rows)),
             judge_original_on_replaced=dict(n=len(rep), consequential=sum(r["original_label"] == "REQUIRED" for r in rep), recall=sum(r["original_label"] == "REQUIRED" and r["judge_wrong"] == "CLARIFY" for r in rep), clean_clarified=sum(r["judge_clean"] == "CLARIFY" for r in rep)),
             mean_abs_rel_change=dict(original=float(sum(abs(float(Fraction(r["original_injected"]) / Fraction(r["clean"]) - 1)) for r in rep) / max(1, len(rep))), matched=float(sum(abs(r["matched_rel_change"]) for r in rep) / max(1, len(rep)))), seconds=round(time.time() - t0))
    (OUT / "matched_benchmark_stats.json").write_text(json.dumps(S, indent=1)); print(json.dumps(S, indent=1))

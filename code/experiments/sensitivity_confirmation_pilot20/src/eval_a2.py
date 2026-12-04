"""EVALUATION SIDE — design A2: consistent-user completion of the wrong conversation.

Live input (wrong version) = every Agent/Client message of the original conversation, generator roles REMOVED, with:
  1. the site answer replaced by the frozen wrong answer;
  2. every LATER mention of the corrupted parameter's clean value rewritten to the injected value (rule R1-R5).
Live input (clean version) = every Agent/Client message, generator roles removed, no rewriting.

Rule (fixed before any A2 extraction):
  R0  Generator roles ("Summary", "Missing Information", anything not Agent/Client) are dropped from both versions:
      they are produced by the dataset pipeline and can quote the original problem statement.
  R1  Candidates: number tokens in Agent/Client messages after the site whose value equals the clean value, in the same
      format class as the site token (percent stays percent, currency stays currency; plain numbers also match).
  R2  Anchors: content words within 6 tokens of the number in the clean site answer, plus the tokens of the gold
      occurrence's term name. A candidate is SAME_PARAM if its own 6-token window shares >= 1 anchor, and no other gold
      occurrence with the same value shares more anchors (then OTHER_PARAM). No shared anchor -> AMBIGUOUS.
  R3  SAME_PARAM tokens are rewritten to the injected value, keeping the token's own prefix/suffix and comma style.
  R4  A case with any AMBIGUOUS candidate is EXCLUDED from the A2 primary analysis (reported, never silently dropped).
  R5  Residual check: after rewriting, no SAME_PARAM context may still contain the clean value.
"""

from __future__ import annotations

import json
import re

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent))
from pilot_common import EVAL_ONLY, PILOT, frozen_records, hkey, load_full_turns
from lib_c import agent_facing, gold_context

LIVE_IN_A2 = PILOT / "live_input_A2"
TOK = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?")
WORD = re.compile(r"[a-z]+")
STOP = {"the", "a", "an", "of", "and", "or", "to", "is", "are", "we", "i", "per", "each", "for", "in", "on", "at", "it", "that", "this",
        "be", "can", "have", "has", "with", "by", "our", "my", "you", "your", "about", "only", "than", "more", "most", "least",
        "maximum", "minimum", "total", "units", "unit", "available", "need", "needs", "there", "also", "s"}


def _val(tok):
    s = tok.replace("$", "").replace(",", "")
    pct = s.endswith("%")
    try:
        return float(s.rstrip("%")), pct, tok.startswith("$")
    except ValueError:
        return None, pct, False


def _words(text):
    return [w for w in WORD.findall(text.lower())]


def _window(text, start, end, n=6):
    left = _words(text[:start])[-n:]
    right = _words(text[end:])[:n]
    return {w[:-1] if w.endswith("s") and len(w) > 3 else w for w in left + right} - STOP


def _fmt(template_tok, new_value_str):
    """Render the injected number in the style of the token being replaced."""
    v = new_value_str.replace(",", "").replace("$", "").rstrip("%")
    if "," in template_tok and "." not in v and len(v.split(".")[0]) > 3:
        v = f"{int(float(v)):,}"
    return ("$" if template_tok.startswith("$") else "") + v + ("%" if template_tok.endswith("%") else "")


def site_tokens(clean_answer, wrong_answer):
    """The (clean token, wrong token) pair that differs between the two frozen answers."""
    a, b = TOK.findall(clean_answer), TOK.findall(wrong_answer)
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    if len(a) != len(b) or len(diff) != 1:
        return None
    return diff[0]


def rewrite_case(case, clean_answer, wrong_answer, msgs, site):
    ctx = gold_context(case["gold_problem"])
    occ = {o.occ_id: o for o in ctx["occ"]}
    pair = site_tokens(clean_answer, wrong_answer)
    if pair is None:
        return None, {"status": "EXCLUDED", "reason": "cannot isolate the changed token in the site answer"}
    ctok, wtok = pair
    cval, cpct, _ = _val(ctok)
    m = next(mm for mm in TOK.finditer(clean_answer) if mm.group() == ctok)
    anchors = _window(clean_answer, m.start(), m.end())
    term = getattr(occ[case["occ_id"]], "term_name", None)
    if term:
        anchors |= {w[:-1] if w.endswith("s") and len(w) > 3 else w for w in _words(term)} - STOP
    rivals = {o.occ_id: ({w for w in _words(getattr(o, "term_name", "") or "")} - STOP)
              for o in ctx["occ"] if o.occ_id != case["occ_id"] and o.value is not None and abs(float(o.value) - cval) < 1e-9}
    out, log, n_same, n_amb, n_other = [], [], 0, 0, 0
    for i, mmsg in enumerate(msgs):
        text = mmsg["text"]
        if i <= site:
            out.append(mmsg)
            continue
        pieces, last = [], 0
        for t in TOK.finditer(text):
            v, pct, _ = _val(t.group())
            if v is None or abs(v - cval) > 1e-9 or (cpct and not pct):
                continue
            win = _window(text, t.start(), t.end())
            hit = len(win & anchors)
            best_rival = max((len(win & r) for r in rivals.values()), default=0)
            if hit and hit >= best_rival and not (best_rival and best_rival == hit):
                cls = "SAME_PARAM"
            elif best_rival > hit:
                cls = "OTHER_PARAM"
            else:
                cls = "AMBIGUOUS"
            rec = {"msg": i, "speaker": mmsg["speaker"], "token": t.group(), "class": cls, "anchors_hit": sorted(win & anchors),
                   "context": text[max(0, t.start() - 80): t.end() + 50]}
            if cls == "SAME_PARAM":
                new = _fmt(t.group(), wtok)
                pieces.append(text[last:t.start()] + new)
                last = t.end()
                rec["rewritten_to"] = new
                n_same += 1
            elif cls == "AMBIGUOUS":
                n_amb += 1
            else:
                n_other += 1
            log.append(rec)
        pieces.append(text[last:])
        out.append(mmsg | {"text": "".join(pieces)})
    status = "EXCLUDED" if n_amb else "INCLUDED"
    # R5 residual check
    residual = [r for r in log if r["class"] == "SAME_PARAM" and ctok in out[r["msg"]]["text"][max(0, 0):] and
                re.search(re.escape(ctok) + r"(?![\d.])", " ".join(_words(out[r["msg"]]["text"])))]
    return out, {"status": status, "reason": f"{n_amb} ambiguous candidate(s)" if n_amb else None, "site_tokens": [ctok, wtok],
                 "anchors": sorted(anchors), "rewritten": n_same, "ambiguous": n_amb, "other_param": n_other, "candidates": log,
                 "residual_violations": len(residual)}


def build_a2_inputs(write=False):
    labels, specs, sel, claude, inj, clean = frozen_records()
    priv = json.loads((EVAL_ONLY / "private_case_metadata.json").read_text())
    report, idx = {}, {}
    if write:
        LIVE_IN_A2.mkdir(exist_ok=True)
    for c in priv:
        raw = load_full_turns(c["conversation_id"], f"pilot20 A2 input build {c['case_id']}")
        keep = [m for m in raw if m["speaker"] in ("agent", "user")]
        msgs = [{"speaker": m["speaker"], "text": agent_facing(m["text"]) if m["speaker"] == "user" else m["text"]} for m in keep]
        users = [i for i, m in enumerate(msgs) if m["speaker"] == "user"]
        site = users[c["site_client_turn"] - 1]
        ca = clean[c["intervention_id"] + ":CLEAN"]["answer"]
        wa = inj[c["intervention_id"] + ":INJ"]["answer"]
        clean_msgs = [m | ({"text": ca} if i == site else {}) for i, m in enumerate(msgs)]
        wrong_base = [m | ({"text": wa} if i == site else {}) for i, m in enumerate(msgs)]
        wrong_msgs, rep = rewrite_case(c, ca, wa, wrong_base, site)
        rep |= {"n_messages": len(msgs), "site_msg": site, "dropped_generator_messages": len(raw) - len(keep)}
        report[c["case_id"]] = rep
        if write and wrong_msgs is not None:
            for version, mm in (("wrong", wrong_msgs), ("clean", clean_msgs)):
                iid = "M" + hkey("pilot20-A2-salt", c["case_id"], version)[:12]
                (LIVE_IN_A2 / f"{iid}.json").write_text(json.dumps(
                    {"input_id": iid, "design": "A2", "messages": [{"id": i, "speaker": m["speaker"], "text": m["text"]} for i, m in enumerate(mm)]}, indent=1))
                idx[f"{c['case_id']}:{version}"] = {"input_id": iid, "site_msg": site, "a2_status": rep["status"]}
    (EVAL_ONLY / "a2_rewrite_audit.json").write_text(json.dumps(report, indent=1))
    if write:
        (EVAL_ONLY / "live_input_index_A2.json").write_text(json.dumps(idx, indent=1))
    return report


if __name__ == "__main__":
    import sys
    rep = build_a2_inputs(write="--write" in sys.argv)
    for k, r in rep.items():
        print(k, r["status"], "rewritten", r.get("rewritten"), "ambiguous", r.get("ambiguous"), "other", r.get("other_param"),
              "dropped_gen", r.get("dropped_generator_messages"), "residual", r.get("residual_violations"), r.get("reason") or "")

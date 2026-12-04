"""Statement-text rules (Amendment 2). EVALUATION SIDE: reads problem statements; never prints them."""
import re
from decimal import Decimal
from fractions import Fraction

NUM = re.compile(r"(?<![\w.])\$?\d[\d,]*(?:\.\d+)?\s?%?(?![\w])")
DIR = re.compile(r"\b(maximi[sz]e[sd]?|minimi[sz]e[sd]?)\b", re.I)


def norm(t):
    return t.replace("$", "").replace(",", "").replace(" ", "").rstrip("%")


def tokens(doc):
    return [(m.start(), m.end(), m.group()) for m in NUM.finditer(doc)]


def unique_token(doc, raw):
    hits = [t for t in tokens(doc) if norm(t[2]) == norm(str(raw))]
    return hits[0] if len(hits) == 1 else None


def has_direction_word(doc):
    return bool(DIR.search(doc))


def model_value(raw):
    s = str(raw).replace(",", "").replace("$", "").strip()
    pct = s.endswith("%")
    v = Fraction(s.rstrip("%"))
    return v / 100 if pct else v


def text_value(tok):
    s = tok.replace("$", "").replace(",", "").replace(" ", "")
    neg = s.startswith("-")
    pct = s.rstrip().endswith("%")
    v = Fraction(s.lstrip("-").rstrip("%"))
    v = v / 100 if pct else v
    return -v if neg else v


def fmt_decimal(d):
    s = format(d.normalize(), "f")
    return s.rstrip("0").rstrip(".") if "." in s else s


def with_commas(num_str):
    ip, _, fp = num_str.partition(".")
    return f"{int(ip):,}" + (("." + fp) if fp else "")


def render_token(old_tok, new_raw, family):
    """Text of the replacement token, keeping the old token's $, %, comma and decimal style."""
    prefix = "$" if old_tok.startswith("$") else ""
    pct = old_tok.rstrip().endswith("%")
    commas = "," in old_tok
    if family == "SIGN":
        return "-" + old_tok
    num = str(new_raw).replace(",", "").rstrip("%").lstrip("$")
    if pct and family == "UNIT_SCALE":                  # model value is a plain number; as % it is x100
        num = fmt_decimal(Decimal(num) * 100)
    if commas and "-" not in num:
        num = with_commas(num)
    return prefix + num + ("%" if pct else "")


def apply_edits(doc, edits):
    """edits: list of dicts {family, kind, old_raw, new_raw, other_raw?}. Returns new doc and per-edit checks, or raises ValueError."""
    spans = []
    for e in edits:
        if e["kind"] == "objective_sense":
            continue
        t = unique_token(doc, e["old_raw"])
        if t is None:
            raise ValueError("token not unique or missing")
        spans.append((t, e))
    if any(e["kind"] == "objective_sense" for e in edits):
        mp = {"maximize": "minimize", "maximise": "minimise", "minimize": "maximize", "minimise": "maximise",
              "maximizes": "minimizes", "maximises": "minimises", "minimizes": "maximizes", "minimises": "maximises",
              "maximized": "minimized", "maximised": "minimised", "minimized": "maximized", "minimised": "maximised"}

        def repl(m):
            w = m.group()
            out = mp.get(w.lower(), w)
            return out.capitalize() if w[0].isupper() else out
        return DIR.sub(repl, doc), [{"kind": "objective_sense", "ok": True}]
    spans.sort(key=lambda x: -x[0][0])
    checks, new = [], doc
    for (s, e_, tok), e in spans:
        txt = render_token(tok, e["new_raw"], e["family"])
        ok = text_value(txt) == (-model_value(tok) if e["family"] == "SIGN" else
                                 (model_value(e["new_raw"]) if not (e["family"] == "UNIT_SCALE" and tok.rstrip().endswith("%")) else Fraction(str(e["new_raw"]).replace(",", ""))))
        checks.append({"old": tok, "new_len": len(txt), "value_matches_model": bool(ok)})
        new = new[:s] + txt + new[e_:]
    return new, checks

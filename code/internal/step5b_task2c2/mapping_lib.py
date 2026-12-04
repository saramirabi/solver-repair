"""Step 5B Task 2C-2 — deterministic helpers for answer-to-Gold-IR mapping (read-only).

Everything here is mechanical: Gold IR occurrence indexing, quantity extraction from answers,
unit normalisation with explicit evidence, and candidate matching. Semantic adjudication
(which interpretation is meant) is NOT done here; it lives in the explicit, human-reviewable
analyst decision file (adjudication_decisions.json) and is validated against this index.

No LLM, RoBERTa or classifier is used. The Step 4 converter is imported read-only for its
number parser and name resolution, so gold values are exactly what the converter uses.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import zipfile
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

IJCAI = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(IJCAI / "internal" / "step4" / "src"))
from ir_to_milp import build_name_index, convert_record, parse_number, resolve_var  # noqa: E402
from domain_overrides import load_overrides  # noqa: E402

PILOT = [5, 33, 72, 282, 313, 377, 391, 616, 654, 43, 462, 251, 674]
EXPECTED_SHA = {
    "gemini_zip": "9a73e459e19458489580e368dac9ae2b182e5a96f5bd5ad61792dd802e4cd7c1",
    "gpt_zip": "b7e46b143fc8fed9c2c87aa06be961765c36e7696fc37279f391797a2f293c70",
    "gold_train": "120ff6881c723296c458ef34f3840b5f14d174c6c30dd7002711f59e7e262380",
}
DEFAULT_PATHS = {
    "gemini_zip": Path.home() / "Downloads" / "Gemini_Opt_Dialogues-main.zip",
    "gpt_zip": Path.home() / "Downloads" / "GPT_Dialogues-main.zip",
    "gold_train": IJCAI / "external" / "nl4opt-competition" / "generation_data" / "train.jsonl",
    "overrides": IJCAI / "internal" / "step4" / "config" / "domain_overrides.json",
    "turns_2c1": IJCAI / "internal" / "step5b_task2c1" / "candidate_answer_turns.jsonl",
}


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def frac(x: float) -> Fraction:
    return Fraction(repr(float(x))).limit_denominator(10**9)


# =========================================================================================
# Gold IR occurrence index
# =========================================================================================

@dataclass
class Occurrence:
    occ_id: str               # stable, e.g. "C3.terms.Waiters"
    path: str                 # JSON path inside the official record
    kind: str                 # objective_coefficient | objective_sense | constraint_coefficient |
                              # constraint_rhs | variable_upper_bound | variable_lower_bound | sum_rhs |
                              # ratio_limit | xby_multiplier | xy_relation | constraint_operator | variable_domain
    raw: Any                  # raw IR token
    value: Optional[float]    # converter-parsed value (None for non-numeric kinds)
    var: Optional[str] = None
    var_index: Optional[int] = None
    const_index: Optional[int] = None
    const_type: Optional[str] = None
    operator: Optional[str] = None
    term_name: Optional[str] = None
    param_group: Optional[str] = None   # same underlying parameter across occurrences (see group rule)


def load_gold_records(path: Path) -> Dict[int, Tuple[str, Dict[str, Any]]]:
    out = {}
    for i, line in enumerate(path.read_text().splitlines(), 1):
        (h, rec), = json.loads(line).items()
        out[i] = (h, rec)
    return out


def index_occurrences(rec: Dict[str, Any], integrality: List[int], integrality_source: str) -> List[Occurrence]:
    vars_list, name_to_idx = build_name_index(rec)
    occ: List[Occurrence] = []
    od = rec["obj_declaration"]
    occ.append(Occurrence("OBJ.direction", "obj_declaration.direction", "objective_sense", od.get("direction"), None,
                          term_name=od.get("name")))
    if od.get("type") == "objective":
        for t, raw in (od.get("terms") or {}).items():
            j = resolve_var(t, name_to_idx, vars_list)
            occ.append(Occurrence(f"OBJ.terms.{t}", f"obj_declaration.terms['{t}']", "objective_coefficient", raw,
                                  parse_number(raw, context="coeff"), vars_list[j], j, term_name=t))
    else:  # objvar: every coefficient is 1 by IR semantics; not elicited as a number
        for v in od.get("vars") or []:
            j = resolve_var(v, name_to_idx, vars_list)
            occ.append(Occurrence(f"OBJ.vars.{v}", f"obj_declaration.vars (objvar, implicit coefficient 1)",
                                  "objective_coefficient", "implicit 1 (objvar)", 1.0, vars_list[j], j, term_name=v))
    for ci, c in enumerate(rec.get("const_declarations") or []):
        ctype, op = c.get("type"), c.get("operator")
        base = f"const_declarations[{ci}]"
        occ.append(Occurrence(f"C{ci}.operator", f"{base}.operator", "constraint_operator", op, None,
                              const_index=ci, const_type=ctype, operator=op))
        if ctype == "linear":
            for t, raw in (c.get("terms") or {}).items():
                j = resolve_var(t, name_to_idx, vars_list)
                occ.append(Occurrence(f"C{ci}.terms.{t}", f"{base}.terms['{t}']", "constraint_coefficient", raw,
                                      parse_number(raw, context="coeff"), vars_list[j], j, ci, ctype, op, t))
            occ.append(Occurrence(f"C{ci}.limit", f"{base}.limit", "constraint_rhs", c.get("limit"),
                                  parse_number(c.get("limit"), context="limit"), const_index=ci, const_type=ctype, operator=op))
        elif ctype == "sum":
            occ.append(Occurrence(f"C{ci}.limit", f"{base}.limit", "sum_rhs", c.get("limit"),
                                  parse_number(c.get("limit"), context="limit"), const_index=ci, const_type=ctype, operator=op))
        elif ctype in ("lowerbound", "upperbound"):
            j = resolve_var(c["var"], name_to_idx, vars_list)
            occ.append(Occurrence(f"C{ci}.limit", f"{base}.limit",
                                  "variable_lower_bound" if ctype == "lowerbound" else "variable_upper_bound",
                                  c.get("limit"), parse_number(c.get("limit"), context="limit"), vars_list[j], j, ci, ctype, op))
        elif ctype == "ratio":
            j = resolve_var(c["var"], name_to_idx, vars_list)
            occ.append(Occurrence(f"C{ci}.limit", f"{base}.limit", "ratio_limit", c.get("limit"),
                                  parse_number(c.get("limit"), context="ratio_limit"), vars_list[j], j, ci, ctype, op))
        elif ctype == "xby":
            occ.append(Occurrence(f"C{ci}.param", f"{base}.param", "xby_multiplier", c.get("param"),
                                  parse_number(c.get("param"), context="xby_param"), const_index=ci, const_type=ctype, operator=op,
                                  term_name=f"{c.get('x_var')} vs {c.get('y_var')}"))
        elif ctype == "xy":
            occ.append(Occurrence(f"C{ci}.relation", f"{base} (x_var={c.get('x_var')}, y_var={c.get('y_var')})", "xy_relation",
                                  f"{c.get('x_var')} {op} {c.get('y_var')}", None, const_index=ci, const_type=ctype, operator=op))
    for j, v in enumerate(vars_list):
        occ.append(Occurrence(f"VAR.{v}.domain", f"converter integrality[{j}] ({integrality_source})", "variable_domain",
                              "integer" if integrality[j] else "continuous", None, v, j))
    _assign_groups(occ)
    return occ


def _assign_groups(occ: List[Occurrence]) -> None:
    """Group rule (deterministic): numeric occurrences with the SAME term name (case-insensitive) and the SAME raw
    value across the objective and constraints denote one underlying parameter (e.g. a wage rate used in the
    objective and in a payroll constraint). Everything else is its own group. Numerically equal values with
    different names or variables (e.g. '15' bound on two different variables) stay separate."""
    groups: Dict[Tuple[str, str], str] = {}
    for o in occ:
        if o.kind in ("objective_coefficient", "constraint_coefficient") and o.term_name and o.raw is not None:
            key = (o.term_name.lower(), str(o.raw))
            groups.setdefault(key, f"P[{o.term_name.lower()}={o.raw}]")
            o.param_group = groups[key]
        else:
            o.param_group = f"P[{o.occ_id}]"


def unit_evidence(document: str, occ: List[Occurrence]) -> Dict[str, Dict[str, str]]:
    """Explicit evidence that an IR number is stored in a scaled unit: the statement says 'N million' and the IR
    stores N. Returns {occ_id: {'unit': 'million', 'evidence': <statement span>}}."""
    out = {}
    for o in occ:
        if o.value is None or not isinstance(o.raw, str):
            continue
        raw = o.raw.replace(",", "")
        m = re.search(r"\b" + re.escape(raw) + r"\s+million\b", document.replace(",", ""), re.I)
        if m:
            out[o.occ_id] = {"unit": "million", "factor_to_absolute": "1e6", "evidence": m.group(0)}
    return out


# =========================================================================================
# Quantity extraction from answers
# =========================================================================================

SCALE = {"thousand": 10**3, "million": 10**6, "billion": 10**9, "trillion": 10**12}
QTY_RE = re.compile(r"(?P<neg>-)?\s?(?P<cur>\$)?\s?(?P<num>\d(?:[\d,]*\d)?(?:\.\d+)?)\s*(?P<pct>%|percent\b)?"
                    r"(?:\s*(?P<scale>thousand|million|billion|trillion)\b)?", re.I)
WORD_FRACTIONS = {"a third": Fraction(1, 3), "one third": Fraction(1, 3), "a half": Fraction(1, 2), "half": Fraction(1, 2),
                  "twice": Fraction(2), "double": Fraction(2), "a quarter": Fraction(1, 4)}
HEDGE_NEAR = re.compile(r"\b(about|around|roughly|approximately|maybe|perhaps|i think|or so)\b", re.I)


@dataclass
class Quantity:
    raw: str
    span: Tuple[int, int]
    value: Fraction            # as stated (absolute, with scale word applied, % kept as percent number)
    percent: bool = False
    currency: bool = False
    scale_word: Optional[str] = None
    hedged: bool = False


def extract_quantities(text: str) -> List[Quantity]:
    out = []
    body = re.sub(r"\(([^()]*)\)\s*$", "", text)  # drop trailing injection tag
    for m in QTY_RE.finditer(body):
        num = m.group("num").replace(",", "")
        v = Fraction(num)
        scale = (m.group("scale") or "").lower() or None
        if scale:
            v *= SCALE[scale]
        if m.group("neg"):
            v = -v
        lo = max(0, m.start() - 25)
        out.append(Quantity(m.group(0).strip(), (m.start(), m.end()), v, bool(m.group("pct")), bool(m.group("cur")),
                            scale, bool(HEDGE_NEAR.search(body[lo:m.start()]))))
    low = body.lower()
    for w, v in WORD_FRACTIONS.items():
        for mm in re.finditer(r"\b" + re.escape(w) + r"\b", low):
            if not any(q.span[0] <= mm.start() < q.span[1] for q in out):
                out.append(Quantity(w, (mm.start(), mm.end()), v))
    out.sort(key=lambda q: q.span)
    # drop 'half' inside 'a half' duplicates
    dedup = []
    for q in out:
        if dedup and q.span[0] < dedup[-1].span[1]:
            continue
        dedup.append(q)
    return dedup


def normalisations(q: Quantity, o: Occurrence, units: Dict[str, Dict[str, str]]) -> List[Tuple[Fraction, str]]:
    """Candidate normalised values of quantity q for comparison with occurrence o, each with its rule.
    Only normalisations with explicit evidence are produced."""
    cands = [(q.value, "identity")]
    if q.percent:
        cands = [(q.value / 100, "percent->fraction (converter parses 'N%' as N/100)")]
    u = units.get(o.occ_id)
    if u and u["unit"] == "million":
        cands.append((q.value / 10**6, f"absolute->millions (IR unit evidence: '{u['evidence']}')"))
    return cands


def match_quantity(q: Quantity, occ: List[Occurrence], units: Dict[str, Dict[str, str]]) -> List[Dict[str, Any]]:
    hits = []
    for o in occ:
        if o.value is None or o.raw == "implicit 1 (objvar)":
            continue
        for v, rule in normalisations(q, o, units):
            if v == frac(o.value):
                hits.append({"occ_id": o.occ_id, "kind": o.kind, "param_group": o.param_group, "rule": rule,
                             "normalised_value": str(v)})
    return hits


SENSE_MAX = re.compile(r"\b(maximi[sz]e|maximi[sz]ing|as (much|many)\b[^.?!]{0,60}\bas possible|the most)\b", re.I)
SENSE_MIN = re.compile(r"\b(minimi[sz]e|minimi[sz]ing|as (little|few|quickly|cheaply)\b[^.?!]{0,60}\bas possible|"
                       r"the least|the fewest|most cost-effective)\b", re.I)


def stated_sense(text: str) -> Optional[str]:
    a, b = bool(SENSE_MAX.search(text)), bool(SENSE_MIN.search(text))
    if a and not b:
        return "maximize"
    if b and not a:
        return "minimize"
    if a and b:
        return "BOTH"
    return None


def gold_sense(rec: Dict[str, Any]) -> str:
    d = str(rec["obj_declaration"].get("direction", "")).lower()
    return "maximize" if d.startswith("max") else "minimize"


# =========================================================================================
# Sources
# =========================================================================================

def verify_sources(paths: Dict[str, Path]) -> Dict[str, Any]:
    res = {}
    for k, exp in EXPECTED_SHA.items():
        got = sha256(paths[k])
        res[k] = {"path": str(paths[k]), "sha256": got, "expected": exp, "ok": got == exp}
    return res


def load_turns(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def source_answer_text(turn: Dict[str, Any], gem: zipfile.ZipFile, gpt: zipfile.ZipFile) -> Optional[str]:
    """Re-read the user answer from the canonical archive (integrity cross-check of the 2C-1 record)."""
    if turn["source"] == "gemini":
        did = turn["dialogue_id"].split(":")[1]
        msgs = json.loads(gem.read(f"Gemini_Opt_Dialogues-main/LP/train/dialogues/Conversation_ProblemStatement{did}.json"))
        m = msgs[turn["message_index"]]
        return m.get("Client")
    import importlib.util
    spec = importlib.util.spec_from_file_location("b2c1", IJCAI / "internal/step5b_task2c1/build_dialogue_inventory.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    did = turn["dialogue_id"].split(":")[1]
    parsed = mod.parse_gpt(gpt.read(f"GPT_Dialogues-main/Conversation_ProblemStatement{did}.txt").decode("utf-8"))
    return parsed["messages"][turn["message_index"]]["text"]


def problem_context(paths: Dict[str, Path]) -> Dict[int, Dict[str, Any]]:
    gold = load_gold_records(paths["gold_train"])
    ov = load_overrides(paths["overrides"])
    out = {}
    for ln in PILOT:
        h, rec = gold[ln]
        conv = convert_record(rec, split="train", line=ln, hash_id=h, domain_overrides=ov)
        src = "approved Task 6 override" if (conv.integrality_mode or "").startswith("override_") else "Step 4 inference"
        occ = index_occurrences(rec, conv.integrality, src)
        out[ln] = {"hash": h, "rec": rec, "occ": occ, "units": unit_evidence(rec["document"], occ),
                   "gold_sense": gold_sense(rec), "integrality_mode": conv.integrality_mode}
    return out

"""Step 5C Task 1 — shared helpers (controlled injection on 100 authorised DEVELOPMENT conversations).

Reuses, without modifying: Task 2C-6 authorised-only loader and detector v3, Task 2C-2 occurrence index and quantity
extractor, the Step 4 converter with approved domain overrides, and the Step 5B Task 2A consequence evaluator.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
IJCAI = HERE.parents[1]
sys.path.insert(0, str(IJCAI / "internal" / "step5b_task2c6"))
sys.path.insert(0, str(IJCAI / "internal" / "step5b" / "src"))
import lib6  # noqa: E402
import injection_detector_v3 as DET  # noqa: E402

lib5, lib4, CM, ML = lib6.lib5, lib6.lib4, lib6.CM, lib6.ML
from ir_to_milp import convert_record, parse_number  # noqa: E402
from domain_overrides import load_overrides  # noqa: E402
from consequence import EvalConfig, LinearModel, NumericBackend, evaluate  # noqa: E402

SEED = "2027"
SITE_KINDS = {"objective_coefficient": "OBJECTIVE_COEFFICIENT", "constraint_coefficient": "CONSTRAINT_COEFFICIENT",
              "constraint_rhs": "RHS_RESOURCE_LIMIT", "sum_rhs": "RHS_RESOURCE_LIMIT", "ratio_limit": "RHS_RESOURCE_LIMIT",
              "variable_lower_bound": "VARIABLE_BOUND", "variable_upper_bound": "VARIABLE_BOUND"}
CATEGORIES = ["OBJECTIVE_COEFFICIENT", "CONSTRAINT_COEFFICIENT", "RHS_RESOURCE_LIMIT", "VARIABLE_BOUND", "OBJECTIVE_SENSE",
              "MULTI_PARAMETER"]
TARGETS = {"OBJECTIVE_COEFFICIENT": 25, "CONSTRAINT_COEFFICIENT": 20, "RHS_RESOURCE_LIMIT": 25, "VARIABLE_BOUND": 10,
           "OBJECTIVE_SENSE": 10, "MULTI_PARAMETER": 10}
REDISTRIBUTION_ORDER = ["RHS_RESOURCE_LIMIT", "OBJECTIVE_COEFFICIENT", "CONSTRAINT_COEFFICIENT", "VARIABLE_BOUND"]
HEDGE = re.compile(r"\b(about|around|roughly|approximately|maybe|perhaps|i think|or so|let's say|might|probably|guess)\b", re.I)


def sha(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def sha_file(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def hk(*p) -> str:
    return hashlib.sha256("|".join(["step5c-task1", SEED, *map(str, p)]).encode()).hexdigest()


def hu(*p) -> float:
    """Deterministic uniform [0,1) from the seeded hash."""
    return int(hk(*p)[:12], 16) / float(16 ** 12)


def dump(name, obj):
    (HERE / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n")


def dump_jsonl(name, rows):
    (HERE / name).write_text("".join(json.dumps(r, ensure_ascii=False, default=str) + "\n" for r in rows))


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


_GOLD = None
_OV = None


def gold_all():
    global _GOLD, _OV
    if _GOLD is None:
        _GOLD = CM.load_gold_all()
        _OV = load_overrides(CM.PATHS["overrides"])
    return _GOLD, _OV


def convert(rec, split, line, hash_id):
    _, ov = gold_all()
    return convert_record(rec, split=split, line=line, hash_id=hash_id, domain_overrides=ov)


def gold_context(gp):
    gold, ov = gold_all()
    h, rec = gold[(gp["split"], gp["line"])]
    conv = convert(rec, gp["split"], gp["line"], h)
    if conv.status != "ok":
        return None
    occ = ML.index_occurrences(rec, conv.integrality, "Step 4 / approved override")
    return {"hash": h, "rec": rec, "conv": conv, "occ": occ, "units": ML.unit_evidence(rec["document"], occ),
            "gold_sense": ML.gold_sense(rec), "model": LinearModel.from_conversion(conv)}


def set_token(rec, occ, new_raw):
    """Return a deep copy of the IR record with the token at occurrence `occ` replaced by `new_raw`."""
    r = copy.deepcopy(rec)
    oid = occ.occ_id
    if oid == "OBJ.direction":
        r["obj_declaration"]["direction"] = new_raw
    elif oid.startswith("OBJ.terms."):
        r["obj_declaration"]["terms"][occ.term_name] = new_raw
    elif re.match(r"C\d+\.terms\.", oid):
        r["const_declarations"][occ.const_index]["terms"][occ.term_name] = new_raw
    elif re.match(r"C\d+\.limit$", oid):
        r["const_declarations"][occ.const_index]["limit"] = new_raw
    else:
        raise ValueError(f"unsupported occurrence {oid}")
    return r


def agent_facing(text: str) -> str:
    """Remove generator annotations (detector v3) from any user turn shown to a policy."""
    return DET.strip_annotations(text, DET.detect_in_answer(text))

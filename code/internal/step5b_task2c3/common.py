"""Step 5B Task 2C-3 — shared, read-only helpers.

Reuses (imports, never modifies) the Task 2C-1 dialogue parsers and the Task 2C-2 Gold-IR occurrence
index / quantity extractor / unit-evidence matcher, and the Step 4 converter + approved overrides.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
IJCAI = HERE.parents[1]
sys.path.insert(0, str(IJCAI / "internal" / "step5b_task2c2"))   # mapping_lib (adds step4/src itself)

import mapping_lib as ML  # noqa: E402
from ir_to_milp import convert_record  # noqa: E402
from domain_overrides import load_overrides  # noqa: E402

_spec = importlib.util.spec_from_file_location("task2c1_builder", IJCAI / "internal/step5b_task2c1/build_dialogue_inventory.py")
C1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C1)

PATHS = {
    "gemini_zip": Path.home() / "Downloads" / "Gemini_Opt_Dialogues-main.zip",
    "gpt_zip": Path.home() / "Downloads" / "GPT_Dialogues-main.zip",
    "gold_dir": IJCAI / "external" / "nl4opt-competition" / "generation_data",
    "overrides": IJCAI / "internal" / "step4" / "config" / "domain_overrides.json",
    "step4_results": IJCAI / "internal" / "step4" / "results",
    "t2c1": IJCAI / "internal" / "step5b_task2c1",
    "t2c2": IJCAI / "internal" / "step5b_task2c2",
}
EXPECTED_SHA = {   # recorded in Task 2C-1 dialogue_inventory.json provenance
    "gemini_zip": "9a73e459e19458489580e368dac9ae2b182e5a96f5bd5ad61792dd802e4cd7c1",
    "gpt_zip": "b7e46b143fc8fed9c2c87aa06be961765c36e7696fc37279f391797a2f293c70",
    "gold_train": "120ff6881c723296c458ef34f3840b5f14d174c6c30dd7002711f59e7e262380",
    "gold_dev": "6538ce1fe76861f89879672a6c9a02c8f41156952256f3cfde82c2808ba320ee",
    "gold_test": "2a4a20a11935aacc99068ee4207d5265f15c0b387d4720c548c196d8ff2fcf5b",
}
PILOT = list(ML.PILOT)
SEED = "step5b-task2c3-v1"


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def hkey(*parts) -> str:
    return hashlib.sha256("|".join([SEED, *map(str, parts)]).encode()).hexdigest()


def verify_sources():
    files = {"gemini_zip": PATHS["gemini_zip"], "gpt_zip": PATHS["gpt_zip"],
             "gold_train": PATHS["gold_dir"] / "train.jsonl", "gold_dev": PATHS["gold_dir"] / "dev.jsonl",
             "gold_test": PATHS["gold_dir"] / "test.jsonl"}
    out = {}
    for k, p in files.items():
        got = sha256_file(p) if p.exists() else None
        out[k] = {"path": str(p), "sha256": got, "expected": EXPECTED_SHA[k], "ok": got == EXPECTED_SHA[k]}
    return out


def load_gold_all():
    out = {}
    for split in ("train", "dev", "test"):
        for i, line in enumerate((PATHS["gold_dir"] / f"{split}.jsonl").read_text().splitlines(), 1):
            (h, rec), = json.loads(line).items()
            out[(split, i)] = (h, rec)
    return out


def record_context(split, line, h, rec, overrides):
    """Gold-IR occurrence index for one official record (train uses approved overrides; dev/test have none)."""
    conv = convert_record(rec, split=split, line=line, hash_id=h, domain_overrides=overrides)
    if conv.status != "ok":
        return {"status": conv.status, "error": conv.error}
    src = "approved Task 6 override" if (conv.integrality_mode or "").startswith("override_") else "Step 4 inference"
    occ = ML.index_occurrences(rec, conv.integrality, src)
    nums = [abs(o.value) for o in occ if o.value is not None]
    return {"status": "ok", "occ": occ, "units": ML.unit_evidence(rec["document"], occ),
            "gold_sense": ML.gold_sense(rec), "integrality_mode": conv.integrality_mode,
            "model_type": "integer" if all(conv.integrality) else ("continuous" if not any(conv.integrality) else "mixed"),
            "max_abs_gold": max(nums) if nums else 1.0,
            "doc_numbers": C1.numbers(rec["document"]),
            "names": sorted({n for n in ([*rec.get("vars", [])] + [o.term_name for o in occ if o.term_name])
                             if n and len(n.strip(" .")) >= 3})}

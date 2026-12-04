"""Explicit, audited variable-domain (integrality) overrides for the Step 4 converter.

Step 5A Task 6. Overrides are keyed by (split, hash_id) — the stable NL4OPT record
hash — never by line number alone. The line number is stored for traceability
and cross-checked, not used as the key.

Design rules
  * No override file / empty mapping  -> converter behaviour is unchanged.
  * Every malformed entry raises DomainOverrideError at load time (no silent fallback).
  * A matched entry is cross-checked against the conversion it modifies
    (line, n_vars, var_names, original inferred integrality). Any mismatch raises.
  * Overrides change ONLY: integrality, integrality_mode, integrality_rationale, notes.
    c, A, cons_lb, cons_ub, bounds_lb, bounds_ub, sense are never touched.
  * Entries that match no record in a converted split raise (unknown override).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

SCHEMA_VERSION = "step5a-task6/v1"
VALID_SPLITS = ("train", "dev", "test")
VALID_DOMAINS = {"integer": 1, "continuous": 0}

_REQUIRED_ENTRY_FIELDS = {
    "split": str,
    "hash_id": str,
    "line": int,
    "var_names": list,
    "approved_domain": str,
    "approved_integrality": list,
    "original_inferred_integrality": list,
    "original_integrality_mode": str,
    "justification": dict,
    "source_audit": list,
    "approval": str,
}
_REQUIRED_JUSTIFICATION_FIELDS = {"summary": str, "evidence_quotes": list}
_REQUIRED_TOP_FIELDS = {"schema_version": str, "overrides": list}
_OPTIONAL_TOP_FIELDS = {"description", "approved_by_review"}

OverrideKey = Tuple[str, str]


class DomainOverrideError(ValueError):
    """Raised for any malformed, unknown, or inconsistent domain override."""


@dataclass(frozen=True)
class DomainOverride:
    split: str
    hash_id: str
    line: int
    var_names: Tuple[str, ...]
    approved_domain: str
    approved_integrality: Tuple[int, ...]
    original_inferred_integrality: Tuple[int, ...]
    original_integrality_mode: str
    justification_summary: str
    source_audit: Tuple[str, ...]

    @property
    def key(self) -> OverrideKey:
        return (self.split, self.hash_id)


# ---------------------------------------------------------------------------
# Loading / validation
# ---------------------------------------------------------------------------

def _check_type(obj: Mapping[str, Any], field: str, typ: type, where: str) -> Any:
    if field not in obj:
        raise DomainOverrideError(f"{where}: missing required field {field!r}")
    val = obj[field]
    # bool is a subclass of int — reject it explicitly for int fields
    if typ is int and isinstance(val, bool):
        raise DomainOverrideError(f"{where}: field {field!r} must be int, got bool")
    if not isinstance(val, typ):
        raise DomainOverrideError(
            f"{where}: field {field!r} must be {typ.__name__}, got {type(val).__name__}"
        )
    return val


def _check_01_vector(vec: Sequence[Any], field: str, where: str) -> Tuple[int, ...]:
    if len(vec) == 0:
        raise DomainOverrideError(f"{where}: {field!r} must be non-empty")
    out = []
    for i, v in enumerate(vec):
        if isinstance(v, bool) or not isinstance(v, int) or v not in (0, 1):
            raise DomainOverrideError(f"{where}: {field}[{i}]={v!r} must be integer 0 or 1")
        out.append(v)
    return tuple(out)


def parse_override_entry(entry: Any, idx: int) -> DomainOverride:
    where = f"override[{idx}]"
    if not isinstance(entry, dict):
        raise DomainOverrideError(f"{where}: entry must be an object, got {type(entry).__name__}")
    unknown = set(entry) - set(_REQUIRED_ENTRY_FIELDS)
    if unknown:
        raise DomainOverrideError(f"{where}: unknown field(s) {sorted(unknown)}")
    for f, t in _REQUIRED_ENTRY_FIELDS.items():
        _check_type(entry, f, t, where)

    split = entry["split"]
    if split not in VALID_SPLITS:
        raise DomainOverrideError(f"{where}: split {split!r} not in {VALID_SPLITS}")
    hash_id = entry["hash_id"].strip()
    if not hash_id or hash_id != entry["hash_id"]:
        raise DomainOverrideError(f"{where}: hash_id must be a non-empty string without whitespace")
    try:
        int(hash_id)
    except ValueError:
        raise DomainOverrideError(f"{where}: hash_id {hash_id!r} is not an NL4OPT integer hash")
    if entry["line"] < 1:
        raise DomainOverrideError(f"{where}: line must be >= 1")

    var_names = entry["var_names"]
    if not var_names or not all(isinstance(v, str) and v for v in var_names):
        raise DomainOverrideError(f"{where}: var_names must be a non-empty list of strings")

    domain = entry["approved_domain"]
    if domain not in VALID_DOMAINS:
        raise DomainOverrideError(f"{where}: approved_domain {domain!r} not in {sorted(VALID_DOMAINS)}")
    approved = _check_01_vector(entry["approved_integrality"], "approved_integrality", where)
    original = _check_01_vector(
        entry["original_inferred_integrality"], "original_inferred_integrality", where
    )
    n = len(var_names)
    if len(approved) != n or len(original) != n:
        raise DomainOverrideError(
            f"{where}: integrality vectors must have length len(var_names)={n} "
            f"(approved={len(approved)}, original={len(original)})"
        )
    if any(v != VALID_DOMAINS[domain] for v in approved):
        raise DomainOverrideError(
            f"{where}: approved_integrality {list(approved)} inconsistent with approved_domain {domain!r}"
        )
    if entry["original_integrality_mode"] not in VALID_DOMAINS:
        raise DomainOverrideError(f"{where}: original_integrality_mode invalid")
    if approved == original:
        raise DomainOverrideError(f"{where}: override is a no-op (approved == original inferred)")

    just = entry["justification"]
    for f, t in _REQUIRED_JUSTIFICATION_FIELDS.items():
        _check_type(just, f, t, f"{where}.justification")
    if not just["summary"].strip() or not just["evidence_quotes"]:
        raise DomainOverrideError(f"{where}: justification summary and evidence_quotes must be non-empty")
    if not entry["source_audit"] or not entry["approval"].strip():
        raise DomainOverrideError(f"{where}: source_audit and approval must be non-empty")

    return DomainOverride(
        split=split,
        hash_id=hash_id,
        line=entry["line"],
        var_names=tuple(var_names),
        approved_domain=domain,
        approved_integrality=approved,
        original_inferred_integrality=original,
        original_integrality_mode=entry["original_integrality_mode"],
        justification_summary=just["summary"],
        source_audit=tuple(entry["source_audit"]),
    )


def parse_overrides(doc: Any) -> Dict[OverrideKey, DomainOverride]:
    if not isinstance(doc, dict):
        raise DomainOverrideError("override config must be a JSON object")
    for f, t in _REQUIRED_TOP_FIELDS.items():
        _check_type(doc, f, t, "config")
    unknown = set(doc) - set(_REQUIRED_TOP_FIELDS) - _OPTIONAL_TOP_FIELDS
    if unknown:
        raise DomainOverrideError(f"config: unknown top-level field(s) {sorted(unknown)}")
    if doc["schema_version"] != SCHEMA_VERSION:
        raise DomainOverrideError(
            f"config: schema_version {doc['schema_version']!r} != {SCHEMA_VERSION!r}"
        )
    out: Dict[OverrideKey, DomainOverride] = {}
    seen_lines: Dict[Tuple[str, int], int] = {}
    for i, entry in enumerate(doc["overrides"]):
        ov = parse_override_entry(entry, i)
        if ov.key in out:
            raise DomainOverrideError(f"override[{i}]: duplicate key {ov.key}")
        lk = (ov.split, ov.line)
        if lk in seen_lines:
            raise DomainOverrideError(
                f"override[{i}]: duplicate line {lk} (also override[{seen_lines[lk]}])"
            )
        seen_lines[lk] = i
        out[ov.key] = ov
    return out


def load_overrides(path: Path | str) -> Dict[OverrideKey, DomainOverride]:
    p = Path(path)
    try:
        text = p.read_text()
    except OSError as e:
        raise DomainOverrideError(f"cannot read override config {p}: {e}") from e
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as e:
        raise DomainOverrideError(f"override config {p} is not valid JSON: {e}") from e
    return parse_overrides(doc)


# ---------------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------------

def apply_override(result: Any, overrides: Optional[Mapping[OverrideKey, DomainOverride]]) -> Any:
    """Return `result` unchanged if no override matches, else a NEW ConversionResult.

    Raises DomainOverrideError if a matching override is inconsistent with the conversion.
    """
    if not overrides:
        return result
    ov = overrides.get((result.split, str(result.hash_id)))
    if ov is None:
        return result

    where = f"override {ov.key} (line {ov.line})"
    if result.status != "ok":
        raise DomainOverrideError(f"{where}: target conversion status is {result.status!r}, not 'ok'")
    if result.line != ov.line:
        raise DomainOverrideError(f"{where}: line mismatch — conversion has line {result.line}")
    if result.n_vars != len(ov.approved_integrality):
        raise DomainOverrideError(
            f"{where}: n_vars mismatch — conversion has {result.n_vars}, override has "
            f"{len(ov.approved_integrality)}"
        )
    if tuple(result.var_names) != ov.var_names:
        raise DomainOverrideError(
            f"{where}: var_names mismatch — conversion {result.var_names}, override {list(ov.var_names)}"
        )
    if tuple(result.integrality or ()) != ov.original_inferred_integrality:
        raise DomainOverrideError(
            f"{where}: converter-inferred integrality {result.integrality} differs from recorded "
            f"original {list(ov.original_inferred_integrality)} (converter drift?)"
        )
    if result.integrality_mode != ov.original_integrality_mode:
        raise DomainOverrideError(
            f"{where}: converter mode {result.integrality_mode!r} differs from recorded "
            f"{ov.original_integrality_mode!r}"
        )

    rationale = (
        f"OVERRIDE {ov.approved_domain}: audited domain override "
        f"(was {result.integrality_mode}: {result.integrality_rationale}); "
        f"source={'; '.join(ov.source_audit)}"
    )
    return replace(
        result,
        integrality=list(ov.approved_integrality),
        integrality_mode=f"override_{ov.approved_domain}",
        integrality_rationale=rationale,
        notes=list(result.notes) + [rationale],
    )


def assert_all_matched(
    overrides: Mapping[OverrideKey, DomainOverride],
    split: str,
    seen_hashes: Iterable[str],
) -> None:
    """Raise if any override for `split` names a hash absent from the converted split."""
    seen = {str(h) for h in seen_hashes}
    missing = sorted(
        (ov.hash_id, ov.line) for ov in overrides.values() if ov.split == split and ov.hash_id not in seen
    )
    if missing:
        raise DomainOverrideError(
            f"unknown override(s) for split {split!r}: no record with hash/line {missing}"
        )


def overrides_for_split(
    overrides: Mapping[OverrideKey, DomainOverride], split: str
) -> List[DomainOverride]:
    return [ov for ov in overrides.values() if ov.split == split]

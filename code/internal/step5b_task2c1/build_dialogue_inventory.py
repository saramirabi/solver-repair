#!/usr/bin/env python3
"""Step 5B Task 2C-1 — dialogue inventory and alignment audit (read-only).

Reads the GPT and Gemini dialogue archives directly from their zip files (nothing extracted into
the project, nothing modified), the official NL4OPT generation_data, and optionally the local
Gemini git checkout (secondary cross-check). Writes only to --out.

All preliminary labels are DETERMINISTIC RULES documented below. No LLM, RoBERTa or other
classifier is used. Correctness is never inferred: it is taken only from existing annotations
(generator injection tags; Gemini LLM-validator verdicts), kept as separate sources.

  python3 -I internal/step5b_task2c1/build_dialogue_inventory.py \
      --gpt-zip ~/Downloads/GPT_Dialogues-main.zip \
      --gemini-zip ~/Downloads/Gemini_Opt_Dialogues-main.zip \
      --gold-dir external/nl4opt-competition/generation_data \
      --local-gemini-repo ~/Documents/Repos/Gemini_Opt_Dialogues \
      --out internal/step5b_task2c1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PILOT = [5, 33, 72, 282, 313, 377, 391, 616, 654, 43, 462, 251, 674]
INJECT_TYPES = ["INCOMPLETE", "NON-SEQUITUR", "CONFUSION", "EXAGGERATED", "TOO MUCH INFORMATION", "INCONSISTENT"]
CONTENT_MATCH_THRESHOLD = 0.6     # min content score for "dialogue appears to be about this problem"

# ------------------------------------------------------------------------------- rule lexicons
NUM_RE = re.compile(r"(?<![A-Za-z])[-+]?\$?\d[\d,]*(?:\.\d+)?%?")
NUM_WORDS = re.compile(r"\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
                       r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|"
                       r"ninety|hundred|thousand|million|billion|half|third|quarter|twice|double|triple|percent)\b", re.I)
# Objective-direction wording. Revision after run-3 manual review: paraphrases such as 'as much profit as
# possible' / 'the most muffins' state the objective sense without the word 'maximize'.
SENSE_RE = re.compile(r"\b(maximi[sz]e|minimi[sz]e|maximi[sz]ing|minimi[sz]ing)\b|"
                      r"\bas (much|many|little|few|quickly|cheaply|soon)\b[^.?!]{0,60}\bas possible\b|"
                      r"\bthe (most|least|fewest)\b", re.I)
CORRECTION_RE = re.compile(r"(you missed|you forgot|let me correct|correction|i meant|i misspoke|"
                           r"that'?s (almost|not quite|not) (right|correct)|to correct|i need to correct|"
                           r"sorry,? (i|that|my)|actually,? (it|that|the|i|we|my) )", re.I)
# Revision after run-4 manual review: 'about'/'around'/'roughly'/'approximately' count as hedges only when
# they qualify a number (the idiom "that's about it" made train#282 c6 falsely ambiguous).
HEDGE_RE = re.compile(r"\b(maybe|perhaps|not sure|i think|i guess|i believe|possibly|or so|give or take)\b|"
                      r"\b(about|around|roughly|approximately|somewhere around)\s+(?:\$\s?)?[\d(]", re.I)
TRAILING_PAREN = re.compile(r"\(([^()]*)\)\s*$")
# Revision after run-2 manual review: relational constraints can be stated without any number
# (e.g. GPT#5 'futures cannot exceed stocks'); they are model structure (xy / operator slots).
RELATION_RE = re.compile(r"\b(cannot exceed|can't exceed|can not exceed|must not exceed|should not exceed|not exceed|"
                         r"no more than|not more than|no less than|not less than|at most|at least|more than|less than|"
                         r"fewer than|greater than|larger than|smaller than|exceeds?|as much as|as many as)\b", re.I)


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def norm_ws(s: str) -> str:
    return " ".join(s.split())


def norm_num(tok: str) -> str:
    t = tok.replace(",", "").replace("$", "").lstrip("+")
    pct = t.endswith("%")
    t = t.rstrip("%")
    try:
        v = float(t)
        if v == v and abs(v) != float("inf"):          # absurd 'exaggerated' numbers can overflow
            t = str(int(v)) if v == int(v) else repr(v)
    except ValueError:
        pass
    return t + ("%" if pct else "")


def numbers(text: str) -> set:
    out = set()
    for m in NUM_RE.finditer(text):
        n = norm_num(m.group(0))
        out.add(n)
        out.add(n.rstrip("%"))
    return out


def inject_tag(text: str) -> Tuple[Optional[str], Optional[str]]:
    """(normalised type, raw) if the text ends with a recognised injected-noise parenthetical."""
    m = TRAILING_PAREN.search(text or "")
    if not m:
        return None, None
    raw = m.group(1).strip()
    head = re.split(r"[:\-–]\s", raw, maxsplit=1)[0].strip().upper().replace("NON SEQUITUR", "NON-SEQUITUR")
    head = head.replace("NON-SEQUITOR", "NON-SEQUITUR")
    for t in INJECT_TYPES:
        if head == t or head.startswith(t):
            return t, raw
    return None, raw


def strip_tag(text: str) -> str:
    t, raw = inject_tag(text)
    return TRAILING_PAREN.sub("", text).strip() if t else text.strip()


def validator_verdict(v: Optional[str]) -> Optional[str]:
    if not v:
        return None
    m = re.search(r"Output:\s*\**\s*(Incorrect|Correct)\b", v, re.I) or re.search(r"\b(Incorrect|Correct)\b", v)
    return m.group(1).capitalize() if m else "UNPARSED"


# ------------------------------------------------------------------------------- preliminary turn category
def categorise(answer: str, question: Optional[str], tag: Optional[str]) -> Tuple[str, str]:
    """Deterministic preliminary category + reason. NOT an error-detection prediction."""
    if not answer or not answer.strip():
        return "MISSING_OR_INCOMPLETE", "empty user answer"
    if question is None:
        return "MISSING_OR_INCOMPLETE", "no preceding system question"
    body = strip_tag(answer)
    m = CORRECTION_RE.search(body)
    if m:
        return "CORRECTION_OR_REPAIR", f"correction cue '{m.group(0).strip()}'"
    if tag in ("NON-SEQUITUR", "CONFUSION"):
        return "AMBIGUOUS_ANSWER", f"injected {tag} answer: reference to a model parameter is not reliable"
    has_num = bool(NUM_RE.search(body) or NUM_WORDS.search(body))
    has_sense = bool(SENSE_RE.search(body))
    has_rel = bool(RELATION_RE.search(body))
    if has_num or has_sense or has_rel:
        h = HEDGE_RE.search(body)
        if h and has_num:
            return "AMBIGUOUS_ANSWER", f"numeric content with hedge '{h.group(0)}' (value not stated exactly)"
        why = []
        if has_num:
            why.append("numeric content")
        if has_sense:
            why.append("objective-sense wording")
        if has_rel:
            why.append("relational-constraint wording")
        return "CANDIDATE_MODEL_ANSWER", " + ".join(why)
    return "NON_MODEL_ANSWER", "no numeric content and no objective-sense wording"


def correctness_status(tag: Optional[str], verdict: Optional[str], has_validator: bool) -> Tuple[str, str]:
    """Combine the two EXISTING annotation sources without inferring correctness."""
    if tag:
        if verdict == "Incorrect":
            return "INCORRECT_INJECTED_CONFIRMED_BY_VALIDATOR", "generator injection tag + LLM validator 'Incorrect'"
        if has_validator and verdict == "Correct":
            return "INCORRECT_INJECTED_VALIDATOR_DISAGREES", "generator injection tag but LLM validator 'Correct'"
        return "INCORRECT_INJECTED_ONLY", "generator injection tag; no per-turn validator verdict"
    if has_validator and verdict == "Correct":
        return "CORRECT_BY_VALIDATOR", "no injection tag; LLM validator 'Correct' (predicted, unverified)"
    if has_validator and verdict == "Incorrect":
        return "UNCERTAIN_VALIDATOR_ONLY_INCORRECT", "no injection tag but LLM validator 'Incorrect'"
    return "NO_USABLE_ANNOTATION", "no injection tag and no per-turn validator verdict"


# ------------------------------------------------------------------------------- loaders
def load_gold(gold_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    out = {}
    for split in ("train", "dev", "test"):
        rows = []
        for i, line in enumerate((gold_dir / f"{split}.jsonl").read_text().splitlines(), 1):
            (h, rec), = json.loads(line).items()
            rows.append({"split": split, "line": i, "hash": h, "document": rec["document"],
                         "vars": rec.get("vars", []), "nums": numbers(rec["document"])})
        out[split] = rows
    return out


def parse_gemini_json(raw: bytes) -> Tuple[Optional[list], str]:
    txt = raw.decode("utf-8")
    try:
        return json.loads(txt), "ok"
    except json.JSONDecodeError:
        pass
    try:
        obj, end = json.JSONDecoder().raw_decode(txt.lstrip())
        return obj, f"recovered_prefix (trailing {len(txt.lstrip()) - end} chars ignored)"
    except json.JSONDecodeError as e:
        return None, f"unparseable: {e}"


GPT_HDR = re.compile(r"^(Agent|Client|Noisy Client|Client \(Noisy\))\s*\(Turn\s*(\d+)\):\s*$")
GPT_INJ = re.compile(r"^Injected noisy answer at Turn\s*(\d+)\s*\|\s*Type:\s*(.+?)\s*$")


def parse_gpt(text: str) -> Dict[str, Any]:
    msgs, inject_meta, validations, cur = [], [], [], None
    in_val, val_buf = False, []
    for line in text.splitlines():
        s = line.strip()
        h = GPT_HDR.match(s)
        inj = GPT_INJ.match(s)
        if inj:
            inject_meta.append({"turn": int(inj.group(1)), "type": inj.group(2).strip().upper()})
            continue
        if s.startswith("VALIDATING"):
            in_val, val_buf = True, []
            continue
        if h:
            if in_val:
                validations.append("\n".join(val_buf).strip())
                in_val = False
            speaker = "Agent" if h.group(1) == "Agent" else "Client"
            cur = {"speaker": speaker, "turn": int(h.group(2)), "noisy_speaker": "Noisy" in h.group(1), "lines": []}
            msgs.append(cur)
            continue
        if in_val:
            val_buf.append(line)
            continue
        if cur is not None:
            cur["lines"].append(line)
    if in_val:
        validations.append("\n".join(val_buf).strip())
    for m in msgs:
        m["text"] = "\n".join(m.pop("lines")).strip()
    return {"messages": msgs, "inject_meta": inject_meta, "summary_validations": validations}


# ------------------------------------------------------------------------------- content alignment
def content_score(dialogue_text: str, doc: Dict[str, Any], _cache: Dict[str, Any] = {}) -> float:
    if _cache.get("text") is not dialogue_text:
        _cache.update(text=dialogue_text, dn=numbers(dialogue_text), low=dialogue_text.lower())
    dn, low = _cache["dn"], _cache["low"]
    nums = {n for n in doc["nums"] if not n.endswith("%")}
    num_part = (len(nums & dn) / len(nums)) if nums else None
    # Variable names: word-boundary match; names shorter than 3 characters (e.g. 'C', 'Y.') carry no
    # evidence and are ignored. (Revision after run 1: substring matching let single-letter names match
    # any text and produced a spurious tie for train#282 with the unrelated official test#35.)
    vs = [v.lower().strip(" .,;:") for v in doc["vars"] if v]
    vs = [v for v in vs if len(v) >= 3]
    var_part = (sum(1 for v in vs if re.search(r"\b" + re.escape(v) + r"\b", low)) / len(vs)) if vs else None
    parts = [p for p in (num_part, var_part) if p is not None]
    return sum(parts) / len(parts) if parts else 0.0


def rank_against(dialogue_text: str, all_docs: List[Dict[str, Any]]) -> List[Tuple[float, str, int]]:
    sc = [(content_score(dialogue_text, d), d["split"], d["line"]) for d in all_docs]
    sc.sort(key=lambda t: (-t[0], t[1], t[2]))
    return sc


# ------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpt-zip", required=True, type=Path)
    ap.add_argument("--gemini-zip", required=True, type=Path)
    ap.add_argument("--gold-dir", required=True, type=Path)
    ap.add_argument("--local-gemini-repo", type=Path, default=None)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    gpt_zip, gem_zip = a.gpt_zip.expanduser().resolve(), a.gemini_zip.expanduser().resolve()
    gold = load_gold(a.gold_dir)
    all_docs = gold["train"] + gold["dev"] + gold["test"]
    official = {r["line"]: r for r in gold["train"]}

    prov = {"gpt_zip": {"path": str(gpt_zip), "sha256": sha(gpt_zip.read_bytes())},
            "gemini_zip": {"path": str(gem_zip), "sha256": sha(gem_zip.read_bytes())},
            "gold": {s: sha((a.gold_dir / f"{s}.jsonl").read_bytes()) for s in ("train", "dev", "test")}}

    # ---- Gemini -----------------------------------------------------------------------------
    gz = zipfile.ZipFile(gem_zip)
    names = [i.filename for i in gz.infolist() if not i.is_dir()]
    gem: Dict[Tuple[str, str], Dict[str, Any]] = {}
    pat = re.compile(r"LP/(train|dev|test)/(dialogues|validation)/(?:Conversation|Validation)_ProblemStatement_?"
                     r"(?:(dev|test))?(\d+)(?:_(?:dev|test))?(?:_val)?\.json$")
    for n in names:
        m = pat.search(n)
        if not m:
            continue
        split, kind, _, num = m.group(1), m.group(2), m.group(3), m.group(4)
        raw = gz.read(n)
        obj, status = parse_gemini_json(raw)
        rec = gem.setdefault((split, num), {"split": split, "id": num})
        rec[kind] = {"path": n, "sha256": sha(raw), "parse": status, "obj": obj}
    pds_raw = gz.read("Gemini_Opt_Dialogues-main/LP/pds.txt").decode("utf-8")
    pds = {}
    for line in pds_raw.splitlines():
        mm = re.match(r"\s*Problem\s+(\d+)\s*=\s*(.*)$", line)
        if mm:
            pds[int(mm.group(1))] = mm.group(2).strip()

    def gem_messages(rec):
        d = rec.get("dialogues", {}).get("obj")
        return d if isinstance(d, list) else None

    gem_inv = {"train": Counter(), "dev": Counter(), "test": Counter()}
    gem_turns_per_dialogue = defaultdict(list)
    gem_tag_counts = Counter()
    gem_tags_per_dialogue = Counter()
    gem_verdicts = Counter()
    gem_noisy_type = Counter()
    gem_keys = Counter()
    dup_index = defaultdict(list)
    malformed = []
    for (split, num), rec in sorted(gem.items(), key=lambda kv: (kv[0][0], int(kv[0][1]))):
        inv = gem_inv[split]
        inv["dialogue_files"] += "dialogues" in rec
        inv["validation_files"] += "validation" in rec
        d = rec.get("dialogues")
        if d:
            dup_index[d["sha256"]].append(f"{split}:{num}")
            if d["parse"] != "ok":
                malformed.append({"split": split, "id": num, "file": d["path"], "parse": d["parse"]})
            msgs = gem_messages(rec)
            if msgs is not None:
                inv["parseable_dialogues"] += 1
                for msg in msgs:
                    for k in msg:
                        gem_keys[k] += 1
                clients = [list(m.values())[0] for m in msgs if "Client" in m]
                gem_turns_per_dialogue[split].append(len(clients))
                tags = [inject_tag(c)[0] for c in clients]
                ntag = sum(1 for t in tags if t)
                gem_tags_per_dialogue[(split, ntag)] += 1
                for t in tags:
                    if t:
                        gem_tag_counts[(split, t)] += 1
        v = rec.get("validation")
        if v:
            if v["parse"] != "ok":
                malformed.append({"split": split, "id": num, "file": v["path"], "parse": v["parse"]})
            for e in v["obj"] or []:
                if "validator" in e:
                    gem_verdicts[(split, validator_verdict(e["validator"]))] += 1
                if "noisy_type" in e:
                    mt = re.search(r"Noisy Answer Type:\s*\**\s*([A-Za-z \-]+)", e["noisy_type"] or "")
                    gem_noisy_type[(split, (mt.group(1).strip().upper() if mt else "UNPARSED"))] += 1
    duplicates = [ids for ids in dup_index.values() if len(ids) > 1]

    # ---- GPT --------------------------------------------------------------------------------
    pz = zipfile.ZipFile(gpt_zip)
    gpt = {}
    for i in pz.infolist():
        if i.is_dir():
            continue
        m = re.search(r"Conversation_ProblemStatement(\d+)\.txt$", i.filename)
        raw = pz.read(i.filename)
        if not m:
            continue
        p = parse_gpt(raw.decode("utf-8"))
        gpt[int(m.group(1))] = {"path": i.filename, "sha256": sha(raw), **p}
    gpt_turns = [sum(1 for x in g["messages"] if x["speaker"] == "Client") for g in gpt.values()]
    gpt_inject = Counter(mm["type"] for g in gpt.values() for mm in g["inject_meta"])
    gpt_no_meta = sorted(k for k, g in gpt.items() if not g["inject_meta"])
    gpt_noisy_speaker = sorted(k for k, g in gpt.items() if any(x["noisy_speaker"] for x in g["messages"]))

    def stats(xs):
        return {"n": len(xs), "min": min(xs), "median": statistics.median(xs), "max": max(xs)} if xs else {}

    inventory = {
        "provenance": prov,
        "gemini": {
            "source": "Gemini_Opt_Dialogues-main.zip (GitHub main snapshot; identical sha256 to the archive used in Steps 1-3)",
            "layout": "LP/{train,dev,test}/{dialogues,validation}/*.json; LP/pds.txt problem list; LP/DialogueGenerator.py; LP/AnswerValidation.py",
            "per_split": {s: dict(c) for s, c in gem_inv.items()},
            "dialogue_schema": "JSON list of single-key objects; keys observed: " + str(dict(gem_keys)),
            "validation_schema": "JSON list of single-key objects: question / answer / validator (free text 'Output: Correct|Incorrect' + explanation) / optional noisy_type ('Noisy Answer Type: ...')",
            "client_turns_per_dialogue": {s: stats(v) for s, v in gem_turns_per_dialogue.items()},
            "dialogues_by_number_of_injection_tags": {f"{s}:{k}": v for (s, k), v in sorted(gem_tags_per_dialogue.items())},
            "injection_tag_counts": {f"{s}:{t}": v for (s, t), v in sorted(gem_tag_counts.items())},
            "validator_verdict_counts": {f"{s}:{t}": v for (s, t), v in sorted(gem_verdicts.items(), key=lambda kv: (kv[0][0], str(kv[0][1])))},
            "validation_noisy_type_counts": {f"{s}:{t}": v for (s, t), v in sorted(gem_noisy_type.items())},
            "malformed_files": malformed,
            "byte_identical_dialogue_groups": duplicates,
            "id_alignment_note": "train N <-> official train N by generator order (pds.txt line N); dev/test have no bundled statements (see Steps 2-3)",
        },
        "gpt": {
            "source": "GPT_Dialogues-main.zip (GitHub main snapshot; identical sha256 to the archive used in Steps 1-3)",
            "files": len(gpt), "ids": sorted(gpt),
            "schema": "plain text; headers 'Agent (Turn k):' / 'Client (Turn k):' / 'Noisy Client (Turn k):' / 'Client (Noisy) (Turn k):'; optional 'Injected noisy answer at Turn t | Type: X'; 'VALIDATING' blocks with summary-level JSON (correct/missing/incorrect_information, is_valid)",
            "client_turns_per_dialogue": stats(gpt_turns),
            "injection_meta_type_counts": dict(gpt_inject),
            "files_without_injection_meta": gpt_no_meta,
            "files_with_noisy_speaker_label": gpt_noisy_speaker,
            "per_turn_validator": "none (validation is summary-level, not per answer)",
        },
        "annotation_provenance": {
            "gemini_injection_tag": "INJECTED by generator: random.choice of 6 types at a random question 1-10; type requested as trailing parenthetical; content is LLM-generated, not verified to change a parameter",
            "gemini_validator_verdict": "MODEL-PREDICTED by a second Gemini call (AnswerValidation.py); not ground truth",
            "gemini_noisy_type": "MODEL-PREDICTED, produced only when the validator says Incorrect; not ground truth",
            "gpt_injection_meta": "INJECTED (generator log line) where present; content LLM-generated",
            "gpt_summary_validation": "MODEL-PREDICTED summary-level judgement; not per-turn",
            "non_injected_answers": "LLM-generated from the problem statement; intended correct but NOT verified",
            "manually_verified_annotations": "none found",
            "reference_values": "no per-turn correct value is stored; the reference must come from the Gold IR (Task 2C-2)",
        },
    }

    # ---- local Gemini repo (secondary) ---------------------------------------------------------
    local = None
    if a.local_gemini_repo and a.local_gemini_repo.expanduser().exists():
        lr = a.local_gemini_repo.expanduser().resolve()
        local = {"path": str(lr), "pilot_dialogue_matches_zip": {}}
        for ln in PILOT:
            f = lr / "train" / f"Conversation_ProblemStatement{ln}.json"
            zrec = gem.get(("train", str(ln)), {}).get("dialogues")
            local["pilot_dialogue_matches_zip"][str(ln)] = (
                "absent" if not f.exists() else ("byte-identical" if sha(f.read_bytes()) == (zrec or {}).get("sha256")
                                                 else "differs"))

    # ---- corpus-wide search: which dialogues are about each pilot problem? ---------------------
    def dialogue_text_gem(rec):
        msgs = gem_messages(rec) or []
        return " ".join(list(m.values())[0] for m in msgs if "Client" in m or "Agent" in m)

    pilot_hits = defaultdict(list)
    for (split, num), rec in gem.items():
        if gem_messages(rec) is None:
            continue
        r = rank_against(dialogue_text_gem(rec), all_docs)
        best = r[0]
        if best[1] == "train" and best[2] in PILOT and best[0] >= CONTENT_MATCH_THRESHOLD:
            pilot_hits[best[2]].append({"source": "gemini", "split": split, "id": num, "score": round(best[0], 3)})
    for k, g in gpt.items():
        txt = " ".join(x["text"] for x in g["messages"])
        r = rank_against(txt, all_docs)
        best = r[0]
        if best[1] == "train" and best[2] in PILOT and best[0] >= CONTENT_MATCH_THRESHOLD:
            pilot_hits[best[2]].append({"source": "gpt", "split": "-", "id": str(k), "score": round(best[0], 3)})

    # ---- per-pilot alignment + turn audit -------------------------------------------------------
    alignment, turns = [], []
    for ln in PILOT:
        off = official[ln]
        entry = {"nl4opt_split": "train", "nl4opt_line": ln, "hash_id": off["hash"], "vars": off["vars"],
                 "pds_statement_exact_match": norm_ws(pds.get(ln, "")) == norm_ws(off["document"]),
                 "corpus_search_hits": pilot_hits.get(ln, []), "conversations": []}
        cands = []
        rec = gem.get(("train", str(ln)))
        if rec and rec.get("dialogues"):
            cands.append(("gemini", "train", str(ln), rec))
        if ln in gpt:
            cands.append(("gpt", "-", str(ln), gpt[ln]))
        for hit in entry["corpus_search_hits"]:
            key = (hit["source"], hit["split"], hit["id"])
            if key not in {(c[0], c[1], c[2]) for c in cands}:
                src = gem.get((hit["split"], hit["id"])) if hit["source"] == "gemini" else gpt.get(int(hit["id"]))
                cands.append((hit["source"], hit["split"], hit["id"], src))
        for source, split, did, src in cands:
            if source == "gemini":
                msgs = gem_messages(src)
                text = dialogue_text_gem(src) if msgs else ""
                id_rule = (split == "train" and did == str(ln))
            else:
                msgs = src["messages"]
                text = " ".join(x["text"] for x in msgs)
                id_rule = did == str(ln)
            ranks = rank_against(text, all_docs)
            own = next(s for s in ranks if s[1] == "train" and s[2] == ln)
            pos = ranks.index(own) + 1
            second = next((s for s in ranks if not (s[1] == "train" and s[2] == ln)), (0, "", 0))
            evidence = {"id_rule": ("generator order: Gemini train file N <- pds.txt Problem N" if source == "gemini"
                                    else "file Conversation_ProblemStatement{N}.txt for N=1..20 (Steps 2-3)") if id_rule else "none (content search hit only)",
                        "pds_statement_exact_match": entry["pds_statement_exact_match"] if source == "gemini" else None,
                        "content_score_vs_official": round(own[0], 3), "content_rank_among_1101_official_docs": pos,
                        "runner_up": {"split": second[1], "line": second[2], "score": round(second[0], 3)},
                        "margin": round(own[0] - second[0], 3)}
            ok = (id_rule and pos == 1 and own[0] >= CONTENT_MATCH_THRESHOLD and evidence["margin"] > 0
                  and (source == "gpt" or entry["pds_statement_exact_match"]))
            if source == "gemini" and src.get("dialogues", {}).get("parse") != "ok":
                ok = False
            status = "ALIGNED_VERIFIED" if ok else "ALIGNMENT_UNCERTAIN"
            conv = {"source": source, "split": split, "dialogue_id": did,
                    "file": src["dialogues"]["path"] if source == "gemini" else src["path"],
                    "sha256": src["dialogues"]["sha256"] if source == "gemini" else src["sha256"],
                    "alignment_status": status, "evidence": evidence}
            if source == "gemini" and local:
                conv["local_repo_copy"] = local["pilot_dialogue_matches_zip"].get(str(ln))
            # ---- turn audit (aligned conversations only) ------------------------------------
            qa = []
            if status == "ALIGNED_VERIFIED":
                if source == "gemini":
                    val = (src.get("validation") or {}).get("obj") or []
                    vtrip, cur = [], {}
                    for e in val:
                        k = next(iter(e))
                        if k == "question":
                            cur = {"question": e[k]}
                            vtrip.append(cur)
                        elif k in ("answer", "validator", "noisy_type") and cur is not None:
                            cur[k] = e[k]
                    prev_q, prev_pair, k_client = None, None, 0
                    for mi, m in enumerate(msgs):
                        key = next(iter(m))
                        txt = m[key]
                        if key == "Agent":
                            prev_q = (mi, txt)
                        elif key == "Client":
                            k_client += 1
                            tag, raw = inject_tag(txt)
                            vt = vtrip[k_client - 1] if k_client - 1 < len(vtrip) else None
                            paired = bool(vt and norm_ws(vt.get("answer", "")) == norm_ws(strip_tag(txt))
                                          and prev_q and norm_ws(vt.get("question", "")) == norm_ws(prev_q[1]))
                            verdict = validator_verdict(vt.get("validator")) if (vt and paired) else None
                            cat, why = categorise(txt, prev_q[1] if prev_q else None, tag)
                            cs, csw = correctness_status(tag, verdict, paired)
                            qa.append({
                                "turn_id": f"gemini:train:{did}:c{k_client}", "source": "gemini", "nl4opt_split": "train",
                                "nl4opt_line": ln, "hash_id": off["hash"], "dialogue_id": f"train:{did}",
                                "turn_index_client": k_client, "message_index": mi,
                                "question_message_index": prev_q[0] if prev_q else None,
                                "system_question": prev_q[1] if prev_q else None, "user_answer": txt,
                                "preceding_context": prev_pair,
                                "annotations": {"injection_tag": tag, "injection_tag_raw": raw,
                                                "validator_paired": paired, "validator_verdict": verdict,
                                                "validator_noisy_type": vt.get("noisy_type") if (vt and paired) else None},
                                "correctness_annotation_status": cs, "correctness_annotation_reason": csw,
                                "preliminary_category": cat, "category_reason": why})
                            prev_pair = {"question": prev_q[1] if prev_q else None, "answer": txt}
                else:
                    inj_turns = {mm["turn"]: mm["type"] for mm in src["inject_meta"]}
                    prev_q, prev_pair, k_client = None, None, 0
                    for mi, m in enumerate(msgs):
                        if m["speaker"] == "Agent":
                            prev_q = (mi, m["text"])
                            continue
                        k_client += 1
                        tag, raw = inject_tag(m["text"])
                        if not tag and m["turn"] in inj_turns:
                            tag, raw = inj_turns[m["turn"]], f"meta line: {inj_turns[m['turn']]}"
                        if not tag and m["noisy_speaker"]:
                            tag, raw = "UNSPECIFIED", "noisy speaker label without type"
                        cat, why = categorise(m["text"], prev_q[1] if prev_q else None, tag)
                        cs, csw = correctness_status(tag, None, False)
                        qa.append({
                            "turn_id": f"gpt:{did}:t{m['turn']}", "source": "gpt", "nl4opt_split": "train",
                            "nl4opt_line": ln, "hash_id": off["hash"], "dialogue_id": f"gpt:{did}",
                            "turn_index_client": k_client, "gpt_turn_label": m["turn"], "message_index": mi,
                            "question_message_index": prev_q[0] if prev_q else None,
                            "system_question": prev_q[1] if prev_q else None, "user_answer": m["text"],
                            "preceding_context": prev_pair,
                            "annotations": {"injection_tag": tag, "injection_tag_raw": raw,
                                            "noisy_speaker_label": m["noisy_speaker"],
                                            "summary_level_validation_blocks_in_dialogue": len(src["summary_validations"])},
                            "correctness_annotation_status": cs, "correctness_annotation_reason": csw,
                            "preliminary_category": cat, "category_reason": why})
                        prev_pair = {"question": prev_q[1] if prev_q else None, "answer": m["text"]}
            conv["n_client_turns"] = len(qa) if status == "ALIGNED_VERIFIED" else None
            conv["category_counts"] = dict(Counter(t["preliminary_category"] for t in qa))
            conv["correctness_counts"] = dict(Counter(t["correctness_annotation_status"] for t in qa))
            entry["conversations"].append(conv)
            turns.extend(qa)
        aligned = [c for c in entry["conversations"] if c["alignment_status"] == "ALIGNED_VERIFIED"]
        mine = [t for t in turns if t["nl4opt_line"] == ln]
        entry["summary"] = {
            "gemini_dialogues_aligned": sum(c["source"] == "gemini" for c in aligned),
            "gpt_dialogues_aligned": sum(c["source"] == "gpt" for c in aligned),
            "conversations_uncertain": sum(c["alignment_status"] != "ALIGNED_VERIFIED" for c in entry["conversations"]),
            "total_qa_turns": len(mine),
            "candidate_model_answers": sum(t["preliminary_category"] == "CANDIDATE_MODEL_ANSWER" for t in mine),
            "annotated_incorrect_answers": sum(t["correctness_annotation_status"].startswith("INCORRECT_") for t in mine),
            "annotated_incorrect_candidate_model_answers": sum(t["correctness_annotation_status"].startswith("INCORRECT_")
                                                                and t["preliminary_category"] == "CANDIDATE_MODEL_ANSWER" for t in mine),
            "alignment_status": ("ALIGNED_VERIFIED" if aligned and not any(c["alignment_status"] != "ALIGNED_VERIFIED"
                                                                          for c in entry["conversations"])
                                 else "ALIGNMENT_UNCERTAIN" if entry["conversations"] else "NO_DIALOGUE_FOUND"),
        }
        alignment.append(entry)

    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    inventory["local_gemini_repo"] = local
    inventory["rules"] = {
        "content_score": "mean of (fraction of official non-percent numbers found in dialogue text) and (fraction of official IR var names found, case-insensitive)",
        "content_match_threshold": CONTENT_MATCH_THRESHOLD,
        "aligned_verified_requires": ["generator/file ID rule", "Gemini: pds.txt Problem N == official train N document (whitespace-normalised)",
                                      "content rank 1 among 1101 official train/dev/test documents", "score >= threshold", "positive margin",
                                      "dialogue JSON parses without recovery"],
        "category_rules_in_order": ["empty answer or no preceding question -> MISSING_OR_INCOMPLETE",
                                    f"correction cue {CORRECTION_RE.pattern} -> CORRECTION_OR_REPAIR",
                                    "injection tag NON-SEQUITUR or CONFUSION -> AMBIGUOUS_ANSWER",
                                    f"numeric content with hedge {HEDGE_RE.pattern} -> AMBIGUOUS_ANSWER",
                                    f"numeric content, objective-sense wording, or relational-constraint wording {RELATION_RE.pattern} -> CANDIDATE_MODEL_ANSWER",
                                    "otherwise -> NON_MODEL_ANSWER"],
        "correctness_status": "from existing annotations only: injection tag (generator) x validator verdict (LLM); see correctness_status()",
    }
    (out / "dialogue_inventory.json").write_text(json.dumps(inventory, indent=1, default=str) + "\n")
    (out / "pilot_dialogue_alignment.json").write_text(json.dumps({"pilot_lines": PILOT, "problems": alignment}, indent=1) + "\n")
    with open(out / "candidate_answer_turns.jsonl", "w") as f:
        for t in turns:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    for e in alignment:
        s = e["summary"]
        print(f"{e['nl4opt_line']:>4} {e['hash_id']:>12} gem={s['gemini_dialogues_aligned']} gpt={s['gpt_dialogues_aligned']} "
              f"unc={s['conversations_uncertain']} qa={s['total_qa_turns']} cand={s['candidate_model_answers']} "
              f"inc={s['annotated_incorrect_answers']} inc&cand={s['annotated_incorrect_candidate_model_answers']} {s['alignment_status']} "
              f"hits={[(h['source'], h['split'], h['id'], h['score']) for h in e['corpus_search_hits']]}")
    print("turns written:", len(turns))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Validation v2 for matched clean baseline conversations (shared by all models). The PROTOCOL is unchanged; only the 'injected error reintroduced' logic is made parameter-aware:
an injected NUMBER that reappears is judged by CONTEXT against the ORIGINAL statement, so the same value legitimately appearing as a different parameter (e.g. a bookcase profit of $150 when the injected space was 150 sq ft)
is not a failure. Outcomes per occurrence: SAME_PARAMETER (FAIL), OTHER_PARAMETER (pass, noted), AMBIGUOUS (REVIEW). v1 (clean_pipeline.validate_clean) is preserved unchanged as the audit trail of the GPT run.
Freeze: spec text + this file are hashed in results/study2/validation_v2/validation_v2_freeze.json before any Gemini batch; the pipeline refuses to run if either hash differs."""
import hashlib, json, re, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean_matched as CM  # noqa: E402
G, NUM, DIRW, f_ = CM.G, CM.NUM, CM.DIRW, CM.f
FREEZE = HERE / "results" / "study2" / "validation_v2" / "validation_v2_freeze.json"; SPEC = HERE / "results" / "study2" / "validation_v2" / "validation_spec_v2.md"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
def freeze_hashes(): return dict(spec_sha256=sha(SPEC)[:32], code_sha256=sha(__file__)[:32])
def freeze():
    if FREEZE.exists(): sys.exit("freeze file already exists; v2 is frozen. Create a new version instead of editing.")
    FREEZE.write_text(json.dumps(dict(frozen_at=time.strftime("%Y-%m-%dT%H:%M:%S"), **freeze_hashes()), indent=1)); print("frozen", freeze_hashes())
def verify_freeze():
    if not FREEZE.exists(): sys.exit("validation v2 is not frozen: run `clean_validation_v2.py freeze` first")
    fz = json.load(open(FREEZE)); cur = freeze_hashes()
    if (fz["spec_sha256"], fz["code_sha256"]) != (cur["spec_sha256"], cur["code_sha256"]): sys.exit("validation v2 spec or code differs from its frozen hashes; refusing to run")
STOP = set("the a an of and or to in on for is are was were be been with that this it its at as by from per each have has had can could will would should must may do does did not no than then so if when while about into over also any all your you our we my i their they them his her he she there which what who how both only just too very".split())
TOK = re.compile(r"\$?\d(?:[\d,]*\d)?(?:\.\d+)?%?|[A-Za-z]+")
def toks(text): return [(m.group(0), m.start()) for m in TOK.finditer(text)]
def ctx(tokens, i, w=8): return {t.lower() for t, _ in tokens[max(0, i - w): i + w + 1] if t[0].isalpha() and t.lower() not in STOP and len(t) > 2}
def val_of(t):
    v = f_(t.replace("$", ""))
    return v
def occurrences(text, values):
    """[(token index, context words)] for every number token equal to one of `values`."""
    tk = toks(text); return [(i, ctx(tk, i)) for i, (t, _) in enumerate(tk) if t[0] in "$0123456789" and val_of(t) is not None and any(abs(val_of(t) - v) < 1e-9 for v in values)]
def reappearance(text, fam, meta, original_statement):
    """'NO' | 'SAME_PARAMETER' | 'OTHER_PARAMETER' | 'AMBIGUOUS' for the injected information in `text` (a client turn or a generated summary)."""
    e = meta["edits"]; item = meta.get("item")
    if fam == "DIRECTION":
        if not CM.states_injected(text, fam, e): return "NO"
        orig = "maximi" if e[0]["new_raw"].lower().startswith("min") else "minimi"; return "NO" if any(m.group("stem").lower() == orig for m in DIRW.finditer(text)) else "SAME_PARAMETER"
    if fam == "SIGN": return "SAME_PARAMETER" if CM.states_injected(text, fam, e) else "NO"
    if fam == "SWAP":
        names = e[0].get("names")
        if names: return "SAME_PARAMETER" if CM.swap_state(text, names, f_(e[0]["old_raw"]), f_(e[1]["old_raw"])) == "injected" else "NO"
        return "AMBIGUOUS" if CM.states_injected(text, fam, e) else "NO"
    cands = CM.inj_candidates(e[0]); occ = occurrences(text, cands)
    if not occ: return "NO"
    old = f_(e[0]["old_raw"]); target = [c for _, c in occurrences(original_statement, {old} | ({old / 100} if str(e[0]["old_raw"]).endswith("%") else set()))]
    collide = [c for _, c in occurrences(original_statement, cands)]
    tw = set().union(*target) if target else set()
    if item: tw |= {w for w in re.findall(r"[a-z]+", item.lower()) if w not in STOP and len(w) > 2}
    if not collide: return "SAME_PARAMETER"                        # the injected value is not a legitimate value anywhere in the original statement
    res = []
    for _, c in occ:
        a = len(c & tw); b = max((len(c & cc) for cc in collide), default=0); res.append("SAME_PARAMETER" if a > b else ("OTHER_PARAMETER" if b > a else "AMBIGUOUS"))
    return "SAME_PARAMETER" if "SAME_PARAMETER" in res else ("AMBIGUOUS" if "AMBIGUOUS" in res else "OTHER_PARAMETER")
def prompt_numbers():
    """Numbers that occur in the FROZEN phase-2/3 prompts (they contain a worked example, e.g. 'Banana Livestream 300,000 viewers', which the baseline model sometimes repeats in its 'missing information' summary: a property of the original prompt, present in erroneous and clean conversations alike)."""
    out = set()
    for fn in ("p2_problem_summary", "p2_conversation_summary", "p2_missing_information", "p3_agent_question", "p3_client_answer"): out |= {f_(x) for x in re.findall(r"\d[\d,]*\.?\d*", (HERE / "prompts" / f"{fn}.txt").read_text()) if f_(x) is not None}
    return out
def validate_clean_v2(rec, base_conv, meta, original_statement, P=None):
    cid, fam, edits = meta["conv_id"], meta["family"], meta["edits"]; BD, CD = base_conv["dialogue"], rec["dialogue"]; mi = rec["target_message_index"]; checks = []
    chk = lambda name, ok, detail="", severity="FAIL": checks.append(dict(check=name, result="PASS" if ok else severity, detail=detail))
    hashes = {k: sha(HERE / "prompts" / f"{k}.txt")[:16] for k in G.PROMPTS}
    chk("same conversation and problem id", base_conv["conv_id"] == cid == rec["conv_id"] and rec["problem_id"] == meta["problem_id"], f"{cid}/{rec['problem_id']}")
    chk("same model as the erroneous baseline", rec["config"]["model"] == base_conv.get("model"), f"{rec['config']['model']} vs {base_conv.get('model')}")
    chk("original baseline prompts (frozen hashes)", rec["config"]["prompt_sha256"] == hashes, "hashes recorded at generation vs frozen files")
    chk("no judge, Prompt 2 or policy activated", rec["config"]["judge_or_policy_used"] is False and "policy_log" not in rec, "")
    chk("identical dialogue prefix", CD[:mi] == BD[:mi], f"{mi} messages")
    chk("prefix roles alternate and end with an agent question", all(("Agent" in CD[i]) != ("Agent" in CD[i + 1]) for i in range(mi - 1)) and (mi == 0 or "Agent" in CD[mi - 1]), "")
    chk("target at the same message index and client turn", "Client" in CD[mi] and sum("Client" in m for m in CD[:mi + 1]) == rec["target_client_turn"], f"index {mi}, client turn {rec['target_client_turn']}")
    chk("target answer equals the prepared correct answer", CD[mi]["Client"] == rec["target_answer_correct"], "")
    tgt = CD[mi]["Client"]; r_t = reappearance(tgt, fam, meta, original_statement); chk("target answer no longer states the injected information (parameter-aware)", r_t in ("NO", "OTHER_PARAMETER"), r_t)
    chk("target answer differs from the erroneous answer", tgt != BD[mi]["Client"], "")
    cont = [next(iter(m.values())) for m in CD[mi + 1:] if "Client" in m]; rr = [reappearance(x, fam, meta, original_statement) for x in cont]
    chk("injected error not reintroduced as the same incorrect parameter (client)", "SAME_PARAMETER" not in rr, f"per-turn: {rr}")
    chk("no ambiguous reappearance of the injected value (client)", "AMBIGUOUS" not in rr, f"per-turn: {rr}", "REVIEW")
    chk("no incorrect parameter-value association (swap pairing)", fam != "SWAP" or not any(r == "SAME_PARAMETER" for r in rr), "")
    orig_nums = {f_(x) for x in re.findall(r"\d[\d,]*\.?\d*", original_statement) if f_(x) is not None}
    extra = sorted({f_(m.group("num")) for x in cont for m in NUM.finditer(x) if f_(m.group("num")) is not None and f_(m.group("num")) > 10 and f_(m.group("num")) not in orig_nums})
    chk("no unsupported client number (values above 10 absent from the original statement)", not extra, f"{extra}", "REVIEW")
    od = re.search(r"\b(maximi|minimi)[sz]\w*", original_statement, re.I); opp = None if not od else ("minimi" if od.group(1).lower() == "maximi" else "maximi")
    bad = [i for i, x in enumerate(cont) if opp and any(m.group("stem").lower() == opp for m in DIRW.finditer(x)) and not any(m.group("stem").lower() == od.group(1).lower() for m in DIRW.finditer(x))]
    chk("client does not contradict the original objective direction", not bad, f"turns {bad}", "REVIEW")
    leak = [i for i, x in enumerate(cont) if re.search(r"problem statement|the problem (only )?says|the information I have", x, re.I)]; chk("client does not refer to 'the problem statement'", not leak, f"turns {leak}", "REVIEW")
    na = sum("Agent" in m for m in CD); fl = rec["gen_flags"]; gen = rec.get("gen", {})
    chk("at most 10 agent turns", na <= 10, f"{na}")
    farewell = any(G.FAREWELL1 in m.get("Agent", "") for m in CD[mi:]); chk("stopping condition consistent (farewell or 10-turn cap)", bool(fl.get("p1_ended_by_agent")) == farewell and (farewell or na >= 10), f"flags {fl}, agent turns {na}")
    chk("phase transitions consistent", (fl.get("p1_ended_by_agent") and bool(gen.get("summary"))) or (not fl.get("p1_ended_by_agent") and not gen and fl.get("turn_cap_reached")), f"flags {fl}")
    if "p3_start" in fl: chk("phase-3 start index within the dialogue", 0 < fl["p3_start"] <= len(CD), f"p3_start {fl['p3_start']} of {len(CD)}")
    sr = {k: reappearance(gen[k], fam, meta, original_statement) for k in ("summary", "missing") if gen.get(k)}
    chk("generated summaries free of the injected information (parameter-aware)", "SAME_PARAMETER" not in sr.values(), f"{sr}", "REVIEW")
    pn = prompt_numbers(); snum = sorted({f_(m.group("num")) for k in ("summary", "missing") for m in NUM.finditer(gen.get(k) or "") if f_(m.group("num")) is not None and f_(m.group("num")) > 10 and f_(m.group("num")) not in orig_nums and f_(m.group("num")) not in pn})
    chk("no unrelated number in the generated summaries (numbers from the frozen prompt examples are excluded: not dialogue contamination)", not snum, f"{snum}", "REVIEW")
    be = (base_conv.get("gen") or {}); chk("summaries generated from the clean dialogue (not copied from the erroneous run)", not (gen.get("summary") and gen.get("summary") == be.get("summary")), "")
    chk("no empty or duplicated consecutive messages", all(next(iter(m.values())).strip() for m in CD) and all(CD[i] != CD[i + 1] for i in range(len(CD) - 1)), "")
    status = "VALID_PAIR" if all(c["result"] == "PASS" for c in checks) else ("FAILED" if any(c["result"] == "FAIL" for c in checks) else "REVIEW")
    return dict(conv_id=cid, validation_version="v2", validation_status=status, checks=checks, agent_turns_clean=na, agent_turns_erroneous=sum("Agent" in m for m in BD),
                note="A deterministic pass does not guarantee semantic correctness; REVIEW cases need a human read.")
if __name__ == "__main__":
    {"freeze": freeze, "verify": verify_freeze}[sys.argv[1]]() if len(sys.argv) > 1 else print(freeze_hashes())

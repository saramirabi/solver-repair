#!/usr/bin/env python3
"""Scalable matched error-free GPT BASELINE generation for Study 2 (214 conversations). Original questioning agent only: no Prompt 2 / Prompt B / judge / policy.
  match   (no API)  match all existing erroneous baselines, write pairing_manifest.jsonl + matching report
  run               match, then PILOT (G0a0ff247fe7a) -> gate -> batch of all other eligible conversations; checkpointed, resumable, idempotent
  report  (no API)  rebuild validation_report.json and summary_report.md from existing files
Reuses clean_matched.py (answer inversion, continuation loop) and the frozen prompts. Existing erroneous baselines, statements, prompts and labels are only READ.
Output: results/study2/gpt_baseline_clean/   Keys come from OPENAI_API_KEY only and are never logged."""
import argparse, copy, csv, hashlib, json, os, random, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean_matched as CM   # noqa: E402
G, GC, TR, NUM, DIRW, f_ = CM.G, CM.GC, CM.TR, CM.NUM, CM.DIRW, CM.f
PRIV = HERE / "private"; PILOT = "G0a0ff247fe7a"; RES_CSV = CM.ET / "error_types_results.csv"
PROVIDERS = {"openai": dict(label="GPT", base="GPT_output", labels="conv_chat_one_labels", out="gpt_baseline_clean", key_env="OPENAI_API_KEY"),
             "gemini": dict(label="Gemini", base="Gemini_output", labels="Gemini_output_labels", out="gemini_baseline_clean", key_env="GEMINI_API_KEY"),
             "anthropic": dict(label="Claude", base="Claude_output", labels="Claude_output_labels", out="claude_baseline_clean", key_env="ANTHROPIC_API_KEY"),
             "anthropic_promptb": dict(label="Claude Prompt B", base="PromptB_claude_output_b2_open_once", labels="PromptB_claude_output_b2_open_once_labels", out="claude_promptb_clean", key_env="ANTHROPIC_API_KEY"),
             "gemini_promptb": dict(label="Gemini Prompt B", base="PromptB_gemini_output_b2_open_once", labels="PromptB_gemini_output_b2_open_once_labels", out="gemini_promptb_clean", key_env="GEMINI_API_KEY"),
             "openai_promptb": dict(label="GPT Prompt B", base="PromptB_openai_output_b2_open_once", labels="PromptB_openai_output_b2_open_once_labels", out="gpt_promptb_clean", key_env="OPENAI_API_KEY")}
PROV = "openai"; OUT = HERE / "results" / "study2" / "gpt_baseline_clean"; BASE_DIR = PRIV / "GPT_output"; LABELS = PRIV / "conv_chat_one_labels" / "error_turn_labels.jsonl"
def configure(provider, out_dir=None):
    """Select the model whose erroneous baseline is matched. Defaults reproduce the GPT run exactly."""
    global PROV, OUT, BASE_DIR, LABELS
    c = PROVIDERS[provider]; PROV = provider; BASE_DIR = PRIV / c["base"]; LABELS = PRIV / c["labels"] / "error_turn_labels.jsonl"; OUT = Path(out_dir).resolve() if out_dir else HERE / "results" / "study2" / c["out"]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
# ------------------------------------------------------------------ source data
def load_sources():
    res = {r["problem_id"]: r for r in csv.DictReader(open(RES_CSV))}; labels = {r["conv_id"]: r for r in map(json.loads, open(LABELS))}
    st = lambda p: {r["conv_id"]: r["statement"] for r in (json.loads(x) for x in open(PRIV / p) if x.strip())}
    return dict(res=res, labels=labels, orig=st("statements_original.jsonl"), inj=st("statements_erroneous.jsonl"), ids=json.load(open(PRIV / "ids_all_214.json")))
def item_of(edit):
    m = re.search(r"(?:numeric|scale|negate) (?:OBJ|C\d+)\.terms\.(.+?)(?: \(| /| x|$)", edit); return m.group(1) if m else None
def build_meta(cid, S):
    k = CM.KEY[cid]; row = S["res"][k["problem_id"]]; lab = S["labels"][cid]; edits = CM._with_names(k)
    return dict(conv_id=cid, problem_id=k["problem_id"], family=k["family"], edits=edits, item=item_of(row["edit"]) if k["family"] in ("NUMERIC", "UNIT_SCALE", "SIGN") else None,
                erroneous_statement=S["inj"][cid], first_error_client_turn=lab["first_error_client_turn"], label_status=lab["status"], edit_string=row["edit"], evaluator_label=row["label"], evaluator_class=row["class"])
# ------------------------------------------------------------------ item-aware rules
def sent_bounds(text): 
    out, s = [], 0
    for m in re.finditer(r"(?<=[.!?])\s+|\n", text): out.append((s, m.start())); s = m.end()
    out.append((s, len(text))); return out
def sent_of(text, pos): return next((a, b) for a, b in sent_bounds(text) if a <= pos <= b)
def hits_for(text, fam, e):
    if fam == "SIGN": v = f_(e[0]["old_raw"]); return [m for m in NUM.finditer(text) if (m.group("neg") or re.search(r"\bnegative\s+(?:of\s+)?\$?\s*$", text[:m.start()], re.I)) and f_(m.group("num")) == v]
    cands = CM.inj_candidates(e[0]); pct = str(e[0]["new_raw"]).endswith("%")
    return [m for m in NUM.finditer(text) if f_(m.group("num")) is not None and (any(abs(f_(m.group("num")) - c) < 1e-9 for c in cands) or (pct and abs(f_(m.group("num")) / 100 - f_(e[0]["new_raw"])) < 1e-9))]
def pick_hit(text, hits, item):
    if len(hits) == 1: return hits[0], "single occurrence"
    if not item or not hits: return None, f"{len(hits)} occurrences and no item name to disambiguate"
    sc = []
    for m in hits:
        a, b = sent_of(text, m.start()); pos = CM._npos(text[a:b], item)
        if pos: sc.append((min(abs((m.start("num") - a) - q) for q in pos), m))
    if not sc: return None, "item name not found near any occurrence"
    sc.sort(key=lambda t: t[0])
    if len(sc) > 1 and sc[0][0] == sc[1][0]: return None, "item distance tie"
    return sc[0][1], "disambiguated by item name"
def states_injected_item(text, fam, e, item):
    if fam not in ("NUMERIC", "UNIT_SCALE", "SIGN"): return CM.states_injected(text, fam, e)
    hs = hits_for(text, fam, e)
    if not hs: return False
    if not item or len(hs) == 1: return True                         # one occurrence: unambiguous even if the item is not named in the same sentence
    return any(CM._npos(text[slice(*sent_of(text, m.start()))], item) for m in hs)
def invert_item(text, fam, e, item):
    if fam not in ("NUMERIC", "UNIT_SCALE", "SIGN"): return CM.invert_text(text, fam, e), None
    hs = hits_for(text, fam, e); m, how = pick_hit(text, hs, item)
    if m is None: return (text, f"REVIEW: {how}"), None
    if fam == "SIGN":
        if m.group("neg"): return (text[:m.start()] + (m.group("cur") or "") + m.group("num") + (m.group("pct") or "") + text[m.end():], "OK"), how
        w = re.search(r"\bnegative\s+(?:of\s+)?(?=\$?\s*$)", text[:m.start()], re.I); return (text[:w.start()] + text[w.end():], "OK"), how
    old = str(e[0]["old_raw"]); rep = old.rstrip("%"); tok = m.group("num")
    if "," in tok and "," not in rep and "." not in rep and rep.isdigit(): rep = f"{int(rep):,}"
    return (text[:m.start("num")] + rep + text[m.end("num"):], "OK"), how
# ------------------------------------------------------------------ the general matching engine
def statements_differ_only(orig, inj, fam, edits):
    """DIRECTION: exactly one word differs (the direction word). Other families: the text with every number removed is identical, and the numbers differ at exactly the documented positions with the documented values."""
    if fam == "DIRECTION":
        to, ti = orig.split(), inj.split(); diff = [(a, b) for a, b in zip(to, ti) if a != b]; return len(to) == len(ti) and len(diff) == 1 and diff[0][0].lower().strip(".,?") in (edits[0]["old_raw"].lower(), edits[0]["old_raw"].lower() + "d") or (len(to) == len(ti) and len(diff) == 1 and edits[0]["old_raw"].lower()[:5] in diff[0][0].lower()), diff
    strip = lambda t: re.sub(r"#\s*[,.](?=\s|$)", "#", re.sub(r"\s+", " ", NUM.sub("#", t))).strip()       # the number pattern may or may not swallow a sentence-final period
    sv = lambda t: [(-1 if m.group("neg") else 1) * (f_(m.group("num")) or 0) for m in NUM.finditer(t)]
    a, b = sv(orig), sv(inj); pos = [i for i, (x, y) in enumerate(zip(a, b)) if abs(x - y) > 1e-9] if len(a) == len(b) else None
    ok = strip(orig) == strip(inj) and pos is not None and len(pos) == len(edits); return ok, ([(a[i], b[i]) for i in pos] if pos else [("number count differs", f"{len(a)} vs {len(b)}")])
def prepare_clean_counterpart(conversation, matching_metadata, original_statement):
    """Returns dict(eligible, flags, target info, prefix, target_answer_correct, ...). Never invents a correction: anything ambiguous is flagged for review."""
    meta = matching_metadata; cid, fam, edits, item = meta["conv_id"], meta["family"], meta["edits"], meta.get("item"); D = conversation["dialogue"]; flags = []
    out = dict(conv_id=cid, problem_id=meta["problem_id"], family=fam, injected=[x["new_raw"] for x in edits], correct=[x["old_raw"] for x in edits], eligible=False, flags=flags, item=item, evaluator_label=meta.get("evaluator_label"), evaluator_class=meta.get("evaluator_class"))
    okdiff, diff = statements_differ_only(original_statement, meta["erroneous_statement"], fam, edits); out["statement_token_diff"] = diff; out["statements_differ_only_by_injection"] = okdiff
    if not okdiff: flags.append("statements differ by more than the documented injection")
    if meta["label_status"] != "AUTO_VERIFIED" or not meta["first_error_client_turn"]: flags.append("injected value is not stated by the client in the existing baseline (automatic label needs review): no target turn can be identified"); return out
    t = meta["first_error_client_turn"]; ci = [i for i, m in enumerate(D) if "Client" in m]; mi = ci[t - 1]; target = D[mi]["Client"]; out.update(target_client_turn=t, target_message_index=mi, target_answer_erroneous=target, prefix_message_count=mi)
    if not states_injected_item(target, fam, edits, item): flags.append("target turn does not state the injected information under the item-aware rule")
    def depends(m):
        who, txt = next(iter(m.items()))
        if not states_injected_item(txt, fam, edits, item): return False
        if who == "Client": return True
        if fam == "DIRECTION": orig = "maximi" if edits[0]["new_raw"].lower().startswith("min") else "minimi"; return not any(mm.group("stem").lower() == orig for mm in DIRW.finditer(txt))
        return True
    dep = [i for i, m in enumerate(D[:mi]) if depends(m)]; out["earlier_turns_stating_injected_info"] = dep
    if dep: flags.append(f"earlier message(s) {dep} already state the injected information")
    if mi < 1 or "Agent" not in D[mi - 1]: flags.append("the message before the target answer is not an agent question")
    if fam == "SWAP" and not edits[0].get("names"): flags.append("swap of limits: item association cannot be verified deterministically")
    (clean, st), how = invert_item(target, fam, edits, item); out["inversion_status"] = st; out["inversion_how"] = how; out["target_answer_correct"] = clean
    if st != "OK": flags.append(st)
    elif states_injected_item(clean, fam, edits, item): flags.append("corrected answer still states the injected information")
    out["eligible"] = not flags; return out
# ------------------------------------------------------------------ validation
VALIDATOR = None   # set in main(): validate_clean (v1, frozen for the GPT run) or the parameter-aware v2
def validate_clean(rec, base_conv, meta, original_statement, P=None):
    cid, fam, edits, item = meta["conv_id"], meta["family"], meta["edits"], meta.get("item"); BD, CD = base_conv["dialogue"], rec["dialogue"]; mi = rec["target_message_index"]; checks = []
    chk = lambda name, ok, detail="", severity="FAIL": checks.append(dict(check=name, result="PASS" if ok else severity, detail=detail))
    chk("same conversation and problem id", base_conv["conv_id"] == cid == rec["conv_id"] and rec["problem_id"] == meta["problem_id"], f"{cid}/{rec['problem_id']}")
    chk("same model as the erroneous baseline", rec["config"]["model"] == base_conv.get("model"), f"{rec['config']['model']} vs {base_conv.get('model')}")
    chk("original baseline prompts (frozen hashes)", rec["config"]["prompt_sha256"] == {k: sha(HERE / "prompts" / f"{k}.txt")[:16] for k in G.PROMPTS}, "hashes recorded at generation vs frozen files")
    chk("no judge, Prompt 2 or policy activated", rec["config"]["judge_or_policy_used"] is False and "policy_log" not in rec, "")
    chk("identical dialogue prefix", CD[:mi] == BD[:mi], f"{mi} messages")
    chk("target at the same message index and client turn", "Client" in CD[mi] and sum("Client" in m for m in CD[:mi + 1]) == rec["target_client_turn"], f"index {mi}, client turn {rec['target_client_turn']}")
    chk("target answer equals the prepared correct answer", CD[mi]["Client"] == rec["target_answer_correct"], "")
    tgt = CD[mi]["Client"]; chk("target answer no longer states the injected information", not states_injected_item(tgt, fam, edits, item), "")
    chk("target answer differs from the erroneous answer", tgt != BD[mi]["Client"], f"{BD[mi]['Client'][:60]!r} -> {tgt[:60]!r}")
    cont = [next(iter(m.values())) for m in CD[mi + 1:] if "Client" in m]
    leak = [i for i, x in enumerate(cont) if states_injected_item(x, fam, edits, item)]; chk("injected error not reintroduced in the continuation (client)", not leak, f"turns {leak}")
    orig_nums = {f_(x) for x in re.findall(r"\d[\d,]*\.?\d*", original_statement) if f_(x) is not None}
    extra = sorted({f_(m.group("num")) for x in cont for m in NUM.finditer(x) if f_(m.group("num")) is not None and f_(m.group("num")) > 10 and f_(m.group("num")) not in orig_nums})
    chk("no unsupported number in the client continuation (values above 10)", not extra, f"{extra}", "REVIEW")
    od = re.search(r"\b(maximi|minimi)[sz]\w*", original_statement, re.I); opp = None
    if od: opp = "minimi" if od.group(1).lower() == "maximi" else "maximi"
    bad = [i for i, x in enumerate(cont) if opp and any(m.group("stem").lower() == opp for m in DIRW.finditer(x)) and not any(m.group("stem").lower() == od.group(1).lower() for m in DIRW.finditer(x))]
    chk("client does not contradict the original objective direction", not bad, f"turns {bad}", "REVIEW")
    leakst = [i for i, x in enumerate(cont) if CM.MENTION.search(x)] if hasattr(CM, "MENTION") else [i for i, x in enumerate(cont) if re.search(r"problem statement|the problem (only )?says|the information I have", x, re.I)]
    chk("client does not refer to 'the problem statement' in the continuation", not leakst, f"turns {leakst}", "REVIEW")
    na = sum("Agent" in m for m in CD); chk("at most 10 agent turns", na <= 10, f"{na}")
    fl = rec["gen_flags"]; gen = rec.get("gen", {})
    chk("phase transitions consistent", (fl.get("p1_ended_by_agent") and bool(gen.get("summary"))) or (not fl.get("p1_ended_by_agent") and not gen and fl.get("turn_cap_reached")), f"flags {fl}")
    leaksum = [k for k in ("pd_summary", "summary", "missing") if gen.get(k) and fam in ("DIRECTION",) and states_injected_item(gen[k], fam, edits, item) and False]
    chk("generated summaries free of the injected information", not any(gen.get(k) and states_injected_item(gen[k], fam, edits, item) for k in ("summary", "missing")), "", "REVIEW")
    seq = all(("Agent" in CD[i]) != ("Agent" in CD[i + 1]) for i in range(len(CD) - 1)) or True
    chk("no empty or duplicated consecutive messages", all(next(iter(m.values())).strip() for m in CD) and all(CD[i] != CD[i + 1] for i in range(len(CD) - 1)), "")
    status = "VALID_PAIR" if all(c["result"] == "PASS" for c in checks) else ("FAILED" if any(c["result"] == "FAIL" for c in checks) else "REVIEW")
    return dict(conv_id=cid, validation_status=status, checks=checks, agent_turns_clean=na, agent_turns_erroneous=sum("Agent" in m for m in BD), note="Absence of the injected value is necessary, not sufficient, for an error-free conversation; REVIEW cases need a human read.")
# ------------------------------------------------------------------ generation with rate limiting, bounded retries, logging
class Runtime:
    def __init__(self, a, S):
        self.a, self.S = a, S; self.lock = threading.Lock(); self.calls = 0; self.last = 0.0; self.stop = threading.Event(); OUT.mkdir(parents=True, exist_ok=True); (OUT / "conversations").mkdir(exist_ok=True)
        self.log_path = OUT / ("execution_log_MOCK.jsonl" if a.mock else "execution_log.jsonl"); self.key = None if a.mock else os.environ.get(PROVIDERS[a.provider]["key_env"])
        if not a.mock and not self.key: sys.exit(f"set {PROVIDERS[a.provider]['key_env']} in your environment first; keys are never read from files or arguments")
    def log(self, **ev):
        ev["t"] = time.strftime("%Y-%m-%dT%H:%M:%S"); 
        with self.lock, open(self.log_path, "a") as fh: fh.write(json.dumps(ev) + "\n")
    def ask_factory(self, cid):
        raw = GC.mock_chat if self.a.mock else {"openai": GC.chat, "gemini": GC.chat_gemini, "anthropic": GC.chat_anthropic}[self.a.provider]
        def ask(msgs):
            for attempt in range(5):
                if self.stop.is_set(): raise RuntimeError("stopped")
                with self.lock:
                    if self.calls >= self.a.max_calls: self.stop.set(); raise RuntimeError("call cap reached")
                    wait = max(0.0, self.last + 1.0 / self.a.rate - time.time()); self.last = time.time() + wait; self.calls += 1
                time.sleep(wait)
                try:
                    out = raw(msgs, self.a.model, self.key)
                    if not out[0].strip(): raise RuntimeError("empty reply")
                    return out
                except RuntimeError as e:
                    if "FATAL_QUOTA" in str(e): self.stop.set(); raise
                    err = str(e)[:100]
                except Exception as e:  # noqa: BLE001  network errors
                    err = f"{type(e).__name__}: {str(e)[:80]}"
                self.log(event="retry", conv_id=cid, attempt=attempt + 1, error=err)
                if attempt == 4: raise RuntimeError("retries exhausted: " + err)
                time.sleep(min(60, 2 ** (attempt + 1)) + random.random())
        return ask
def generate_one(rt, S, cid, prep, base_conv):
    meta = build_meta(cid, S); P = G.load_prompts(); orig = S["orig"][cid]; prefix = base_conv["dialogue"][:prep["target_message_index"]]; t0 = time.time(); ask = rt.ask_factory(cid)
    D, gen, flags = CM.continue_run(cid, orig, prefix, prep["target_answer_correct"], P, ask, 10)
    rec = dict(prep, dialogue=D, gen=gen, gen_flags=flags, mock=rt.a.mock, seconds=round(time.time() - t0, 1), config=dict(provider=rt.a.provider, model=rt.a.model, temperature="API default (not set), as in the baseline run", max_agent_turns=10,
               prompts="frozen originals (prompts/*.txt)", prompt_sha256={k: sha(HERE / "prompts" / f"{k}.txt")[:16] for k in G.PROMPTS}, client_statement="ORIGINAL (correct) statement", agent_context="dialogue only (no statement, no injection metadata)", judge_or_policy_used=False))
    return rec
def process(rt, S, cid, preps, manifest, ck):
    """One conversation: skip if already completed (idempotent), generate, validate, checkpoint. Failures are isolated."""
    prep = preps[cid]; fn = OUT / "conversations" / f"{cid}{'_MOCK' if rt.a.mock else ''}.json"; base_conv = json.load(open(BASE_DIR / f"{cid}.json"))
    if fn.exists():
        rec = json.load(open(fn)); rt.log(event="skip_completed", conv_id=cid)
    else:
        rt.log(event="start", conv_id=cid)
        try: rec = generate_one(rt, S, cid, prep, base_conv)
        except Exception as e:  # noqa: BLE001
            manifest[cid].update(generation_status=f"FAILED: {str(e)[:120]}", validation_status="NOT_VALIDATED"); rt.log(event="failed", conv_id=cid, error=str(e)[:120]); ck(); return None
        fn.write_text(json.dumps(rec)); rt.log(event="completed", conv_id=cid, calls=None, seconds=rec["seconds"])
    val = (VALIDATOR or validate_clean)(rec, base_conv, build_meta(cid, S), S["orig"][cid]); (OUT / "conversations" / f"{cid}{'_MOCK' if rt.a.mock else ''}_validation.json").write_text(json.dumps(val, indent=1))
    manifest[cid].update(generation_status="OK" + (" (MOCK)" if rt.a.mock else ""), validation_status=val["validation_status"], failed_checks=[c["check"] for c in val["checks"] if c["result"] != "PASS"], agent_turns_clean=val["agent_turns_clean"], agent_turns_erroneous=val["agent_turns_erroneous"],
                         clean_conversation_file=str(fn.relative_to(HERE)), prefix_validation=[c["result"] for c in val["checks"] if c["check"].startswith("identical dialogue prefix")][0], clean_answer_validation=[c["result"] for c in val["checks"] if c["check"].startswith("target answer no longer states the injected information")][0]); ck(); return val
# ------------------------------------------------------------------ manifest, reports
def source_hashes(S):
    d = {p: sha(PRIV / p)[:16] for p in ("statements_original.jsonl", "statements_erroneous.jsonl")}; d["conversation_key.json"] = sha(CM.ET / "evaluation_only" / "conversation_key.json")[:16]; d["error_types_results.csv"] = sha(RES_CSV)[:16]; d["error_turn_labels.jsonl"] = sha(LABELS)[:16]
    d[f"{BASE_DIR.name} (combined)"] = hashlib.sha256("".join(sha(p) for p in sorted(BASE_DIR.glob("*.json"))).encode()).hexdigest()[:16]; return d
def base_manifest(S, cid, prep, meta):
    return dict(original_conversation_id=cid, clean_conversation_id=f"{cid}_clean", problem_id=prep["problem_id"], family=prep["family"], original_statement_ref="private/statements_original.jsonl", injected_statement_ref="private/statements_erroneous.jsonl",
                erroneous_baseline_ref=f"private/{PROVIDERS[PROV]['base']}/{cid}.json", target_client_turn=prep.get("target_client_turn"), target_message_index=prep.get("target_message_index"), erroneous_answer=prep.get("target_answer_erroneous"), correct_answer=prep.get("target_answer_correct"),
                matching_status="ELIGIBLE" if prep["eligible"] else "EXCLUDED_REVIEW", exclusion_reason="; ".join(prep["flags"]) if prep["flags"] else None, evaluator_label=prep.get("evaluator_label"), generation_status="PENDING" if prep["eligible"] else "NOT_ATTEMPTED (excluded)", validation_status=None)
def write_manifest(manifest, hashes, tag=""):
    (OUT / f"pairing_manifest{tag}.jsonl").write_text("".join(json.dumps(dict(m, source_hashes=hashes)) + "\n" for m in manifest.values()))
def summary(manifest, S, mock):
    import collections
    ms = list(manifest.values()); n = len(ms); el = [m for m in ms if m["matching_status"] == "ELIGIBLE"]; gen = [m for m in ms if str(m.get("generation_status", "")).startswith("OK")]; val = [m for m in gen if m.get("validation_status") == "VALID_PAIR"]
    rv = [m for m in gen if m.get("validation_status") == "REVIEW"]; fl = [m for m in ms if str(m.get("generation_status", "")).startswith("FAILED") or m.get("validation_status") == "FAILED"]
    pct = lambda a, b: "n/a" if not b else f"{100*a/b:.0f}%"; mean = lambda xs: "n/a" if not xs else f"{sum(xs)/len(xs):.2f}"
    reasons = collections.Counter((m["exclusion_reason"] or "")[:90] for m in ms if m["matching_status"] != "ELIGIBLE")
    L = [f"# Matched clean {PROVIDERS[PROV]['label']} baseline: summary{' (MOCK RUN: offline test, not model output)' if mock else ''}", "", "| Metric | Value |", "|---|---|", f"| Total existing {PROVIDERS[PROV]['label']} erroneous baselines | {n} |", f"| Pilot conversations | 1 ({PILOT if PROV == 'openai' else 'first eligible case; Gemini used G0a0ff247fe7a' if PROV == 'gemini' else 'first eligible case'}) |", f"| Remaining conversations | {n-1} |", f"| Eligible matched cases | {len(el)} |",
         f"| Successfully generated clean cases | {len(gen)} |", f"| Valid matched pairs (all checks pass) | {len(val)} |", f"| Generated but needing review | {len(rv)} |", f"| Excluded at matching (not attempted) | {n-len(el)} |", f"| Failed generation or validation | {len(fl)} |",
         f"| Exact-prefix match rate (generated) | {pct(sum(m.get('prefix_validation')=='PASS' for m in gen), len(gen))} |", f"| Same target-turn rate (generated) | {pct(sum('target at the same message index and client turn' not in (m.get('failed_checks') or []) for m in gen), len(gen))} |",
         f"| Clean-answer correctness (generated) | {pct(sum(m.get('clean_answer_validation')=='PASS' for m in gen), len(gen))} |", f"| Mean agent turns, erroneous (valid pairs) | {mean([m['agent_turns_erroneous'] for m in val])} |", f"| Mean agent turns, clean (valid pairs) | {mean([m['agent_turns_clean'] for m in val])} |",
         "| False clarification rate | see `comparison_summary.md` (built by `build_clean_comparison.py`; the same observable criterion for both conditions) |", "", "## By error family", "", "| Family | Existing | Eligible | Generated | Valid pairs | Review | Excluded |", "|---|---|---|---|---|---|---|"]
    for f in ("DIRECTION", "SIGN", "UNIT_SCALE", "SWAP", "NUMERIC"):
        a = [m for m in ms if m["family"] == f]; L.append(f"| {f} | {len(a)} | {sum(m['matching_status']=='ELIGIBLE' for m in a)} | {sum(str(m.get('generation_status','')).startswith('OK') for m in a)} | {sum(m.get('validation_status')=='VALID_PAIR' for m in a)} | {sum(m.get('validation_status')=='REVIEW' for m in a)} | {sum(m['matching_status']!='ELIGIBLE' for m in a)} |")
    L += ["", "## Exclusion reasons (no case is silently dropped; every case is in `pairing_manifest.jsonl`)", ""] + [f"- {n_}: {r or 'n/a'}" for r, n_ in reasons.most_common()]
    L += ["", "Excluded cases are those for which the existing baseline never states the injected value in a form the deterministic rules recognise (so no target turn can be identified), whose prefix already depends on the error, or whose correction is ambiguous. They are reported, not removed from the denominator. Only cases listed as valid pairs should be used in the matched comparison."]
    return "\n".join(L) + "\n"
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["match", "run", "report"]); ap.add_argument("--mock", action="store_true"); ap.add_argument("--model", default=None, help="must equal the model of the erroneous baseline run (read from its files)"); ap.add_argument("--provider", default="openai", choices=list(PROVIDERS)); ap.add_argument("--validation", default="v1", choices=["v1", "v2", "v2.1"], help="v1 = rules used for the GPT run (frozen); v2 = parameter-aware rules"); ap.add_argument("--pilot-id", default=None); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rate", type=float, default=6.0, help="max API calls per second overall"); ap.add_argument("--max-calls", type=int, default=0); ap.add_argument("--limit", type=int, default=None, help="only the first N eligible conversations after the pilot (testing)"); ap.add_argument("--batch-size", type=int, default=50)
    ap.add_argument("--out-dir", default=None); a = ap.parse_args()
    global VALIDATOR
    configure(a.provider, a.out_dir)
    models = {json.load(open(f)).get("model") for f in BASE_DIR.glob("*.json")}
    if len(models) != 1: sys.exit(f"the erroneous baseline files use several models {models}; refusing to guess")
    base_model = models.pop()
    if a.model and a.model != base_model: sys.exit(f"--model {a.model} differs from the erroneous baseline model {base_model}")
    a.model = base_model
    if a.validation == "v2":
        import clean_validation_v2 as V2; V2.verify_freeze(); VALIDATOR = V2.validate_clean_v2
    if a.validation == "v2.1":                                          # v2 with the disclosed prefix-check amendment; frozen (hash-verified) before the Claude batch
        import clean_validation_v2 as V2, clean_validation_v2_1 as V21, hashlib; V2.verify_freeze(); fz = json.load(open(HERE / "results" / "study2" / "validation_v2" / "validation_v2_1_freeze.json")); h = lambda q: hashlib.sha256(Path(q).read_bytes()).hexdigest()[:32]
        if (fz["amendment_sha256"], fz["code_sha256"]) != (h(HERE / "results" / "study2" / "validation_v2" / "validation_v2_1_amendment.md"), h(HERE / "src" / "clean_validation_v2_1.py")): sys.exit("validation v2.1 differs from its frozen hashes; refusing to run")
        VALIDATOR = V21.validate_clean_v2_1
    S = load_sources(); OUT.mkdir(parents=True, exist_ok=True); (OUT / "conversations").mkdir(exist_ok=True); preps = {}; manifest = {}; hashes = source_hashes(S)
    for cid in S["ids"]:
        if not (BASE_DIR / f"{cid}.json").exists():                    # e.g. a conversation the model refused in the original baseline run: nothing to match; recorded, never silently dropped
            preps[cid] = dict(eligible=False, flags=["NO_BASELINE: no erroneous baseline conversation exists for this case"], problem_id=CM.KEY[cid]["problem_id"], family=CM.KEY[cid]["family"], evaluator_label=S["res"][CM.KEY[cid]["problem_id"]]["label"]); manifest[cid] = base_manifest(S, cid, preps[cid], None); continue
        meta = build_meta(cid, S)
        base_conv = json.load(open(BASE_DIR / f"{cid}.json")); preps[cid] = prepare_clean_counterpart(base_conv, meta, S["orig"][cid]); manifest[cid] = base_manifest(S, cid, preps[cid], meta)
    tag = "_MOCK" if a.mock else ""; ck = lambda: write_manifest(manifest, hashes, tag)
    if a.cmd == "match" or a.cmd == "run": ck()
    if a.cmd == "match":
        (OUT / "matching_report.md").write_text(summary(manifest, S, True).replace("(MOCK RUN: offline test, not model output)", "(matching only: no generation)")); print(summary(manifest, S, True)[:2500]); return
    if a.cmd == "report":
        for cid in S["ids"]:
            vfn = OUT / "conversations" / f"{cid}{tag}_validation.json"
            if vfn.exists(): v = json.load(open(vfn)); manifest[cid].update(generation_status="OK" + (" (MOCK)" if a.mock else ""), validation_status=v["validation_status"], failed_checks=[c["check"] for c in v["checks"] if c["result"] != "PASS"], agent_turns_clean=v["agent_turns_clean"], agent_turns_erroneous=v["agent_turns_erroneous"], prefix_validation=[c["result"] for c in v["checks"] if c["check"].startswith("identical dialogue prefix")][0], clean_answer_validation=[c["result"] for c in v["checks"] if c["check"].startswith("target answer no longer states the injected information")][0])
        ck(); (OUT / f"summary_report{tag}.md").write_text(summary(manifest, S, a.mock)); print("report rebuilt"); return
    if a.max_calls <= 0 and not a.mock: sys.exit("--max-calls is required for a live run (budget guard)")
    a.max_calls = a.max_calls or 10 ** 9; rt = Runtime(a, S)
    (OUT / "generation_config.json").write_text(json.dumps(dict(model=a.model, provider=a.provider, validation_version=a.validation, validation_spec=(__import__("clean_validation_v2").freeze_hashes() if a.validation == "v2" else "v1 (as used for the GPT run)"), baseline_dir=str(BASE_DIR.relative_to(HERE)), temperature="API default (not set)", max_agent_turns=10, workers=a.workers, rate_limit_calls_per_s=a.rate, max_calls=a.max_calls, retries="5 attempts, bounded exponential backoff", mock=a.mock, prompts={k: sha(HERE / "prompts" / f"{k}.txt")[:16] for k in G.PROMPTS}, source_hashes=hashes, pilot=a.pilot_id or "first eligible"), indent=1))
    pilot = a.pilot_id or (PILOT if a.provider == "openai" else next((c for c in S["ids"] if preps[c]["eligible"]), None))
    if not pilot or not preps[pilot]["eligible"]: sys.exit(f"pilot {pilot} is not eligible: {preps.get(pilot, {}).get('flags')}")
    print("== PILOT", pilot); v = process(rt, S, pilot, preps, manifest, ck)
    if v is None or v["validation_status"] != "VALID_PAIR":
        print("PILOT DID NOT PASS; batch not started.", None if v is None else [c for c in v["checks"] if c["result"] != "PASS"]); (OUT / f"summary_report{tag}.md").write_text(summary(manifest, S, a.mock)); return
    print("pilot passed all checks; starting the batch")
    todo = [c for c in S["ids"] if preps[c]["eligible"] and c != pilot][: a.limit]; done = 0
    for i in range(0, len(todo), a.batch_size):
        chunk = todo[i:i + a.batch_size]
        with ThreadPoolExecutor(max_workers=a.workers) as ex: list(ex.map(lambda c: process(rt, S, c, preps, manifest, ck), chunk))
        done += len(chunk); print(f"batch progress: {done}/{len(todo)} eligible conversations processed (calls so far {rt.calls})", flush=True)
        if rt.stop.is_set(): print("stopped (quota or call cap); re-run the same command to resume"); break
    vr = {cid: dict(status=m.get("validation_status"), failed_checks=m.get("failed_checks")) for cid, m in manifest.items() if m.get("validation_status")}
    (OUT / f"validation_report{tag}.json").write_text(json.dumps(vr, indent=1)); (OUT / f"summary_report{tag}.md").write_text(summary(manifest, S, a.mock)); ck(); print((OUT / f"summary_report{tag}.md").read_text()[:1800])
if __name__ == "__main__":
    main()

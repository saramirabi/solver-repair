#!/usr/bin/env python3
"""Matched clean control for the GPT Prompt B POLICY arm (Study 2).

For each eligible erroneous policy-arm dialogue (private/PromptB_openai_output_b2_open_once): copy the dialogue prefix up to the client answer that states the injected value, replace that answer by the corrected one at the
same message index, and resume the SAME policy-driven agent (frozen Optigem prompts, frozen Prompt B2, clarify-once, open client, same model and judge model, at most 10 agent turns). The client now holds the ORIGINAL correct
statement. Prompt B judges the clean target answer exactly as it judged the erroneous one (judge input = dialogue only). Nothing here uses consequence labels to decide what is asked; labels are joined later, in the statistics.

  match   (no API) eligibility, manifest
  run     match, then PILOT (one case per error family, 5 cases) -> gate -> batch; checkpointed, resumable, idempotent
  report  (no API) rebuild reports and the exported result tables from saved files
Keys come from the environment only (OPENAI_API_KEY); they are never logged.
"""
import argparse, collections, copy, csv, hashlib, json, os, sys, time, threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean_pipeline as P, clean_matched as CM, clean_validation_v2 as V2, clean_validation_v2_1 as V21, generate as G, generate_chat as GC, generate_chat_B as GB
HERE = P.HERE; _BASEPROV = os.environ.get("PB_PROVIDER", "openai"); PROV = _BASEPROV + "_promptb"; LBL = {"openai": "GPT", "gemini": "Gemini", "anthropic": "Claude"}[_BASEPROV]; JUDGE_KEYS = {"case_id", "dialogue_so_far", "agent_question", "user_answer_to_evaluate"}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ------------------------------------------------------------------ frozen policy configuration
def load_policy_config():
    PB_sys, PB_user, psha = GB.load_prompt_B("B2")
    fr = json.loads((HERE / "prompts_v2" / "prompt_freeze.json").read_text())["sha256"]["p1_client_answer_open.txt"]; t = (HERE / "prompts_v2" / "p1_client_answer_open.txt").read_text()
    if hashlib.sha256(t.encode()).hexdigest() != fr: sys.exit("prompts_v2/p1_client_answer_open.txt does not match its frozen hash; refusing to run")
    Pr = G.load_prompts(); Pr["p1_client_answer"] = t.rstrip("\n")
    return Pr, PB_sys, PB_user, psha, fr


# ------------------------------------------------------------------ eligibility specific to the policy arm
def policy_flags(base, prep):
    """Extra, documented eligibility rules for the policy arm (added to the baseline matching rules)."""
    fl = []; mi = prep["target_message_index"]; D = base["dialogue"]; na = sum("Agent" in m for m in D[:mi]); log = {x["after_agent_turn"]: x for x in base.get("policy_log", [])}
    if not (base.get("policy_prompt") == "B2" and base.get("clarify_once") is True and base.get("client_prompt") == "p1_client_answer_open" and base.get("judge_model") == base.get("model")): fl.append("erroneous policy run used a different configuration than the frozen policy arm")
    if na not in log or log[na]["decision"] not in ("CLARIFY", "ACCEPT"): fl.append(f"no usable Prompt B decision recorded on the erroneous target answer ({log.get(na, {}).get('decision')})")
    pre = [x["decision"] for k, x in log.items() if k < na and x["decision"] != "ACCEPT"]
    if pre: fl.append(f"Prompt B already clarified or erred before the target ({pre}): the clarify-once state of the erroneous run is not stored, so the clean continuation could not be started in the identical state")
    return fl


# ------------------------------------------------------------------ generation: resume the policy-driven agent
def policy_continue(cid, statement, prefix, clean_answer, Pr, ask, ask_judge, PB_sys, PB_user, base, max_turns=10):
    D = copy.deepcopy(prefix) + [{"Client": clean_answer}]; gen, flags, log, inputs = {}, {}, [], []; na0 = sum("Agent" in m for m in prefix)
    log = [copy.deepcopy(x) for x in base.get("policy_log", []) if x["after_agent_turn"] < na0]; asked = set(); n_agent = lambda: sum("Agent" in m for m in D)
    agent_sys1 = Pr["p1_agent_question"].replace("{dialogue_messages}", "[given as the chat messages that follow]"); client_sys = lambda tpl: tpl.replace("{problem_description}", statement)

    def policy():
        if not D or "Client" not in D[-1]: return ""
        user = PB_user.replace("{CASE_JSON}", GB.case_json(cid, n_agent(), D)); inputs.append(dict(after_agent_turn=n_agent(), judge_input=user))
        d = GB.parse(ask_judge([{"role": "system", "content": PB_sys}, {"role": "user", "content": user}])[0]); suppressed = False
        if d and d["decision"] == "CLARIFY":
            keys = GB.issue_keys(d)
            if keys <= asked: suppressed = True; d = {**d, "decision": "ACCEPT", "rationale": "The user was already asked about this and has answered; do not ask about it again."}
            else: asked.update(keys)
        log.append({"after_agent_turn": n_agent(), "decision": ("CLARIFY_SUPPRESSED(repeat)" if suppressed else d["decision"]) if d else "PARSE_ERROR(treated as ACCEPT)", "confidence": (d or {}).get("confidence"), "rationale": (d or {}).get("rationale")})
        return GB.feed_block(d) if d else ""

    in_p3 = any(G.FAREWELL1 in m.get("Agent", "") for m in prefix)          # target given after the phase-1 farewell: resume phase 3 with the ORIGINAL summaries (generated before the target)
    phase1_done = in_p3
    if in_p3: gen = copy.deepcopy(base.get("gen") or {}); flags["p3_start"] = base["flags"].get("p3_start")
    while not in_p3 and n_agent() < max_turns:
        extra = policy(); msgs = [{"role": "system", "content": agent_sys1 + extra}, {"role": "user", "content": "(The conversation starts now.)"}] + GC.roles(D, "Agent")
        q = ask(msgs)[0]; D.append({"Agent": q})
        if G.FAREWELL1 in q: phase1_done = True; break
        D.append({"Client": ask([{"role": "system", "content": client_sys(Pr["p1_client_answer"])}] + GC.roles(D, "Client"))[0]})
    flags["p1_ended_by_agent"] = phase1_done
    if not phase1_done: flags["turn_cap_reached"] = True
    else:
        if not in_p3:
            one = lambda tpl: ask([{"role": "system", "content": tpl}])[0]
            gen["pd_summary"] = one(Pr["p2_problem_summary"].replace("{problem_description}", statement)); gen["summary"] = one(Pr["p2_conversation_summary"].replace("{dialogue_messages}", str(D)))
            gen["missing"] = one(Pr["p2_missing_information"].replace("{summary}", gen["summary"]).replace("{pd_summary}", gen["pd_summary"])); flags["p3_start"] = len(D)
        agent_sys3 = Pr["p3_agent_question"].replace("{missed_information}", gen["missing"])
        while n_agent() < max_turns:
            extra = policy(); msgs = [{"role": "system", "content": agent_sys3 + extra}] + GC.roles(D, "Agent")
            if msgs[-1]["role"] == "assistant": msgs.append({"role": "user", "content": "(Please continue.)"})
            q = ask(msgs)[0]; D.append({"Agent": q})
            if G.FAREWELL3 in q: break
            D.append({"Client": ask([{"role": "system", "content": client_sys(Pr["p3_client_answer"])}] + GC.roles(D, "Client"))[0]})
        flags["p3_ended_by_agent"] = any(G.FAREWELL3 in m.get("Agent", "") for m in D)
        if n_agent() >= max_turns and not flags["p3_ended_by_agent"]: flags["turn_cap_reached"] = True
    flags["clarify_decisions"] = sum(x["decision"] == "CLARIFY" for x in log); flags["clarify_suppressed"] = sum(x["decision"].startswith("CLARIFY_SUPPRESSED") for x in log)
    return D, gen, flags, log, inputs


def mock_judge(msgs):
    bad = len(msgs[-1]["content"]) % 2
    return json.dumps({"case_id": "x", "decision": "CLARIFY" if bad else "ACCEPT", "confidence": "LOW", "rationale": "mock reason"}), {}, "mock"


# ------------------------------------------------------------------ validation (existing v2/v2.1 rules + policy-specific checks; nothing existing is changed)
def validate_policy_pair(rec, base, meta, orig, version):
    vrec = {k: v for k, v in rec.items() if k not in ("policy_log", "judge_inputs")}; vrec["config"] = dict(rec["config"], judge_or_policy_used=False)
    val = (V21.validate_clean_v2_1 if version == "v2.1" else V2.validate_clean_v2)(vrec, base, meta, orig)
    checks = [c for c in val["checks"] if not c["check"].startswith("no judge, Prompt 2 or policy activated")]          # replaced by the policy checks below
    chk = lambda name, ok, detail="", sev="FAIL": checks.append(dict(check=name, result="PASS" if ok else sev, detail=detail))
    CD, BD, mi = rec["dialogue"], base["dialogue"], rec["target_message_index"]; na = sum("Agent" in m for m in CD[:mi]); cfg = rec["config"]
    chk("[policy] frozen Prompt B2, judge model, clarify-once and open-client prompt equal the erroneous arm", cfg["policy_prompt_sha256"] == base.get("prompt_B_sha256") and cfg["model"] == base.get("model") and cfg["judge_model"] == base.get("judge_model") and cfg["clarify_once"] is base.get("clarify_once") is True and cfg["client_prompt"] == base.get("client_prompt"), json.dumps({k: cfg[k] for k in ("policy_prompt", "judge_model", "clarify_once", "client_prompt")}))
    nl = [x for x in rec["policy_log"] if x["after_agent_turn"] >= na]; chk("[policy] Prompt B decision logged immediately after the clean target answer", bool(nl) and nl[0]["after_agent_turn"] == na and nl[0]["decision"] in ("CLARIFY", "ACCEPT"), f"{nl[0]['decision'] if nl else None}", "REVIEW")
    bl = {x["after_agent_turn"]: x for x in base["policy_log"]}; chk("[policy] erroneous-side Prompt B decision available", na in bl and bl[na]["decision"] in ("CLARIFY", "ACCEPT"), f"{bl.get(na, {}).get('decision')}")
    chk("[policy] prefix policy log identical to the erroneous arm", [x for x in rec["policy_log"] if x["after_agent_turn"] < na] == [x for x in base["policy_log"] if x["after_agent_turn"] < na], "")
    bad = []
    for x in rec["judge_inputs"]:
        try:
            body = json.loads(x["judge_input"][x["judge_input"].find('{"case_id"'):x["judge_input"].rfind("}") + 1])
            if set(body) != JUDGE_KEYS: bad.append((x["after_agent_turn"], "keys"))
        except Exception: bad.append((x["after_agent_turn"], "unparsable"))
        if orig in x["judge_input"] or meta["erroneous_statement"] in x["judge_input"]: bad.append((x["after_agent_turn"], "statement"))
    chk("[policy] Prompt B inputs contain only the dialogue fields (no statement, label or metadata)", not bad, str(bad))
    try:
        ej = json.loads(GB.case_json(rec["conv_id"], na, BD[:mi + 1])); cj = json.loads(GB.case_json(rec["conv_id"], na, CD[:mi + 1]))
        chk("[policy] judge input at the target differs only in the target answer", ej["dialogue_so_far"] == cj["dialogue_so_far"] and ej["agent_question"] == cj["agent_question"] and ej["user_answer_to_evaluate"] != cj["user_answer_to_evaluate"], "")
    except Exception as e: chk("[policy] judge input at the target differs only in the target answer", False, str(e)[:80])
    status = "VALID_PAIR" if all(c["result"] == "PASS" for c in checks) else ("FAILED" if any(c["result"] == "FAIL" for c in checks) else "REVIEW")
    return dict(val, checks=checks, validation_status=status, validation_version=version + " + policy checks")


# ------------------------------------------------------------------ run
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["match", "run", "report"]); ap.add_argument("--mock", action="store_true"); ap.add_argument("--validation", default="v2.1", choices=["v2", "v2.1"]); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rate", type=float, default=4.0); ap.add_argument("--max-calls", type=int, default=0); ap.add_argument("--limit", type=int, default=None); ap.add_argument("--batch-size", type=int, default=50); ap.add_argument("--out-dir", default=None); ap.add_argument("--pilot-only", action="store_true"); a = ap.parse_args()
    P.configure(PROV, a.out_dir); OUT, BASE = P.OUT, P.BASE_DIR; models = {json.load(open(f)).get("model") for f in BASE.glob("*.json")}
    if len(models) != 1: sys.exit(f"several models {models}; refusing to guess")
    a.model = models.pop(); a.provider = _BASEPROV; V2.verify_freeze()
    if a.validation == "v2.1":
        fz = json.load(open(HERE / "results" / "study2" / "validation_v2" / "validation_v2_1_freeze.json")); h = lambda q: hashlib.sha256(Path(q).read_bytes()).hexdigest()[:32]
        if (fz["amendment_sha256"], fz["code_sha256"]) != (h(HERE / "results" / "study2" / "validation_v2" / "validation_v2_1_amendment.md"), h(HERE / "src" / "clean_validation_v2_1.py")): sys.exit("validation v2.1 differs from its frozen hashes")
    Pr, PB_sys, PB_user, psha, csha = load_policy_config(); S = P.load_sources(); OUT.mkdir(parents=True, exist_ok=True); (OUT / "conversations").mkdir(exist_ok=True); preps, manifest, bases = {}, {}, {}; hashes = P.source_hashes(S)
    for cid in S["ids"]:
        if not (BASE / f"{cid}.json").exists():  # no policy-arm dialogue exists for this case: recorded, never silently dropped
            preps[cid] = dict(eligible=False, flags=["NO_BASELINE: no erroneous policy-arm conversation exists for this case"], problem_id=CM.KEY[cid]["problem_id"], family=CM.KEY[cid]["family"], evaluator_label=S["res"][CM.KEY[cid]["problem_id"]]["label"]); manifest[cid] = P.base_manifest(S, cid, preps[cid], None); continue
        meta = P.build_meta(cid, S); bases[cid] = json.load(open(BASE / f"{cid}.json")); preps[cid] = P.prepare_clean_counterpart(bases[cid], meta, S["orig"][cid])
        if preps[cid]["eligible"]:
            extra = policy_flags(bases[cid], preps[cid])
            if extra: preps[cid]["flags"] = list(preps[cid]["flags"]) + extra; preps[cid]["eligible"] = False
        manifest[cid] = P.base_manifest(S, cid, preps[cid], meta)
    tag = "_MOCK" if a.mock else ""; ck = lambda: P.write_manifest(manifest, hashes, tag)
    ck()
    if a.cmd == "match":
        (OUT / "matching_report.md").write_text(P.summary(manifest, S, True).replace("(MOCK RUN: offline test, not model output)", "(matching only: no generation)")); print(P.summary(manifest, S, True)[:2200]); return
    cfg = dict(experiment=f"Prompt B matched clean control ({LBL})", model=a.model, judge_model=a.model, policy_prompt="B2 (prompts_v2/prompt_B2_aligned_v1.txt)", policy_prompt_sha256=psha, clarify_once=True, client_prompt="p1_client_answer_open", client_prompt_sha256=csha,
               baseline_prompt_sha256={k: sha(HERE / "prompts" / f"{k}.txt")[:16] for k in G.PROMPTS}, temperature="API default (not set), as in the policy arm", max_agent_turns=10, validation=a.validation, rate_limit_calls_per_s=a.rate, workers=a.workers, mock=a.mock, source_hashes=hashes)
    (OUT / "generation_config.json").write_text(json.dumps(cfg, indent=1))
    if a.cmd == "run" and a.max_calls <= 0 and not a.mock: sys.exit("--max-calls is required for a live run (budget guard)")
    a.max_calls = a.max_calls or 10 ** 9; rt = P.Runtime(a, S)

    def process(cid):
        prep = preps[cid]; fn = OUT / "conversations" / f"{cid}{tag}.json"; base = bases[cid]
        if fn.exists(): rec = json.load(open(fn)); rt.log(event="skip_completed", conv_id=cid)
        else:
            rt.log(event="start", conv_id=cid); t0 = time.time()
            try:
                ask = rt.ask_factory(cid); jd = mock_judge if a.mock else ask; mi = prep["target_message_index"]
                D, gen, flags, log, inputs = policy_continue(cid, S["orig"][cid], base["dialogue"][:mi], prep["target_answer_correct"], Pr, ask, jd, PB_sys, PB_user, base)
                rec = dict(prep, dialogue=D, gen=gen, gen_flags=flags, policy_log=log, judge_inputs=inputs, mock=a.mock, seconds=round(time.time() - t0, 1), config=dict(cfg, provider=_BASEPROV, judge_or_policy_used=True, client_statement="ORIGINAL (correct) statement", agent_context="dialogue only (no statement, no injection metadata)", prompt_sha256=cfg["baseline_prompt_sha256"], judge_model=a.model, policy_prompt="B2", clarify_once=True, client_prompt="p1_client_answer_open"))
                rec["config"].pop("source_hashes", None)
            except Exception as e:  # noqa: BLE001
                manifest[cid].update(generation_status=f"FAILED: {str(e)[:120]}", validation_status="NOT_VALIDATED"); rt.log(event="failed", conv_id=cid, error=str(e)[:120]); ck(); return None
            fn.write_text(json.dumps(rec)); rt.log(event="completed", conv_id=cid, seconds=rec["seconds"])
        val = validate_policy_pair(rec, base, P.build_meta(cid, S), S["orig"][cid], a.validation); (OUT / "conversations" / f"{cid}{tag}_validation.json").write_text(json.dumps(val, indent=1))
        manifest[cid].update(generation_status="OK" + (" (MOCK)" if a.mock else ""), validation_status=val["validation_status"], failed_checks=[c["check"] for c in val["checks"] if c["result"] != "PASS"], agent_turns_clean=val["agent_turns_clean"], agent_turns_erroneous=val["agent_turns_erroneous"], clean_conversation_file=str(fn.relative_to(HERE)))
        ck(); return val

    if a.cmd == "report":
        for cid in S["ids"]:
            f = OUT / "conversations" / f"{cid}{tag}.json"
            if f.exists(): process(cid)
    else:
        el = [c for c in S["ids"] if preps[c]["eligible"]]; pilot = []
        for fam in ("DIRECTION", "SIGN", "UNIT_SCALE", "SWAP", "NUMERIC"):
            c = next((c for c in el if preps[c]["family"] == fam), None)
            if c: pilot.append(c)
        print("== PILOT", pilot); vs = [process(c) for c in pilot]
        L = [f"# Pilot validation report (5 eligible {LBL} policy-arm cases, one per error family" + (", MOCK: offline test, not model output" if a.mock else "") + ")", "", f"Validation: {a.validation} + policy checks. Pilot cases: {', '.join(pilot)}.", ""]
        for c, v in zip(pilot, vs):
            rec = json.load(open(OUT / "conversations" / f"{c}{tag}.json")) if v is not None else None; L.append(f"## {c} ({preps[c]['family']})"); L.append("")
            if v is None: L += ["Generation failed; see execution_log.jsonl.", ""]; continue
            mi = preps[c]["target_message_index"]; L += [f"- Status: **{v['validation_status']}**; target message index {mi}; erroneous answer: {preps[c]['target_answer_erroneous'][:160]!r}", f"- Clean answer: {preps[c]['target_answer_correct'][:160]!r}",
                  f"- Prompt B decision on the erroneous answer: {[x['decision'] for x in bases[c]['policy_log'] if x['after_agent_turn'] == sum('Agent' in m for m in bases[c]['dialogue'][:mi])]}; on the clean answer: {[x['decision'] for x in rec['policy_log'] if x['after_agent_turn'] == sum('Agent' in m for m in rec['dialogue'][:mi])]}", ""]
            L += [f"  - {x['result']}: {x['check']}" for x in v["checks"]]; L.append("")
        (OUT / f"pilot_validation_report{tag}.md").write_text("\n".join(L) + "\n")
        _ok = ("VALID_PAIR", "REVIEW") if os.environ.get("PB_PILOT_ALLOW_REVIEW") == "1" else ("VALID_PAIR",)  # documented gate deviation (Gemini): REVIEW tolerated, INVALID still blocks
        if any(v is None or v["validation_status"] not in _ok for v in vs):
            print("PILOT DID NOT PASS; batch not started."); [print(c, None if v is None else [x["check"] for x in v["checks"] if x["result"] != "PASS"]) for c, v in zip(pilot, vs)]; return
        print("pilot passed all checks (5/5 valid pairs)")
        if a.pilot_only: print("pilot-only run: stopping here (re-run without --pilot-only to continue the batch)"); return
        todo = [c for c in el if c not in pilot][: a.limit]; done = 0
        for i in range(0, len(todo), a.batch_size):
            chunk = todo[i:i + a.batch_size]
            with ThreadPoolExecutor(max_workers=a.workers) as ex: list(ex.map(process, chunk))
            done += len(chunk); print(f"batch progress: {done}/{len(todo)} eligible conversations processed (calls so far {rt.calls})", flush=True)
            if rt.stop.is_set(): print("stopped (quota or call cap); re-run the same command to resume"); break
    vr = {cid: dict(status=m.get("validation_status"), failed_checks=m.get("failed_checks")) for cid, m in manifest.items() if m.get("validation_status")}
    (OUT / f"validation_report{tag}.json").write_text(json.dumps(vr, indent=1)); (OUT / f"summary_report{tag}.md").write_text(P.summary(manifest, S, a.mock)); ck(); print((OUT / f"summary_report{tag}.md").read_text()[:1500])


if __name__ == "__main__":
    main()

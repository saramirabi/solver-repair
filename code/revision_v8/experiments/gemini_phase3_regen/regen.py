"""Phase-aware regeneration of the 11 Gemini baseline pairs (see PROTOCOL.md). Read-only on every existing file; writes only here.
Key from the environment (GEMINI_API_KEY) only; never logged. --dry-run: no network. Resumable."""
import argparse, copy, json, os, sys, time
from pathlib import Path
CG = Path("experiments/conversation_generation"); sys.path.insert(0, str(CG / "src"))
import clean_pipeline as P, clean_matched as CM, clean_validation_v2_1 as V21, generate as G, generate_chat as GC   # noqa: E402
HERE = Path(__file__).resolve().parent; OUT = HERE / "conversations"; S2 = CG / "results" / "study2"; MODEL = "gemini-3.1-flash-lite"; COPIED = "summaries generated from the clean dialogue"
def targets():
    M = [json.loads(l) for l in open(S2 / "gemini_baseline_clean" / "pairing_manifest.jsonl")]
    return [m["original_conversation_id"] for m in M if any(c.startswith("prefix roles alternate") for c in (m.get("failed_checks") or []))]
def continue_p3(statement, prefix, clean_answer, base, Pr, ask, max_turns=10):
    assert any(G.FAREWELL1 in m.get("Agent", "") for m in prefix), "target is not after the phase-1 farewell"
    D = copy.deepcopy(prefix) + [{"Client": clean_answer}]; n_agent = lambda: sum("Agent" in m for m in D)
    gen = copy.deepcopy(base["gen"]); flags = dict(p1_ended_by_agent=True, p3_start=base["flags"]["p3_start"]); client_sys = lambda tpl: tpl.replace("{problem_description}", statement)
    agent_sys3 = Pr["p3_agent_question"].replace("{missed_information}", gen["missing"])
    while n_agent() < max_turns:
        msgs = [{"role": "system", "content": agent_sys3}] + GC.roles(D, "Agent")
        if msgs[-1]["role"] == "assistant": msgs.append({"role": "user", "content": "(Please continue.)"})
        q = ask(msgs)[0]; D.append({"Agent": q})
        if G.FAREWELL3 in q: break
        D.append({"Client": ask([{"role": "system", "content": client_sys(Pr["p3_client_answer"])}] + GC.roles(D, "Client"))[0]})
    flags["p3_ended_by_agent"] = any(G.FAREWELL3 in m.get("Agent", "") for m in D)
    if n_agent() >= max_turns and not flags["p3_ended_by_agent"]: flags["turn_cap_reached"] = True
    return D, gen, flags
def validate(rec, base, meta, orig):
    val = V21.validate_clean_v2_1(rec, base, meta, orig)
    for c in val["checks"]:
        if c["check"].startswith(COPIED): c["result"] = "NOT_APPLICABLE"; c["detail"] = "phase-3 target: summaries precede the target and belong to the identical prefix (PROTOCOL.md)"
    bad = [c for c in val["checks"] if c["result"] not in ("PASS", "NOT_APPLICABLE")]
    val["validation_status"] = "VALID_PAIR" if not bad else ("FAILED" if any(c["result"] == "FAIL" for c in bad) else "REVIEW"); val["failed_checks"] = [c["check"] for c in bad]; return val
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--max-calls", type=int, default=300); a = ap.parse_args()
    fz = json.load(open(S2 / "validation_v2" / "validation_v2_1_freeze.json")); import hashlib; h = lambda q: hashlib.sha256(Path(q).read_bytes()).hexdigest()[:32]
    if (fz["amendment_sha256"], fz["code_sha256"]) != (h(S2 / "validation_v2" / "validation_v2_1_amendment.md"), h(CG / "src" / "clean_validation_v2_1.py")): sys.exit("validation v2.1 differs from its frozen hashes")
    P.configure("gemini"); S = P.load_sources(); Pr = G.load_prompts(); ids = targets(); OUT.mkdir(exist_ok=True)
    print(f"{len(ids)} target pairs: {ids}")
    if a.dry_run:
        for cid in ids:
            old = json.load(open(S2 / "gemini_baseline_clean" / "conversations" / f"{cid}.json")); base = json.load(open(CG / "private" / "Gemini_output" / f"{cid}.json")); mi = old["target_message_index"]
            print(cid, "target index", mi, "agent turns in prefix", sum("Agent" in m for m in base["dialogue"][:mi]), "after farewell", any(G.FAREWELL1 in m.get("Agent", "") for m in base["dialogue"][:mi]), "p3_start", base["flags"].get("p3_start"))
        return
    key = os.environ.get("GEMINI_API_KEY")
    if not key: sys.exit("set GEMINI_API_KEY in your environment first; keys are never read from files or arguments")
    n = {"c": 0}
    def ask(msgs):
        for attempt in range(4):
            if n["c"] >= a.max_calls: raise RuntimeError("call cap reached")
            n["c"] += 1
            try:
                out = GC.chat_gemini(msgs, MODEL, key)
                if out[0].strip(): return out
            except Exception as e:  # noqa: BLE001
                if "402" in str(e) or "401" in str(e) or "FATAL_QUOTA" in str(e): raise
                time.sleep(2 ** attempt)
        raise RuntimeError("no reply after retries")
    log = open(HERE / "execution_log.jsonl", "a")
    for cid in ids:
        fn = OUT / f"{cid}.json"
        if fn.exists(): continue
        old = json.load(open(S2 / "gemini_baseline_clean" / "conversations" / f"{cid}.json")); base = json.load(open(CG / "private" / "Gemini_output" / f"{cid}.json")); mi = old["target_message_index"]; t0 = time.time()
        try: D, gen, flags = continue_p3(S["orig"][cid], base["dialogue"][:mi], old["target_answer_correct"], base, Pr, ask)
        except Exception as e:  # noqa: BLE001
            log.write(json.dumps(dict(event="failed", conv_id=cid, error=str(e)[:120], t=time.strftime("%Y-%m-%dT%H:%M:%S"))) + "\n"); log.flush(); print(cid, "FAILED", str(e)[:100]); 
            if "402" in str(e) or "401" in str(e): break
            continue
        rec = {k: v for k, v in old.items() if k not in ("dialogue", "gen", "gen_flags", "seconds", "config")}
        rec.update(dialogue=D, gen=gen, gen_flags=flags, seconds=round(time.time() - t0, 1), mock=False, config=dict(old["config"], continuation="phase-aware: phase 3 resumed with the original summaries (revision_v8, PROTOCOL.md)", regenerated=time.strftime("%Y-%m-%dT%H:%M:%S")))
        fn.write_text(json.dumps(rec)); val = validate(rec, base, P.build_meta(cid, S), S["orig"][cid]); (OUT / f"{cid}_validation.json").write_text(json.dumps(val, indent=1))
        log.write(json.dumps(dict(event="completed", conv_id=cid, status=val["validation_status"], failed=val["failed_checks"], t=time.strftime("%Y-%m-%dT%H:%M:%S"))) + "\n"); log.flush(); print(cid, val["validation_status"], val["failed_checks"])
    done = sum((OUT / f"{c}.json").exists() for c in ids); print(f"{done}/{len(ids)} regenerated; calls {n['c']}"); print("Done." if done == len(ids) else "NOT FINISHED: re-run the same command to resume")
if __name__ == "__main__":
    main()

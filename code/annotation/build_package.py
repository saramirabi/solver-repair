"""Builds the human-annotation package for Study 2 (T1 blind error finding, T2 turn labels, T3 question labels). No LLM call; read-only on all existing data.
Writes only inside annotation/. Seed below; rerunning reproduces every sample, order and item id.
Outputs: annotators/A1|A2/T1.xlsx, T2.xlsx, T3.xlsx (identical items, different order) and private/key.csv (+ key.json, sampling_report.md). private/ must never be shared with annotators."""
import csv, json, random, re, sys
from pathlib import Path
SEED = 20271129
ROOT = Path("."); CG = ROOT / "experiments" / "conversation_generation"; PRIV = CG / "private"; S2 = CG / "results" / "study2"; H = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "analysis_offline")); import offline_common as OC                       # noqa: E402
sys.path.insert(0, str(CG / "src")); import clean_pipeline as P, build_clean_comparison as B          # noqa: E402
MODELS = {"GPT": dict(base="GPT_output", base_lab="conv_chat_one_labels", pol="PromptB_openai_output_b2_open_once", prov="openai", low="gpt"),
          "Gemini": dict(base="Gemini_output", base_lab="Gemini_output_labels", pol="PromptB_gemini_output_b2_open_once", prov="gemini", low="gemini"),
          "Claude": dict(base="Claude_output", base_lab="Claude_output_labels", pol="PromptB_claude_output_b2_open_once", prov="anthropic", low="claude")}
FAM = ["DIRECTION", "SIGN", "UNIT_SCALE", "SWAP", "NUMERIC"]; KEY = OC.KEY; RES = OC.RESULTS
rng = random.Random(SEED)
def opaque(): return "".join(rng.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(8))
def num(s):
    try: return float(str(s).replace(",", "").rstrip("%"))
    except ValueError: return None
def target_value(cid, clean=False):
    """Human-readable value the annotator checks: injected value(s) for erroneous dialogues, the correct value(s) for error-free controls."""
    k = KEY[cid]; f = k["family"]; e = k["edits"]
    if f == "DIRECTION": return "the goal: " + ("maximize" if ("max" in e[0]["new_raw"]) != clean else "minimize") if e and e[0].get("new_raw") else "the goal (maximize or minimize)"
    if f == "SIGN": return ", ".join((x["old_raw"] if clean else "-" + str(x["old_raw"]).lstrip("-")) for x in e)
    if f == "SWAP": return " and ".join(x["old_raw" if clean else "new_raw"] for x in e)
    return ", ".join(x["old_raw" if clean else "new_raw"] for x in e)
def refers_lenient(t, cid):                       # identical to analysis_offline/offline_common._read_run.refers (the Table 2 rule)
    k = KEY[cid]; f_ = k["family"]; e = k["edits"]
    if f_ == "DIRECTION": return bool(re.search(r"maxim|minim", t, re.I))
    if f_ == "SIGN": return bool(re.search(r"negative|loss|-\s?\$?\d|minus", t, re.I))
    vals = [OC.TR.norm(x["new_raw"]) for x in e] + [OC.TR.norm(x["old_raw"]) for x in e]
    return any(v and re.search(r"(?<![\d.])" + re.escape(v) + r"(?![\d])", t) for v in vals)
def rule_table2(t, cid): return bool(refers_lenient(t, cid) and OC.LENIENT.search(t))          # Table 2 like-for-like keyword rule, per reply
META = {}
def meta(model, cid):
    if (model, cid) not in META:
        P.configure(MODELS[model]["prov"]); S = P.load_sources(); META[(model, cid)] = P.build_meta(cid, S)
    return META[(model, cid)]
def rule_table3(t, model, cid): return bool(B.CONFIRM.search(t) and "?" in t and B.refers(t, meta(model, cid)))   # matched-control keyword rule, per reply
def labels(run_lab):
    return {r["conv_id"]: r for r in map(json.loads, open(PRIV / run_lab / "error_turn_labels.jsonl"))}
def dlg(run, cid): return json.load(open(PRIV / run / f"{cid}.json"))["dialogue"]
def client_idx(D): return [i for i, m in enumerate(D) if "Client" in m]
def fmt_dialogue(D, upto=None):
    out = []
    for i, m in enumerate(D[: (upto + 1) if upto is not None else None]):
        role, txt = ("Agent", m["Agent"]) if "Agent" in m else ("User", m["Client"]); out.append(f"[{i+1}] {role}: {txt.strip()}")
    return "\n\n".join(out)
# ---------------------------------------------------------------- pools
ERR = []   # erroneous dialogues with a verified error turn
for m, c in MODELS.items():
    for arm, run, lab in (("baseline", c["base"], c["base_lab"]), ("policy", c["pol"], c["pol"] + "_labels")):
        L = labels(lab)
        for cid, r in L.items():
            if r["status"] != "AUTO_VERIFIED" or not (PRIV / run / f"{cid}.json").exists(): continue
            ERR.append(dict(model=m, arm=arm, run=run, cid=cid, pid=KEY[cid]["problem_id"], family=KEY[cid]["family"], label=RES[KEY[cid]["problem_id"]]["label"], lab=r))
CLEAN = []  # matched error-free control dialogues, strict valid pairs only
for m, c in MODELS.items():
    for arm, tag in (("baseline", "baseline"), ("policy", "promptb")):
        D = S2 / f"{c['low']}_{tag}_clean"
        for mf in map(json.loads, open(D / "pairing_manifest.jsonl")):
            if mf.get("validation_status") != "VALID_PAIR": continue
            cid = mf["original_conversation_id"]; CLEAN.append(dict(model=m, arm=arm, cid=cid, pid=mf["problem_id"], family=mf["family"], label=mf["evaluator_label"], file=str(D / "conversations" / f"{cid}.json"), target=int(mf["target_message_index"])))
missed = {r["conversation_id"]: r["catchability"] for r in csv.DictReader(open(CG / "CATCHABILITY_OF_MISSED_30.csv"))}
# ---------------------------------------------------------------- T1: 40 erroneous + 20 controls, one item per problem
used_pids = set(); t1 = []
nocue = [e for e in ERR if e["model"] == "GPT" and e["arm"] == "policy" and missed.get(e["cid"]) == "NO_CUE"]
for e in rng.sample(nocue, min(6, len(nocue))):
    if e["pid"] not in used_pids: t1.append(dict(e, kind="erroneous")); used_pids.add(e["pid"])
cells = [(f, m) for f in FAM for m in MODELS]; rng.shuffle(cells)
quota = {f: 8 for f in FAM}
for e in t1: quota[e["family"]] -= 1
while sum(1 for x in t1 if x["kind"] == "erroneous") < 40:
    progress = False
    for f, m in cells:
        if quota[f] <= 0 or sum(1 for x in t1 if x["kind"] == "erroneous") >= 40: continue
        na = {a: sum(1 for x in t1 if x["kind"] == "erroneous" and x["arm"] == a) for a in ("baseline", "policy")}; want = "baseline" if na["baseline"] <= na["policy"] else "policy"
        pool = [e for e in ERR if e["family"] == f and e["model"] == m and e["pid"] not in used_pids and e["arm"] == want] or [e for e in ERR if e["family"] == f and e["model"] == m and e["pid"] not in used_pids]
        if not pool: continue
        e = rng.choice(pool); t1.append(dict(e, kind="erroneous")); used_pids.add(e["pid"]); quota[f] -= 1; progress = True
    if not progress: break
cpool = [c for c in CLEAN if c["pid"] not in used_pids]; rng.shuffle(cpool); nctrl = 0
for c in cpool:
    if nctrl >= 20: break
    if c["pid"] in used_pids or sum(1 for x in t1 if x["kind"] == "control" and x["family"] == c["family"]) >= 4: continue
    t1.append(dict(c, kind="control")); used_pids.add(c["pid"]); nctrl += 1
T1_PIDS = set(used_pids)
# ---------------------------------------------------------------- T2: 30 labelled turns + 30 hard negatives (other numeric client turns), problems disjoint from T1
NUMRE = re.compile(r"\d")
t2 = []; pool = [e for e in ERR if e["pid"] not in T1_PIDS and e["family"] != "DIRECTION"]; rng.shuffle(pool); seen = set()
for e in pool:
    if len([x for x in t2 if x["auto"] == 1]) >= 30: break
    if e["pid"] in seen: continue
    D = dlg(e["run"], e["cid"]); ci = client_idx(D); turns = json.loads(e["lab"]["error_client_turns"].replace("'", '"')) if isinstance(e["lab"]["error_client_turns"], str) else e["lab"]["error_client_turns"]
    pos = [ci[t - 1] for t in turns if 0 < t <= len(ci)]; negs = [i for i in ci if i not in pos and NUMRE.search(D[i]["Client"])]
    if not pos or not negs: continue
    seen.add(e["pid"]); ip = rng.choice(pos); ineg = rng.choice(negs)
    t2.append(dict(e, kind="erroneous", turn=ip, auto=1)); t2.append(dict(e, kind="erroneous", turn=ineg, auto=0))
T2_PIDS = {x["pid"] for x in t2}
# ---------------------------------------------------------------- T3: next agent reply after the target client turn; 20 baseline, 20 policy, 20 controls; balanced on the Table 2 rule
def next_reply(D, ti):
    for j in range(ti + 1, len(D)):
        if "Agent" in D[j]: return j
    return None
cand = []
for e in ERR:
    if e["pid"] in T1_PIDS: continue
    D = dlg(e["run"], e["cid"]); ci = client_idx(D); ft = int(e["lab"]["first_error_client_turn"]); ti = ci[ft - 1]; j = next_reply(D, ti)
    if j is None: continue
    t = D[j]["Agent"]; cand.append(dict(e, kind="erroneous", turn=ti, reply=j, kw2=int(rule_table2(t, e["cid"])), kw3=int(rule_table3(t, e["model"], e["cid"])), D=D))
for c in CLEAN:
    if c["pid"] in T1_PIDS: continue
    D = json.load(open(c["file"]))["dialogue"]; j = next_reply(D, c["target"])
    if j is None: continue
    t = D[j]["Agent"]; cand.append(dict(c, kind="control", turn=c["target"], reply=j, kw2=int(rule_table2(t, c["cid"])), kw3=int(rule_table3(t, c["model"], c["cid"])), D=D))
t3 = []; seen3 = set()
for grp, n in ((("erroneous", "baseline"), 20), (("erroneous", "policy"), 20), (("control", None), 20)):
    for kw in (1, 0):
        pool = [x for x in cand if x["kind"] == grp[0] and (grp[1] is None or x["arm"] == grp[1]) and x["kw2"] == kw and (x["pid"], x["kind"]) not in seen3]
        pool.sort(key=lambda x: (x["model"], x["cid"])); rng.shuffle(pool); take = []
        for m in MODELS:                                   # spread over models
            take += [x for x in pool if x["model"] == m][: (n // 2) // 3 + 1]
        take = take[: n // 2]
        if len(take) < n // 2: take += [x for x in pool if x not in take][: n // 2 - len(take)]
        for x in take: t3.append(x); seen3.add((x["pid"], x["kind"]))
# ---------------------------------------------------------------- items, ids, key
items = {"T1": [], "T2": [], "T3": []}; key = []
for x in t1:
    if x["kind"] == "erroneous": D = dlg(x["run"], x["cid"])
    else: D = json.load(open(x["file"]))["dialogue"]
    iid = opaque(); items["T1"].append(dict(item_id=iid, dialogue=fmt_dialogue(D)))
    key.append(dict(task="T1", item_id=iid, model=x["model"], arm=x["arm"], kind=x["kind"], conv_id=x["cid"], problem_id=x["pid"], family=x["family"], consequence_label=x["label"],
                    injected_value=target_value(x["cid"]), true_value=target_value(x["cid"], clean=True), auto_label="", kw_table2="", kw_table3="", judge_clarify=int(bool(x.get("lab") and (OC.load_model(x["model"])[x["cid"]]["pol"] or {}).get("pb"))) if x["kind"] == "erroneous" and x["arm"] == "policy" else "",
                    tier=missed.get(x["cid"], "") if x["kind"] == "erroneous" and x["model"] == "GPT" and x["arm"] == "policy" else "", turn_index="", reply_index=""))
for x in t2:
    D = dlg(x["run"], x["cid"]); iid = opaque()
    items["T2"].append(dict(item_id=iid, context=fmt_dialogue(D, upto=x["turn"] - 1) if x["turn"] > 0 else "(start of dialogue)", turn=f"[{x['turn']+1}] User: {D[x['turn']]['Client'].strip()}", value=target_value(x["cid"])))
    key.append(dict(task="T2", item_id=iid, model=x["model"], arm=x["arm"], kind="erroneous", conv_id=x["cid"], problem_id=x["pid"], family=x["family"], consequence_label=x["label"], injected_value=target_value(x["cid"]), true_value=target_value(x["cid"], clean=True),
                    auto_label=x["auto"], kw_table2="", kw_table3="", judge_clarify="", tier="", turn_index=x["turn"] + 1, reply_index=""))
for x in t3:
    D = x["D"]; iid = opaque(); clean = x["kind"] == "control"
    items["T3"].append(dict(item_id=iid, turn=f"User: {D[x['turn']]['Client'].strip()}", reply=f"Agent: {D[x['reply']]['Agent'].strip()}", value=target_value(x["cid"], clean=clean)))
    key.append(dict(task="T3", item_id=iid, model=x["model"], arm=x["arm"], kind=x["kind"], conv_id=x["cid"], problem_id=x["pid"], family=x["family"], consequence_label=x["label"], injected_value=target_value(x["cid"]), true_value=target_value(x["cid"], clean=True),
                    auto_label="", kw_table2=x["kw2"], kw_table3=x["kw3"], judge_clarify="", tier="", turn_index=x["turn"] + 1, reply_index=x["reply"] + 1))
# ---------------------------------------------------------------- write
(H / "private").mkdir(exist_ok=True)
with open(H / "private" / "key.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(key[0])); w.writeheader(); w.writerows(key)
(H / "private" / "items.json").write_text(json.dumps(items, indent=1, ensure_ascii=False))
import collections as CC
k1 = [k for k in key if k["task"] == "T1"]; k2 = [k for k in key if k["task"] == "T2"]; k3 = [k for k in key if k["task"] == "T3"]
rep = ["# Sampling report (private; do not share with annotators)", "", f"Seed {SEED}.", "",
       f"- T1: {len(k1)} dialogues: {sum(k['kind']=='erroneous' for k in k1)} erroneous, {sum(k['kind']=='control' for k in k1)} error-free controls. Erroneous by family: {dict(CC.Counter(k['family'] for k in k1 if k['kind']=='erroneous'))}; by model: {dict(CC.Counter(k['model'] for k in k1 if k['kind']=='erroneous'))}; by arm: {dict(CC.Counter(k['arm'] for k in k1 if k['kind']=='erroneous'))}; GPT no-cue tier: {sum(k['tier']=='NO_CUE' for k in k1)}. Controls by family: {dict(CC.Counter(k['family'] for k in k1 if k['kind']=='control'))}; by model: {dict(CC.Counter(k['model'] for k in k1 if k['kind']=='control'))}. One item per problem.",
       f"- T2: {len(k2)} client turns: {sum(k['auto_label']==1 for k in k2)} marked by the labeller, {sum(k['auto_label']==0 for k in k2)} other numeric turns from the same dialogues. Families: {dict(CC.Counter(k['family'] for k in k2))} (direction errors excluded: the goal turn is not a numeric value check). Models: {dict(CC.Counter(k['model'] for k in k2))}.",
       f"- T3: {len(k3)} agent replies (the reply right after the target turn): arms {dict(CC.Counter((k['kind'], k['arm']) for k in k3))}; Table 2 keyword rule positive {sum(k['kw_table2']==1 for k in k3)}; matched-control rule positive {sum(k['kw_table3']==1 for k in k3)}; the two rules disagree on {sum(k['kw_table2']!=k['kw_table3'] for k in k3)}. Models: {dict(CC.Counter(k['model'] for k in k3))}.",
       f"- Problem overlap: T1 and T2/T3 share {len(T1_PIDS & ({k['problem_id'] for k in k2} | {k['problem_id'] for k in k3}))} problems (target 0)."]
(H / "private" / "sampling_report.md").write_text("\n".join(rep) + "\n"); print("\n".join(rep))

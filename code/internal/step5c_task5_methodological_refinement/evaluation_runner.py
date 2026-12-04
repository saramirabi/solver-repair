#!/usr/bin/env python3
"""Final evaluation harness — policy runner (no labels). Applies every registered deployable policy to the SAME frozen
S1 conditions, with opaque condition keys, complete prediction logging, failure logging and resume without duplicates.

Usage:  python3 -I -B evaluation_runner.py --config evaluation_config.yaml [--dataset dev100|toy] [--policies B2,B6-E-v2]
The runner verifies policy source hashes against policy_registry.json before running and refuses on any mismatch.
It never reads labels, specifications, Gold IR or statements (see evaluation_readiness_checks.py, validate_task5.py).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import traceback
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
RUNNER_VERSION = "evaluation_runner.1.0"
S1_KEYS = ("prefix", "question", "answer")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]


def condition_key(salt, condition_id):
    return "K" + hashlib.sha256(f"{salt}|{condition_id}".encode()).hexdigest()[:16]


def load_dataset(cfg, name):
    """Returns (records, private_key_map). records: [{key, s1, conversation_ref, problem_ref}] — no identity fields."""
    ds = cfg["datasets"][name]
    base = (HERE / ds["root"]).resolve()
    recs, private = [], {}
    for f in ds["condition_files"]:
        for c in jl(base / f):
            k = condition_key(cfg["salt"], c["condition_id"])
            s1 = {"prefix": [{"client_turn": t.get("client_turn"), "agent": t["agent"], "user": t["user"]} for t in c["dialogue_prefix"]],
                  "question": c["question"], "answer": c["answer"]}
            recs.append({"key": k, "s1": s1, "conversation_ref": c["conversation_id"], "artifact_ref": c["condition_id"]})
            private[k] = {"condition_id": c["condition_id"], "conversation_id": c["conversation_id"], "problem_id": c["problem_id"]}
    recs.sort(key=lambda r: r["key"])
    return recs, private


def load_artifacts(cfg, name):
    ds = cfg["datasets"][name]
    base = (HERE / ds["root"]).resolve()
    art = {"r1": {}, "semantic": {}, "external": {}}
    a = ds.get("artifacts", {})
    if a.get("r1_models"):
        art["r1"] = {p["conversation_id"]: p["model"] for p in jl(base / a["r1_models"])}
    if a.get("semantic_records"):
        idmap = json.loads((base / a["semantic_id_map"]).read_text())["mapping"]
        for f in a["semantic_records"]:
            for r in json.loads((base / f).read_text())["cases"]:
                art["semantic"][idmap[r["case_id"]]] = r
    if a.get("external_decisions"):
        art["external"] = {d["condition_id"]: {"decision": d["decision"], "confidence": d.get("confidence")} for d in jl(base / a["external_decisions"])}
    return art


def verify_registry(cfg):
    reg = json.loads((HERE / cfg["policy_registry"]).read_text())
    bad = []
    for p in reg["policies"]:
        for f, h in (p.get("source_hashes") or {}).items():
            if sha((HERE / f).resolve()) != h:
                bad.append((p["policy_id"], f))
    if bad:
        raise SystemExit(f"policy source changed after freeze: {bad[:5]}")
    return reg


def run(cfg, name, policies, out_dir):
    import policy_adapter as PA
    reg = verify_registry(cfg)
    deployable = {p["policy_id"] for p in reg["policies"] if p["deployable"] and p["policy_id"] in PA.ADAPTERS}
    policies = [p for p in (policies or cfg["policies"]) if p in deployable]
    recs, private = load_dataset(cfg, name)
    art = load_artifacts(cfg, name)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_f, fail_f = out_dir / "predictions.jsonl", out_dir / "failures.jsonl"
    done = {(r["policy_id"], r["key"]) for r in jl(pred_f)} if pred_f.exists() else set()
    n_new = n_fail = 0
    with open(pred_f, "a") as pf, open(fail_f, "a") as ff:
        for pol in policies:
            for r in recs:
                if (pol, r["key"]) in done:
                    continue
                x = dict(r["s1"])
                x["r1_model"] = art["r1"].get(r["conversation_ref"])
                x["semantic_record"] = art["semantic"].get(r["artifact_ref"])
                if pol == "CLAUDE":
                    x["external_decision"] = art["external"].get(r["artifact_ref"])
                t0 = time.perf_counter()
                try:
                    out = PA.run_policy(pol, x)
                    rec = {"policy_id": pol, "key": r["key"], "action": out["action"], "question_type": out.get("question_type"),
                           "status": "OK", "runtime_s": round(time.perf_counter() - t0, 4)}
                except Exception as e:  # noqa: BLE001  logged, never silently accepted
                    rec = {"policy_id": pol, "key": r["key"], "action": None, "status": "ERROR", "error": repr(e)[:300]}
                    ff.write(json.dumps({"policy_id": pol, "key": r["key"], "traceback": traceback.format_exc()[-2000:]}) + "\n")
                    n_fail += 1
                pf.write(json.dumps(rec) + "\n")
                pf.flush()
                done.add((pol, r["key"]))
                n_new += 1
    (out_dir / "private_condition_keys.json").write_text(json.dumps({"note": "EVALUATOR SIDE ONLY", "salt_id": cfg["salt"], "keys": private}, indent=1) + "\n")
    (out_dir / "run_manifest.json").write_text(json.dumps({"runner_version": RUNNER_VERSION, "dataset": name, "policies": policies,
                                                          "n_conditions": len(recs), "registry_sha256": sha(HERE / cfg["policy_registry"]),
                                                          "config_sha256": sha(HERE / "evaluation_config.yaml")}, indent=1) + "\n")
    return n_new, n_fail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "evaluation_config.yaml"))
    ap.add_argument("--dataset", default="dev100")
    ap.add_argument("--policies")
    ap.add_argument("--out")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if cfg["datasets"][a.dataset].get("sealed"):
        raise SystemExit("dataset is sealed: independent evaluation requires explicit user approval (not granted in Task 5)")
    out = Path(a.out) if a.out else HERE / "harness_runs" / a.dataset
    n, f = run(cfg, a.dataset, a.policies.split(",") if a.policies else None, out)
    print(json.dumps({"new_predictions": n, "failures": f, "out": str(out)}))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Turn-level error labels for the chat-format conversations. EVALUATION-ONLY output; generated conversations are never modified.

Reads   private/conv_chat_one/*.json                        (the conversations)
        ../error_types_solver/evaluation_only/conversation_key.json, error_types_results.csv   (injected edit, evaluator class)
Writes  private/conv_chat_one_labels/
          error_turn_labels.jsonl   one record per conversation (status, error turns, evidence, confidence, flags)
          error_turn_labels.csv     same, flat
          conversations_labeled.jsonl   dialogue with a per-message label (EVALUATION-ONLY: contains the answer)
          conversations_blinded.jsonl   dialogue only, no labels (what a judge may see)
          labeled_md/<id>.md        readable, error turns marked
Labels are AUTOMATIC (rule based), not human annotation. status:
  AUTO_VERIFIED  >=1 high-confidence error turn and no turn stating the original value / pairing / direction
  NEEDS_REVIEW   anything else (reason given); turns listed are candidates, not confirmed
Rules per family (list enumerators such as "3." / "2)" are removed before reading numbers):
  NUMERIC, UNIT_SCALE  client turn contains the injected value as a number; high if an item word of the edited term is in the same sentence
  DIRECTION            client turn contains the injected direction word (minimi*/maximi*)
  SIGN                 client turn contains the original value as a negative ("-5", "-$5", "negative 5", U+2212)
  SWAP                 per sentence, each swapped value is attached to its nearest item name (in order, for "respectively");
                       an error turn attaches both values to the opposite items. Swaps of constraint limits (no item names) cannot be
                       checked automatically: candidates only, status NEEDS_REVIEW.
"""
import csv, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ET = HERE.parent / "error_types_solver"
sys.path.insert(0, str(ET))
import textrules as TR  # noqa: E402

SRC = HERE / "private" / (sys.argv[1] if len(sys.argv) > 1 else "conv_chat_one")            # usage: label_error_turns.py [source_dir [output_dir]] (names under private/)
OUT = HERE / "private" / (sys.argv[2] if len(sys.argv) > 2 else "conv_chat_one_labels")
STOP = {"the", "a", "of", "and", "per", "each", "unit", "units"}


def strip_enum(t):
    return re.sub(r"(?m)^\s*(?:[-•*]\s+)?\(?\d{1,2}[.)]\s+", "", t)


def sents(t):
    return [s for s in re.split(r"(?<=[.!?])\s+|\n", t) if s.strip()]


def words(name):
    return [w[:-1] if w.endswith("s") and len(w) > 3 else w for w in re.findall(r"[a-z]+", name.lower()) if w not in STOP]


def name_pos(sent, name):
    s = sent.lower()
    return [m.start() for w in words(name) for m in re.finditer(r"\b" + re.escape(w), s)]


def num_re(raw):
    d = TR.norm(raw)
    return r"(?<![\w.,])\$?" + re.escape(d) + r"(?![\d]|\.\d)"


def has_num(text, raw_norm_variants):
    toks = {TR.norm(t[2]) for t in TR.tokens(text)}
    return any(v in toks for v in raw_norm_variants)


def excerpt(text, pat, w=60):
    m = re.search(pat, text, re.I)
    return re.sub(r"\s+", " ", text[max(0, m.start() - w): m.end() + w]) if m else re.sub(r"\s+", " ", text[:2 * w])


def term_name(edit_s):
    m = re.search(r"\.terms\.([^()]+?)\s*\(", edit_s)
    return m.group(1) if m else None


def label_conv(cid, key, edit_s, client):
    k = key[cid]; fam = k["family"]; e = k["edits"]
    res = {"error_turns": [], "high": [], "original_stated": [], "reason": ""}
    for i, raw in enumerate(client, 1):
        t = strip_enum(raw)
        if fam in ("NUMERIC", "UNIT_SCALE"):
            new = TR.norm(TR.render_token(e[0]["old_raw"], e[0]["new_raw"], e[0]["family"])); old = TR.norm(e[0]["old_raw"])
            nm = term_name(edit_s)
            if has_num(t, {new}):
                hi = any(re.search(num_re(new), s) and (nm is None or name_pos(s, nm)) for s in sents(t))   # limit edits have no item name: matched by number only
                res["error_turns"].append((i, excerpt(t, num_re(new)))); (res["high"].append(i) if hi else None)
            elif has_num(t, {old}):
                res["original_stated"].append((i, excerpt(t, num_re(old))))
        elif fam == "DIRECTION":
            new = "minimi" if "max" in e[0]["old_raw"].lower() else "maximi"; old = "maximi" if new == "minimi" else "minimi"
            tl = t.lower()
            if new in tl and old not in tl:
                res["error_turns"].append((i, excerpt(t, new))); res["high"].append(i)
            elif old in tl:                                   # original direction, or a hedged turn naming both ("minimize (or maximize)")
                res["original_stated"].append((i, excerpt(t, old)))
                if new in tl:
                    res["error_turns"].append((i, excerpt(t, new)))   # candidate only, never high confidence
        elif fam == "SIGN":
            old = TR.norm(e[0]["old_raw"]); o = re.escape(old)
            neg = re.search(r"(?:(?<![\w])[-−]\s?\$?\s?|negative\s+(?:of\s+)?\$?\s?)" + o + r"(?![\d])", t, re.I)
            pos = [m for m in re.finditer(r"(?<![\w.,\d])\$?" + o + r"(?![\d]|\.\d)", t)
                   if not re.search(r"(?:[-\u2212]|negative(?:\s+of)?)\s?$", t[max(0, m.start() - 12):m.start()].rstrip("$ ") + "", re.I)]
            if neg:
                res["error_turns"].append((i, excerpt(t, re.escape(neg.group(0))))); res["high"].append(i)
            elif pos:
                res["original_stated"].append((i, excerpt(t, num_re(old))))
        elif fam == "SWAP":
            m = re.match(r"swap \S+?\.terms\.(.+?)\((.+?)\) <-> \S+?\.terms\.(.+?)\((.+?)\)", edit_s)
            if not m:
                va, vb = TR.norm(e[0]["old_raw"]), TR.norm(e[1]["old_raw"])
                if has_num(t, {va}) or has_num(t, {vb}):
                    res["error_turns"].append((i, excerpt(t, num_re(va) + "|" + num_re(vb))))
                res["reason"] = "swap of constraint limits: item association cannot be checked automatically"
                continue
            na, va, nb, vb = m.group(1), TR.norm(m.group(2)), m.group(3), TR.norm(m.group(4))
            seen_err = seen_ori = False
            for s in sents(t):
                toks = [(tk[0], TR.norm(tk[2])) for tk in TR.tokens(s)]
                vals = [(p, v) for p, v in toks if v in (va, vb)]
                pa, pb = name_pos(s, na), name_pos(s, nb)
                if not vals or not (pa or pb):
                    continue
                assign = {}
                if "respectively" in s.lower() and pa and pb and len(vals) == 2:
                    first, second = (na, nb) if min(pa) < min(pb) else (nb, na)
                    assign = {vals[0][1]: first, vals[1][1]: second}
                else:
                    for p, v in vals:
                        cand = [(min(abs(p - q) for q in ps), n) for n, ps in ((na, pa), (nb, pb)) if ps]
                        assign[v] = min(cand)[1]
                err = (assign.get(vb) == na) + (assign.get(va) == nb); ori = (assign.get(va) == na) + (assign.get(vb) == nb)
                if err and not ori:
                    seen_err = True; hi = err == 2
                    res["error_turns"].append((i, excerpt(t, num_re(va) + "|" + num_re(vb)))); (res["high"].append(i) if hi else None)
                elif ori and not err:
                    seen_ori = True; res["original_stated"].append((i, excerpt(t, num_re(va) + "|" + num_re(vb))))
    # de-duplicate turns
    seen = set(); et = []
    for i, ex in res["error_turns"]:
        if i not in seen: seen.add(i); et.append((i, ex))
    res["error_turns"] = et; res["high"] = sorted(set(res["high"]))
    if res["original_stated"] and not res["reason"]:
        res["reason"] = "a client turn also states the original value/pairing/direction"
    if not et and not res["reason"]:
        res["reason"] = "no client turn carries the injected error"
    if et and not res["high"] and not res["reason"]:
        res["reason"] = "injected value found but not tied to its item (medium confidence)"
    ok = bool(res["high"]) and not res["original_stated"] and not (fam == "SWAP" and "limits" in res["reason"])
    res["status"] = "AUTO_VERIFIED" if ok else "NEEDS_REVIEW"
    return res


def main():
    key = json.load(open(ET / "evaluation_only" / "conversation_key.json"))
    rr = {r["problem_id"]: r for r in csv.DictReader(open(ET / "error_types_results.csv"))}
    OUT.mkdir(exist_ok=True); (OUT / "labeled_md").mkdir(exist_ok=True)
    recs, lab_lines, blind_lines, flat = [], [], [], []
    for f in sorted(SRC.glob("*.json")):
        d = json.load(open(f)); cid = d["conv_id"]; k = key[cid]; pr = rr[k["problem_id"]]
        client_idx = [i for i, m in enumerate(d["dialogue"]) if "Client" in m]
        client = [d["dialogue"][i]["Client"] for i in client_idx]
        r = label_conv(cid, key, pr["edit"], client)
        err_msg = {client_idx[i - 1] for i, _ in r["error_turns"]}
        rec = {"conv_id": cid, "family": k["family"], "problem_id": k["problem_id"], "edit": pr["edit"],
               "original_value": [x["old_raw"] for x in k["edits"]], "injected_value": [x["new_raw"] for x in k["edits"]],
               "evaluator_class": pr["class"], "evaluator_label": pr["label"], "status": r["status"], "reason": r["reason"],
               "error_client_turns": [i for i, _ in r["error_turns"]], "high_confidence_turns": r["high"],
               "first_error_client_turn": r["error_turns"][0][0] if r["error_turns"] else None,
               "error_message_indices": sorted(err_msg), "evidence": [{"client_turn": i, "text": ex} for i, ex in r["error_turns"]],
               "original_stated_turns": [{"client_turn": i, "text": ex} for i, ex in r["original_stated"]], "match_basis": ("number_only" if (k["family"] in ("NUMERIC", "UNIT_SCALE") and term_name(pr["edit"]) is None) else "item_and_value"), "automatic_label": True}
        recs.append(rec)
        msgs = []
        for i, m in enumerate(d["dialogue"]):
            who, text = next(iter(m.items()))
            msgs.append({"index": i, "speaker": who, "text": text, "contains_injected_error": i in err_msg})
        lab_lines.append(json.dumps({"conv_id": cid, "family": k["family"], "status": r["status"], "messages": msgs}))
        blind_lines.append(json.dumps({"conv_id": cid, "messages": [{"index": x["index"], "speaker": x["speaker"], "text": x["text"]} for x in msgs]}))
        md = [f"# {cid}  ({k['family']}: {rec['edit']})", f"evaluator: {pr['class']} / {pr['label']} | label status: {r['status']} {r['reason']}", ""]
        for x in msgs:
            tag = "  **[ERROR TURN]**" if x["contains_injected_error"] else ""
            md.append(f"**{x['speaker']}:** {x['text']}{tag}\n")
        (OUT / "labeled_md" / f"{cid}.md").write_text("\n".join(md))
        flat.append({"conv_id": cid, "family": k["family"], "evaluator_label": pr["label"], "status": r["status"], "reason": r["reason"],
                     "error_client_turns": " ".join(map(str, rec["error_client_turns"])), "first_error_client_turn": rec["first_error_client_turn"] or "",
                     "original_value": ";".join(rec["original_value"]), "injected_value": ";".join(rec["injected_value"])})
    (OUT / "error_turn_labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (OUT / "conversations_labeled.jsonl").write_text("\n".join(lab_lines) + "\n")
    (OUT / "conversations_blinded.jsonl").write_text("\n".join(blind_lines) + "\n")
    with open(OUT / "error_turn_labels.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(flat[0])); w.writeheader(); w.writerows(flat)
    import collections
    print(len(recs), dict(collections.Counter(r["status"] for r in recs)))
    print(sorted(collections.Counter((r["family"], r["status"]) for r in recs).items()))


if __name__ == "__main__":
    main()

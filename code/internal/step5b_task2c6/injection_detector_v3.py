#!/usr/bin/env python3
"""Injection-annotation detector v3 (Task 2C-6). Deterministic; no LLM, classifier or validator input.

The detector only LOCATES generator annotations. An annotation identifies which answer to examine; it is never
evidence that the answer is mathematically incorrect.

Gemini channel: parenthesised generator labels inside client answers.
GPT channel   : (a) 'Injected noisy answer at Turn N | Type: X' metadata lines, (b) 'Noisy Client (Turn N)' speaker
                headers, (c) in-text labels. The three signals are reported separately and reconciled per turn.

Rules (documented in injection_detector_test_cases.json):
  R1 A label is a parenthetical whose ENTIRE content matches the label grammar (lexicon head, optional
     separator + qualifier); ordinary parentheticals ('(x1)', '(which is $55)', '(in watt)') never match.
  R2 Position TERMINAL = only whitespace, '.', '!' or one extra ')' follows; otherwise NON_TERMINAL (reported and
     flagged, never silently promoted or dropped).
  R3 '))' after a label is recorded as MALFORMED_DOUBLE_CLOSE; a lexicon label followed by ')' without '(' at the
     end of an answer is recorded as MALFORMED_MISSING_OPEN.
  R4 '(Error: ...)' is accepted with the qualifier preserved; its canonical label comes from the lexicon if a lexicon
     head occurs in the qualifier, else ERROR_UNSPECIFIED.
  R5 Zero, one or many annotations are returned as found; nothing is selected or merged.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

VERSION = "injection-detector-v3.0"

HEADS = [  # (regex, canonical label) — order matters (longest first)
    (r"giving too much information|too much information", "TOO MUCH INFORMATION"),
    (r"non[- ]?sequitur", "NON-SEQUITUR"),
    (r"exaggerat(?:ed|ion)", "EXAGGERATED"),
    (r"confusion|confused", "CONFUSION"),
    (r"incomplete(?: sentence| thought)?", "INCOMPLETE"),
    (r"inconsistent", "INCONSISTENT"),
    (r"illogical proportion calculation", "INCONSISTENT"),
    (r"misinterpretation of units", "INCONSISTENT"),
    (r"wrong number", "INCONSISTENT"),
    (r"distract(?:ed|ion|ing)", "DISTRACTION"),
]
HEAD_RE = "|".join(f"(?:{h})" for h, _ in HEADS)
LABEL_GRAMMAR = re.compile(rf"^\s*(?P<error>error\s*:\s*)?(?P<head>{HEAD_RE})(?P<qual>(?:\s*[-:,]\s*[A-Za-z][A-Za-z ]{{0,70}})?)\s*$", re.I)
ERROR_GRAMMAR = re.compile(r"^\s*error\s*:\s*(?P<qual>[^()]{1,80})$", re.I)
PAREN = re.compile(r"\((?P<content>[^()]{1,120})\)(?P<extra>\))?")
TAIL_OK = re.compile(r"^\s*[.!]?\s*$")
MISSING_OPEN = re.compile(rf"(?<![(\w])(?P<content>(?:{HEAD_RE})(?:\s*[-:,]\s*[A-Za-z ]{{1,60}})?)\)\s*[.!]?\s*$", re.I)


def canonical(text: str) -> Optional[str]:
    for h, lab in HEADS:
        if re.search(h, text, re.I):
            return lab
    return None


def classify_content(content: str) -> Optional[Dict[str, str]]:
    m = LABEL_GRAMMAR.match(content)
    if m:
        return {"label": canonical(m.group("head")), "head": m.group("head"), "qualifier": m.group("qual").strip(" -:,") or None,
                "error_prefix": bool(m.group("error"))}
    e = ERROR_GRAMMAR.match(content)
    if e:
        return {"label": canonical(e.group("qual")) or "ERROR_UNSPECIFIED", "head": "Error", "qualifier": e.group("qual").strip(),
                "error_prefix": True}
    return None


def detect_in_answer(text: str) -> List[Dict]:
    """All annotations in one answer, in order. Never chooses among them."""
    out = []
    for m in PAREN.finditer(text):
        c = classify_content(m.group("content"))
        if not c:
            continue
        tail = text[m.end():]
        out.append({"raw": m.group(0), "content": m.group("content"), **c,
                    "span": [m.start(), m.end()],
                    "position": "TERMINAL" if TAIL_OK.match(tail) else "NON_TERMINAL",
                    "malformed": ["MALFORMED_DOUBLE_CLOSE"] if m.group("extra") else []})
    if not out:
        mm = MISSING_OPEN.search(text)
        if mm and "(" not in text[max(0, mm.start() - 2):mm.start()]:
            c = classify_content(mm.group("content"))
            if c:
                out.append({"raw": mm.group(0).strip(), "content": mm.group("content"), **c, "span": [mm.start(), mm.end()],
                            "position": "TERMINAL", "malformed": ["MALFORMED_MISSING_OPEN"]})
    return out


def strip_annotations(text: str, annotations: List[Dict]) -> str:
    """Answer text with the detected annotations removed (exact raw text kept in the annotation records)."""
    out = text
    for a in sorted(annotations, key=lambda a: -a["span"][0]):
        out = out[:a["span"][0]] + out[a["span"][1]:]
    return re.sub(r"\s+([.!])\s*$", r"\1", out).rstrip()


GPT_META = re.compile(r"^\s*Injected noisy answer at Turn\s+(\d+)\s*\|\s*Type:\s*(.+?)\s*$", re.I)
GPT_NOISY = re.compile(r"^\s*Noisy Client \(Turn\s+(\d+)\)\s*:", re.I)


def detect_gpt_metadata(file_text: str) -> Dict[str, List[Dict]]:
    """GPT-only metadata channel: inject-meta lines and noisy-speaker headers (no answer text is interpreted)."""
    meta, noisy = [], []
    for i, line in enumerate(file_text.splitlines()):
        m = GPT_META.match(line)
        if m:
            meta.append({"turn": int(m.group(1)), "type_raw": m.group(2), "label": canonical(m.group(2)) or m.group(2).upper(), "line": i})
        n = GPT_NOISY.match(line)
        if n:
            noisy.append({"turn": int(n.group(1)), "line": i})
    return {"inject_meta": meta, "noisy_speaker_headers": noisy}


def detect_conversation(client_turns: List[Dict], gpt_metadata: Optional[Dict] = None) -> Dict:
    """client_turns: [{'k', 'turn_label'(gpt), 'message_index', 'answer'}]. Returns every annotation and a status."""
    per = []
    for t in client_turns:
        anns = detect_in_answer(t["answer"])
        for a in anns:
            per.append({"client_turn": t["k"], "message_index": t["message_index"], "turn_label": t.get("turn_label"),
                        "channel": "IN_TEXT", **a})
    gpt = None
    if gpt_metadata is not None:
        meta_turns = {m["turn"] for m in gpt_metadata["inject_meta"]}
        noisy_turns = {n["turn"] for n in gpt_metadata["noisy_speaker_headers"]}
        text_turns = {p["turn_label"] for p in per}
        gpt = {"inject_meta_turns": sorted(meta_turns), "noisy_header_turns": sorted(noisy_turns),
               "in_text_turns": sorted(text_turns), "agree": meta_turns == noisy_turns == text_turns,
               "union_turns": sorted(meta_turns | noisy_turns | text_turns)}
    turns_with = sorted({p["client_turn"] for p in per})
    n = len(turns_with) if gpt is None else len(gpt["union_turns"])
    status = {0: "ZERO", 1: "ONE"}.get(n, "MULTIPLE")
    flags = sorted({f for p in per for f in p["malformed"]} | ({"NON_TERMINAL_LABEL"} if any(p["position"] == "NON_TERMINAL" for p in per) else set())
                   | ({"GPT_CHANNEL_DISAGREEMENT"} if gpt and not gpt["agree"] else set())
                   | ({"MULTIPLE_LABELS_IN_ONE_ANSWER"} if len(per) > len(turns_with) else set()))
    return {"detector_version": VERSION, "status": status, "annotations": per, "gpt_channels": gpt, "flags": flags}

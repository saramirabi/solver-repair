#!/usr/bin/env python3
"""Reads OpenAI model IDs on stdin, prints the best 'mini' text-chat model: highest version number, alias preferred over dated snapshot."""
import re, sys
ids = [l.strip() for l in sys.stdin if l.strip()]
bad = re.compile(r"audio|realtime|transcribe|tts|search|image|codex|instruct|preview|moderation|embedding|vision|deep-research|computer|whisper|oss", re.I)
cand = [i for i in ids if re.search(r"mini", i, re.I) and not bad.search(i) and not re.match(r"o\d", i)]
def ver(i):
    m = re.match(r"(?:gpt|o)-?(\d+(?:\.\d+)*)", i)
    return tuple(int(x) for x in m.group(1).split(".")) if m else (0,)
def dated(i):
    return bool(re.search(r"\d{4}-\d{2}-\d{2}", i))
cand.sort(key=lambda i: (ver(i), not dated(i), -len(i)), reverse=True)
sys.stderr.write("candidates (best first): " + ", ".join(cand[:6]) + "\n")
import os
skip = set(open(os.environ["SKIP_FILE"]).read().split()) if os.environ.get("SKIP_FILE") and os.path.exists(os.environ["SKIP_FILE"]) else set()
fam = []
alias = {c for c in cand if not dated(c)}
for c in cand:
    if dated(c) and re.sub(r"-\d{4}-\d{2}-\d{2}.*", "", c) in alias:
        continue                                   # a dated snapshot of an alias already listed
    if c in skip or any(c.startswith(x) or x.startswith(c) for x in skip):
        continue
    fam.append(c)
for c in fam[:4]:
    print(c)

"""Scans every annotator-facing file (annotators/**, ANNOTATION_GUIDELINES.md) for anything that could reveal model, arm, error family, labels, judge
decisions or internal ids. Exit code 1 on any hit."""
import re, sys, zipfile
from pathlib import Path
from openpyxl import load_workbook
H = Path(__file__).resolve().parent
CI = {"model name": r"\b(gpt|gemini|claude|haiku|opus|sonnet|openai|anthropic|llama|mistral)\b", "arm or judge": r"\b(baseline|prompt ?b|policy arm|the judge|verdict)\b",
      "injection words": r"inject|corrupt|ground truth|gold model|planted (error|value)", "path": r"/Users/|private/|conversation_generation|\.json\b"}
CS = {"internal code": r"\b(CLARIFY|ACCEPT|DIRECTION|SIGN|UNIT_SCALE|SWAP|NUMERIC|REQUIRED|NOT_REQUIRED|HARMLESS|CONSEQUENTIAL\w*|AUTO_VERIFIED|NEEDS_REVIEW|NO_CUE|WEAK_CUE)\b",
      "marker": r"\[(INJECTED|ERROR|WRONG|TARGET|CLEAN)[^\]]*\]", "internal id": r"\bG[0-9a-f]{12}\b|\b(train|test|dev)#\d+"}
hits = []
def scan(text, where, guidelines=False):
    for d, flags in ((CI, re.I), (CS, 0)):
        for name, p in d.items():
            if guidelines and name in ("arm or judge",): continue
            for m in re.finditer(p, text, flags): hits.append((where, name, text[max(0, m.start() - 40): m.end() + 40].replace("\n", " ")))
for f in sorted((H / "annotators").rglob("*.xlsx")):
    wb = load_workbook(f)
    for ws in wb.worksheets:
        scan(ws.title, f"{f.relative_to(H)}:sheet")
        for row in ws.iter_rows(values_only=True):
            for v in row:
                if isinstance(v, str): scan(v, f"{f.relative_to(H)}:{ws.title}")
    with zipfile.ZipFile(f) as z:                                       # document properties and any hidden metadata
        for n in z.namelist():
            if n.startswith("docProps/"): scan(z.read(n).decode("utf8", "ignore"), f"{f.relative_to(H)}:{n}")
    scan(f.name, f"{f.relative_to(H)}:filename")
g = H / "ANNOTATION_GUIDELINES.md"
if g.exists(): scan(g.read_text(), "ANNOTATION_GUIDELINES.md", guidelines=True)
for h in hits: print("LEAK?", h)
print(f"leak check: {len(hits)} hit(s) in {len(list((H / 'annotators').rglob('*.xlsx')))} workbooks" + (" and the guidelines" if g.exists() else ""))
sys.exit(1 if hits else 0)

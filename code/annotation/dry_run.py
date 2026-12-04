"""End-to-end test on SIMULATED annotations (random answers loosely tied to the hidden key). Writes only into dryrun/; the numbers mean nothing.
Fills copies of the annotator workbooks, runs make_adjudication.py, fills the adjudication sheets at random, runs analyse_annotation.py."""
import random, shutil, subprocess, sys
from pathlib import Path
from openpyxl import load_workbook
import sys as _s; _s.path.insert(0, str(Path(__file__).resolve().parent)); import common as C
H = C.H; DR = H / "dryrun"; shutil.rmtree(DR, ignore_errors=True); shutil.copytree(H / "annotators", DR / "annotators"); KEY = C.read_key(); rng = random.Random(7)
def sim(task, k):
    if rng.random() < 0.06: return "Unsure" if task == "T1" else "Unclear"
    if task == "T1": return "Yes" if rng.random() < (0.45 if k["kind"] == "erroneous" else 0.1) else "No"
    truth = int(k["auto_label"] if task == "T2" else k["kw_table2"]); return ("Yes" if truth else "No") if rng.random() < 0.85 else ("No" if truth else "Yes")
for ann in ("A1", "A2"):
    for task, col in C.ANSWER_COL.items():
        f = DR / "annotators" / ann / f"{task}.xlsx"; wb = load_workbook(f); ws = wb["Annotation"]
        for r in range(2, ws.max_row + 1):
            k = KEY[str(ws.cell(r, 1).value)]; ws.cell(r, col).value = sim(task, k)
            if task == "T1": ws.cell(r, 4).value = f"turn 5, value {k['injected_value']}" if rng.random() < 0.5 else "turn 3"; ws.cell(r, 5).value = "simulated"; ws.cell(r, 6).value = rng.choice([1, 2, 3])
        wb.save(f)
py = sys.executable
subprocess.run([py, "-I", "-B", str(H / "make_adjudication.py"), "--dir", str(DR)], check=True, cwd=H)
for task in ("T1", "T2", "T3"):
    f = DR / "adjudication" / f"{task}_adjudication.xlsx"; wb = load_workbook(f); ws = wb.active; fc = ws.max_column
    for r in range(2, ws.max_row + 1): ws.cell(r, fc).value = rng.choice(["Yes", "No"])
    wb.save(f)
subprocess.run([py, "-I", "-B", str(H / "analyse_annotation.py"), "--dir", str(DR)], check=True, cwd=H)
print("DRY RUN OK: outputs in dryrun/results (simulated, not real data)")

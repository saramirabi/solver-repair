"""After both annotators finish: python3 make_adjudication.py [--dir FOLDER]
Reads FOLDER/annotators/A1|A2/T*.xlsx (default: this folder) and writes FOLDER/adjudication/T*_adjudication.xlsx with ONLY the items where A1 and A2 differ
(including Unclear/Unsure or blank vs an answer). The adjudicator sees the item text, both answers and comments, and picks the final answer.
For T1 the sheet also has a column to record whether a flagged value is the planted error (filled with the key, after the blind decisions)."""
import argparse, json
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
import sys as _s; _s.path.insert(0, str(Path(__file__).resolve().parent)); import common as C
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=str(C.H)); a = ap.parse_args(); D = Path(a.dir)
items = json.load(open(C.H / "private" / "items.json")); (D / "adjudication").mkdir(exist_ok=True)
TEXT = {"T1": ["dialogue"], "T2": ["context", "turn", "value"], "T3": ["turn", "reply", "value"]}
for task in ("T1", "T2", "T3"):
    A1 = C.read_annotations(D / "annotators" / "A1" / f"{task}.xlsx", task); A2 = C.read_annotations(D / "annotators" / "A2" / f"{task}.xlsx", task)
    dis = [it for it in items[task] if A1.get(it["item_id"], {}).get("answer", "") != A2.get(it["item_id"], {}).get("answer", "")]
    wb = Workbook(); ws = wb.active; ws.title = "Adjudication"
    cols = ["item_id"] + TEXT[task] + ["A1 answer", "A1 notes", "A2 answer", "A2 notes", "FINAL answer"]
    for j, n in enumerate(cols, 1):
        c = ws.cell(row=1, column=j, value=n); c.font = Font(bold=True); c.alignment = Alignment(wrap_text=True)
        ws.column_dimensions[c.column_letter].width = 80 if n in ("dialogue", "context") else (45 if n in ("turn", "reply") else 16)
    note = lambda r: (f"turn/value: {r.get('which','')}; why: {r.get('why','')}; conf: {r.get('confidence','')}" if task == "T1" else r.get("comment", "")) if r else ""
    for i, it in enumerate(dis, 2):
        vals = [it["item_id"]] + [it[f] for f in TEXT[task]] + [A1.get(it["item_id"], {}).get("answer", ""), note(A1.get(it["item_id"])), A2.get(it["item_id"], {}).get("answer", ""), note(A2.get(it["item_id"]))]
        for j, v in enumerate(vals, 1): ws.cell(row=i, column=j, value=v).alignment = Alignment(wrap_text=True, vertical="top")
        ws.cell(row=i, column=len(cols)).fill = PatternFill("solid", fgColor="FFF7D6"); ws.row_dimensions[i].height = 200 if task == "T1" else 120
    if dis:
        dv = DataValidation(type="list", formula1='"Yes,No,Unsure"' if task == "T1" else '"Yes,No,Unclear"', allow_blank=True); ws.add_data_validation(dv)
        L = ws.cell(row=1, column=len(cols)).column_letter; dv.add(f"{L}2:{L}{len(dis)+1}")
    ws.freeze_panes = "B2"; wb.save(D / "adjudication" / f"{task}_adjudication.xlsx"); print(task, "disagreements:", len(dis), "of", len(items[task]))

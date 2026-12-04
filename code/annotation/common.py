"""Shared readers for the annotation analysis (no network)."""
import csv, json
from pathlib import Path
from openpyxl import load_workbook
H = Path(__file__).resolve().parent
ANSWER_COL = {"T1": 3, "T2": 5, "T3": 5}
def read_annotations(path, task):
    ws = load_workbook(path, data_only=True)["Annotation"]; out = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        if not row or not row[0]: continue
        a = row[ANSWER_COL[task] - 1]; a = str(a).strip() if a is not None else ""
        rec = dict(answer=a)
        if task == "T1": rec.update(which=str(row[3] or ""), why=str(row[4] or ""), confidence=row[5])
        else: rec.update(comment=str(row[5] or ""))
        out[str(row[0])] = rec
    return out
def read_key(base=H):
    return {r["item_id"]: r for r in csv.DictReader(open(base / "private" / "key.csv"))}

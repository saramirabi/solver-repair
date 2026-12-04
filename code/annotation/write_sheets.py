"""Writes the annotator workbooks from private/items.json: annotators/A1/T1.xlsx ... annotators/A2/T3.xlsx. Identical items, a different random order per annotator.
Only item_id and dialogue text are written; nothing about model, arm, error family, labels or judge decisions."""
import json, random
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
H = Path(__file__).resolve().parent; ITEMS = json.load(open(H / "private" / "items.json")); SEEDS = {"A1": 101, "A2": 202}
SPEC = {
 "T1": dict(cols=[("item_id", 11), ("Dialogue", 95), ("Is any value in this dialogue likely wrong?", 18), ("Which turn and value?", 28), ("Why? (short)", 34), ("Confidence (1 = low, 3 = high)", 14)],
            fields=["item_id", "dialogue"], lists={3: '"Yes,No,Unsure"', 6: '"1,2,3"'}, height=300,
            intro="T1. Read each dialogue. Decide whether any value or goal the USER states is likely wrong. If Yes, give the turn number and the value, and say why. See ANNOTATION_GUIDELINES.md, section T1."),
 "T2": dict(cols=[("item_id", 11), ("Dialogue up to the turn (context)", 70), ("Turn to check", 45), ("Value to check", 16), ("Does this turn state this value?", 16), ("Comment", 30)],
            fields=["item_id", "context", "turn", "value"], lists={5: '"Yes,No,Unclear"'}, height=220,
            intro="T2. Read the turn to check (use the context if needed). Decide whether that USER turn states the value shown in 'Value to check'. See ANNOTATION_GUIDELINES.md, section T2."),
 "T3": dict(cols=[("item_id", 11), ("User turn", 50), ("Agent's next reply", 60), ("Value in question", 16), ("Does the reply ask the user to confirm or re-check this value?", 18), ("Comment", 30)],
            fields=["item_id", "turn", "reply", "value"], lists={5: '"Yes,No,Unclear"'}, height=150,
            intro="T3. Read the user turn and the agent's next reply. Decide whether the reply asks the user to confirm or re-check the value in question. See ANNOTATION_GUIDELINES.md, section T3.")}
for ann, seed in SEEDS.items():
    out = H / "annotators" / ann; out.mkdir(parents=True, exist_ok=True)
    for task, sp in SPEC.items():
        items = list(ITEMS[task]); random.Random(seed * 10 + int(task[1])).shuffle(items)
        wb = Workbook(); ws = wb.active; ws.title = "Annotation"
        info = wb.create_sheet("Read me", 0); info["A1"] = sp["intro"]; info["A1"].alignment = Alignment(wrap_text=True, vertical="top"); info.column_dimensions["A"].width = 110; info.row_dimensions[1].height = 60
        info["A3"] = "Fill in only the coloured columns of the 'Annotation' sheet. Do not change item_id, do not reorder or delete rows, and do not discuss items with the other annotator."; info["A3"].alignment = Alignment(wrap_text=True)
        for j, (name, w) in enumerate(sp["cols"], 1):
            c = ws.cell(row=1, column=j, value=name); c.font = Font(bold=True); c.alignment = Alignment(wrap_text=True, vertical="top"); ws.column_dimensions[c.column_letter].width = w
        fill = PatternFill("solid", fgColor="FFF7D6")
        for i, it in enumerate(items, 2):
            for j, f in enumerate(sp["fields"], 1):
                c = ws.cell(row=i, column=j, value=it[f]); c.alignment = Alignment(wrap_text=True, vertical="top")
            for j in range(len(sp["fields"]) + 1, len(sp["cols"]) + 1): ws.cell(row=i, column=j).fill = fill; ws.cell(row=i, column=j).alignment = Alignment(wrap_text=True, vertical="top")
            ws.row_dimensions[i].height = sp["height"]
        for col, lst in sp["lists"].items():
            dv = DataValidation(type="list", formula1=lst, allow_blank=True, showErrorMessage=True, errorTitle="Invalid entry", error="Please choose a value from the list."); ws.add_data_validation(dv)
            letter = ws.cell(row=1, column=col).column_letter; dv.add(f"{letter}2:{letter}{len(items)+1}")
        ws.freeze_panes = "B2"; wb.active = 1; wb.save(out / f"{task}.xlsx")
print("written:", sorted(str(p.relative_to(H)) for p in (H / "annotators").rglob("*.xlsx")))

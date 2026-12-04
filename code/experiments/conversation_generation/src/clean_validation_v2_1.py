#!/usr/bin/env python3
"""Validation v2.1: POST-HOC AMENDMENT of the frozen v2, adopted AFTER the Gemini batch showed that v2's check 'prefix roles alternate and end with an agent question' wrongly fails a legitimate structure:
the baseline pipeline emits TWO agent messages in a row at the phase boundary (the farewell, then the first follow-up question), so a target answer given in the follow-up phase has an agent-agent pair in its (byte-identical) prefix.
v2.1 = v2 with that single check amended (an agent-agent pair is allowed only directly after the farewell). Nothing else changes. It is applied to SAVED conversations without any API call.
v2 remains the pre-specified primary validation; v2.1 results are reported as a labelled post-hoc sensitivity analysis. See results/study2/validation_v2/validation_v2_1_amendment.md."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import clean_validation_v2 as V2
G = V2.G
def validate_clean_v2_1(rec, base_conv, meta, original_statement, P=None):
    val = V2.validate_clean_v2(rec, base_conv, meta, original_statement); CD = rec["dialogue"]; mi = rec["target_message_index"]
    def ok_pair(i): a, b = "Agent" in CD[i], "Agent" in CD[i + 1]; return a != b or (a and b and G.FAREWELL1 in CD[i]["Agent"])
    good = (mi == 0 or "Agent" in CD[mi - 1]) and all(ok_pair(i) for i in range(mi - 1))
    for c in val["checks"]:
        if c["check"].startswith("prefix roles alternate"): c["result"] = "PASS" if good else "FAIL"; c["detail"] = "v2.1: agent-agent allowed only directly after the farewell"
    val["validation_version"] = "v2.1 (post-hoc amendment)"; val["validation_status"] = "VALID_PAIR" if all(c["result"] == "PASS" for c in val["checks"]) else ("FAILED" if any(c["result"] == "FAIL" for c in val["checks"]) else "REVIEW")
    return val

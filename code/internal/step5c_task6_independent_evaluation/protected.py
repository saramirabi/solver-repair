"""Protected artifacts for Step 5C Task 6 (earlier steps, Tasks 1-5 and the frozen 300-problem directory are read-only)."""
import hashlib
from pathlib import Path

IJCAI = Path(__file__).resolve().parents[2]
PROTECTED = ["internal/step4/**/*", "internal/step5a_task6/**/*", "internal/step5a_task7/**/*", "internal/step5a_task7a/**/*", "internal/step5b/**/*",
             "internal/step5b_task2b/**/*", "internal/step5b_task2c1/**/*", "internal/step5b_task2c2/**/*", "internal/step5b_task2c3/**/*",
             "internal/step5b_task2c4/**/*", "internal/step5b_task2c4a/**/*", "internal/step5b_task2c5/**/*", "internal/step5b_task2c6/**/*",
             "internal/step5c_task1_controlled_injection_100/**/*", "internal/step5c_task2_consequence_aware_clarification/**/*", "internal/step5c_task3_partial_model_clarification/**/*", "internal/step5c_task4_evidence_consequence_clarification/**/*", "internal/step5c_task5_methodological_refinement/**/*", "internal/step5c_eval300_PENDING_APPROVAL/**/*",
             "external/nl4opt-competition/generation_data/*.jsonl", "step*.md", "step*.json", "README.md"]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def protected_hashes():
    out = {}
    for g in PROTECTED:
        for p in sorted(IJCAI.glob(g)):
            if p.is_file() and "__pycache__" not in p.parts:
                out[str(p.relative_to(IJCAI))] = sha(p)
    return out

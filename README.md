# Clarification in optimization-modeling dialogues: code and data

Anonymous release accompanying the submission "When Do Answer Errors Matter? Evaluating Clarification in Optimization-Modeling Dialogues".

The repository has two top-level folders:

- `code/`: every script, prompt and configuration file;
- `data/`: every input, intermediate and frozen output (dialogues, injections, labels, predictions, annotations, result tables).

Both folders keep the original project layout. A file at `code/X/Y.py` reads and writes files under `X/` relative to the project root. To re-run anything, merge the two trees into one folder, for example:

```
mkdir project && cp -r code/* data/* project/
```

Then run the scripts from `project/`.

## Map to the paper

| Paper | Location |
|---|---|
| Consequence protocol (Sect. 3.2), evaluator | `internal/step5b/src/consequence/` |
| Gold model conversion (NL4Opt to MILP) | `internal/step4/` |
| Study 1 policies B2, B4, B5, B6 and the v2 rules | `internal/step5c_task2_*`, `step5c_task3_*`, `step5c_task4_*`, `step5c_task5_methodological_refinement/` |
| Study 1 pre-specified plan (frozen before the evaluation data was opened) | `data/internal/step5c_task5_methodological_refinement/*.md` |
| Study 1 evaluation sample, injections, predictions | `internal/step5c_eval300_PENDING_APPROVAL/` |
| Study 1 labels and evaluation (Table 1, Sect. 5.1) | `internal/step5c_task6_independent_evaluation/` |
| Analysis of all 300 problems, including the 65 multi-parameter ones | `revision_v8/experiments/all300_sensitivity/` |
| Roundness-matched injections and judge re-run | `revision_v8/experiments/roundness_robustness/` |
| Study 2 generation, prompts, labeller, extraction | `experiments/conversation_generation/` (`src/`, `prompts/`, `prompts_v2/`) |
| Study 2 dialogues (baseline and policy, three models) | `data/experiments/conversation_generation/private/` |
| Matched error-free controls (Sect. 5.2) | `experiments/conversation_generation/results/study2/` |
| Cross-model judges | `experiments/cross_model_judges/` |
| Repair simulation (Table 3) | `experiments/decision_repair/`, `revision_v8/experiments/baseline_decision_recovery/` |
| Integrality and gold-independent recovery | `revision_v8/experiments/end_to_end_recovery/` |
| Ranking mechanisms | `revision_v8/experiments/ranking_mechanisms/` |
| Human annotation: guidelines, items, returned labels, analysis | `annotation/` |

## Environment

The code uses Python 3.11 or later with `numpy`, `scipy` (HiGHS via `scipy.optimize`), `highspy`, `pyyaml`, `openpyxl` and `matplotlib`.

Scripts that call language models read API keys only from environment variables (`OPENAI_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`). No key is stored in this repository. Every analysis script runs offline on the frozen outputs.

## Integrity

Study 1 artefacts were frozen with SHA-256 manifests (`*freeze_manifest*.json`). For anonymity, absolute machine paths inside some files were replaced by project-relative paths, and spreadsheet author metadata was blanked. Those files are listed in `data/MODIFIED_FILES.txt`; their hashes no longer match the manifests. Every other file is byte-identical to the frozen original.

## Data provenance

- The optimization problems come from the NL4Opt dataset (MIT licence).
- The Study 1 dialogues come from the dialogue dataset cited in the paper.
- All dialogue users are simulated, and no personal data are included.
- Human annotators are identified only as A1 and A2.

## Licence

A licence will be added on publication. Until then, the material is provided for peer review only.

# Perturbation protocol

The protocol is identical to the frozen Task 1 generator (`../step5c_task1_controlled_injection_100/s2_perturb.py`, `injection_dataset_freeze_manifest.json`). Only the seed and the input sample change.

## Requirements

| Requirement | Implementation |
|---|---|
| One clearly identified parameter | One Gold-IR occurrence per single-parameter condition, recorded with its id, kind and reference value. Multi-parameter conditions record all occurrences (outside v1.2). |
| Reproducible | Deterministic given (seed = 20270301, problem id, site id). The script and seed hashes are logged. |
| Rest of the problem preserved | Only the chosen token in the client answer and the corresponding Gold-IR occurrence change. The dialogue prefix, question and every other parameter are untouched. |
| Documented reference value | The clean value is stored on the evaluator side only. |
| Mathematically evaluated consequence | The Step 5B v1.2 evaluator compares the gold model with the perturbed model, giving HARMLESS / CONSEQUENTIAL_* / NO_DECISION / TIE plus regret. It runs offline after the perturbations are frozen. |
| Independent of the tested policy | Families and magnitudes are fixed **before** any policy runs. No policy output is consulted. Perturbations are never re-drawn because of a policy's behaviour. |

## Families (unchanged from Task 1)

- **Magnitude:** SMALL / MODERATE / LARGE multiplicative changes, with counts and integrality respected as in `s2_perturb.py`.
- **Sense flip:** for objective-sense sites.
- **Multi-parameter:** a joint change of 2–3 occurrences, analysed outside strict v1.2.

The family of each condition is drawn uniformly among the families applicable to its parameter kind, using SHA-256(seed ‖ problem).

## Clean control

The same site with the original answer: byte-identical to the archived client turn, prefix and question.

## Isolation

- The generator reads Gold IR and the dialogue. It writes:
  - `injected_conversations.jsonl` and `clean_control_conversations.jsonl`, which carry agent-facing fields plus ids;
  - evaluator-only `injection_specifications.jsonl` and `consequence_labels.jsonl`.
- **The runner reads only the agent-facing files.** It replaces condition ids by salted opaque keys before any policy sees a record.
- **Policies never receive** the specification, labels, family, category, condition identity or counterpart.

## Freeze

The generated files are hash-frozen in `injection_dataset_freeze_manifest_300.json` before:

- the upstream agent-side stages (R1 reconstruction, semantic mapping, Claude policy);
- any policy run.

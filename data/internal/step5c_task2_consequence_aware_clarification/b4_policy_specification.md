# B4 — Information-Realistic Consequence-Aware Clarification (specification, frozen before evaluation)

**Status:** this specification and `e1_b4.py` were written and hashed before B4 was run against any consequence label. Their hashes are recorded in `b4_policy_validation.json`.

**Caveat on the cases.** The 100 cases were already inspected during Task 1 development, so every B4 result is **exploratory**. No B4 parameter was tuned on outcomes: all parameters below were fixed by argument before B4 was first executed.

## 1. Information

| Track | Model source | Uses |
|---|---|---|
| **B4-S1** (dialogue-only) | R1 reconstruction | Dialogue prefix + agent question, built blind by an isolated subagent; plus the candidate answer |
| **B4-S2** (task-informed, *counterfactual*) | R2 reconstruction | Original problem statement + agent question, built blind by an isolated subagent; plus the candidate answer |

**Never used:** Gold IR (values or skeleton), injection specifications or labels, the clean answer of an injected condition, consequence labels, or later turns.

**Why S2 is counterfactual.** The original Gemini agent prompt contains only the chat history (`DialogueGenerator.py`). S2 tests what would change *if* the agent had been given the statement.

## 2. Inserting the candidate answer (deterministic)

1. **Asked slots.** The reconstruction lists the slots that the agent question asks for.
2. **Numbers.** The answer's numbers are extracted (Task 2C-2 extractor; `%` → fraction; scale words applied).
3. **Assignment.**
   - **Same count:** if the answer has as many numbers as there are numeric slots, they are assigned in order.
   - **Different count:** otherwise, each slot takes the unique number whose nearest variable-name mention in the answer is that slot's variable.
   - **Sense slot:** filled from an explicit direction word in the answer.
4. **Failure.** If the mapping fails, the outcome is `ABSTAIN_INSUFFICIENT_INFORMATION` with reason `MAPPING_UNRESOLVED`, `NO_ASKED_SLOT`, `SLOT_NOT_IN_MODEL` or `SENSE_NOT_STATED_IN_ANSWER`.

## 3. Decision process

**Step 1 — Coverage.**
- **Abstain** if the model with the answer inserted lacks any variable, objective sense, objective coefficient, constraint coefficient, RHS, ratio fraction or multiple factor.
  - This yields `ABSTAIN_INSUFFICIENT_INFORMATION`, with the first missing element as the reason.
- **Clarify** if the completed model has no optimal decision (infeasible or unbounded): the answer leaves the agent without a decision.

**Step 2 — Uncertain parameters.** These are the slots filled by the answer. **Evidence** is a value for the same slot already present in the agent's information *before* the answer:
- **S1:** a value the user stated earlier;
- **S2:** a value in the statement.

Evidence is used only when it differs from the candidate.

**Step 3 — Plausible alternatives** (fixed priors; not derived from the injected perturbations):
- **Band alternatives:** each numeric slot value × 0.9 and × 1.1. For a sense slot, the opposite direction.
- **Evidence alternatives:** the differing evidence value.
- **Probability mass:**
  - With evidence present: P(evidence alternative) = 0.80, shared equally; P(band alternatives) = 0.10, shared equally; P(candidate correct) = 0.10.
  - Without evidence: P(band alternatives) = 0.10, shared equally; P(candidate correct) = 0.90.

**Step 4 — Sensitivity.** For each alternative world θ′, run `evaluate(M(θ′), M(candidate))` (Task 2A evaluator, numeric mode). The loss of acting on the candidate's decision is:

| Evaluator class | Loss |
|---|---|
| HARMLESS | 0 |
| CONSEQUENTIAL_SUBOPTIMAL | min(1, R_min_rel) |
| CONSEQUENTIAL_INFEASIBLE / MIXED | 1 |
| NO_DECISION_* | 1 |
| TIE_DEPENDENT | 0.5 |
| UNDETERMINED / not evaluable | 0.5 |

**Step 5 — Value of clarification.** Expected loss EL = Σ p(θ′) · loss(θ′).

**Step 6 — Decide.** **CLARIFY iff EL > c**, with the primary clarification cost **c = 0.05** (normalised loss units); otherwise ACCEPT. Results for c ∈ {0.01, 0.02, 0.05, 0.10, 0.20} are reported as sensitivity only.

## 4. Parameters (frozen)

| Parameter | Value |
|---|---|
| δ (band) | 0.10 |
| π_band | 0.10 |
| π_evidence | 0.80 |
| c (primary) | 0.05 |
| Tie / undetermined loss | 0.5 |
| Evaluator configuration | `EvalConfig(exact="off", certify=False, sweep=(1.0,))` |

## 5. End-to-end fallback

When B4 abstains, the end-to-end variant `B4-Sx+B2` uses the Task 1 B2 rule decision. Supported-only and end-to-end results are always reported separately.

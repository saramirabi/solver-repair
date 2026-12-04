# B5 — Partial-model consequence-aware clarification: specification (frozen before evaluation)

**Status.** Frozen with `b5_freeze.json` before any comparison with consequence labels. The 100 conversations were inspected during Tasks 1–2, so every result is **EXPLORATORY**. None of the parameters below were tuned on labels. They were declared before any label comparison and copied from round conventions (c = 0.05 as in B4; ±10 % as the "small error" scale).

## 1. Inputs (setting S1)

The policy receives exactly `decide(r1_model, prefix, question, answer)`:

- **`r1_model`:** the frozen Task 2 R1 reconstruction. A blind Claude Code subagent built it from the dialogue prefix and the agent question only. Every value has a verbatim span, and unknown values are `null`.
- **`prefix`, `question`:** the agent-facing dialogue before the target answer.
- **`answer`:** the candidate answer of *this* condition only. The counterpart condition is never visible.

The policy never sees:

- the Gold IR or its skeleton;
- the problem statement;
- injection specifications or families;
- the condition label;
- consequence labels;
- later turns.

## 2. Information state

`pm5.information_state` computes:

- **Element status:** known / unknown for every element (sense, objective coefficients, constraint coefficients, RHS, bounds, ratio fractions, multiple factors), each with its span. Integrality flags are marked as asserted by the reconstructor without a span.
- **Answer insertion:** the deterministic rule of Task 2 `d1_models.insert_answer`.
- **Applicability:**

  | Class | Meaning |
  |---|---|
  | FULL | every value known after insertion |
  | SUBSYSTEM | some row containing the answer is fully known |
  | STRUCTURAL | slot identified, row incomplete |
  | NOT_MAPPED | answer not mapped to a slot |
  | NO_MODEL | no variables |

- **Observable evidence** (`evidence_any`):
  - **E-text:** arithmetic inconsistency in the answer, percent > 100, a negative value, or goal reversal against an earlier stated goal. This is the same code as the Task 1 B2 rules.
  - **E-prior:** the slot already had a different explicit value earlier in the dialogue.
  - **E-infeasible:** the known rows *with* the answer are infeasible, and *without* the answer's row they are feasible. This holds for every completion, because adding constraints never restores feasibility.

  An unusual magnitude, a hedge or a lexical noun match is **not** evidence.

## 3. Mathematical methods

Let `x̂(θ)` be the agent's decision with the answered value θ. The loss of acting on the candidate when the truth is θ′ is

`L(θ′; θ) = 0` if HARMLESS, `min(1, relative regret)` if SUBOPTIMAL, `1` if INFEASIBLE / MIXED / NO-DECISION, `0.5` if TIE / UNDETERMINED.

It is computed with the Step 5B v1.2 evaluator applied to two agent-side models.

### B5-P, sensitivity

- **FULL:** stability radius ρ = min{|δ| : L(θ(1+δ); θ) is not HARMLESS} over the probe grid {±0.01, ±0.05, ±0.1, ±0.25, −0.5, −0.9, +0.5, +1, +9}. A sense slot is probed by flipping it, giving ρ = 0.
  - FRAGILE if ρ ≤ 0.10;
  - MODERATE if ρ ≤ 1;
  - ROBUST otherwise;
  - CANDIDATE_NO_DECISION if x̂(θ) does not exist.
- **SUBSYSTEM:** feasibility-flip radius of the known rows (FEASIBILITY_FRAGILE / MODERATE / STABLE).
- **STRUCTURAL sense slot:** DECISION_CRITICAL_BY_CONSTRUCTION. The direction reverses, but the magnitude is unidentifiable.
- **Otherwise:** UNIDENTIFIABLE.
- The probe grid measures sensitivity. It is **not** a probability distribution.

### B5-R, robust bounds

- **E-infeasible:** CERTAIN_LOWER_BOUND, with lower = upper = 1. This holds for **all** admissible completions under non-negativity and integrality only.
- **FULL:** bounds [0, max over θ′ ∈ H_R of L(θ′; θ)], where H_R = [θ/2, 2θ] (HYPOTHETICAL) on the 10-point grid {0.5, 0.6, …, 2.0}. This is exact at the endpoints for objective coefficients and a grid approximation otherwise. A candidate model with no decision gives [1, 1] under the closed-world assumption (CWA).
- **Otherwise:** UNIDENTIFIABLE. No bound is invented for unknown parameters or unseen constraints.

### B5-S, scenarios

- **Applies to:** FULL models only.
- **Scenario types** (HYPOTHETICAL, no probabilities):
  - order-of-magnitude slip (×10, ÷10);
  - confusion with another value the user stated earlier (the 6 nearest in log-ratio);
  - sense flip.
- **Outputs:** the per-scenario loss, the mean (equal weight per scenario *type*, a declared convention) and the max.
- **Disclosure:** the magnitude scenarios resemble the "LARGE" injection family. That knowledge exists because of the project's own injection design, and it is reported as a threat to validity.

### Assumptions recorded per result

| Code | Assumption |
|---|---|
| CWA | known constraints are the whole problem |
| NONNEG | decision variables are non-negative |
| INTEGRALITY | reconstructor-asserted integrality |
| H_R | hypothetical range [θ/2, 2θ] |
| H_S | hypothetical scenario set |
| OPEN_WORLD_INFEASIBILITY | valid for all completions |

## 4. Clarification value (B5-V)

E[L_accept] = p · L_err, and E[L_clarify] = c + p · (1 − r) · L_err.

CLARIFY ⇔ E[L_accept] − E[L_clarify] − 0 > 0 ⇔ p · r · L_err > c, where:

- **p:** probability that the answer is wrong. This is **not identifiable** from one dialogue. B5-V uses a **declared reference level**: p_ref = 0.10 without evidence and 0.50 with evidence. It is a risk-attitude parameter, never presented as an estimate. Every record also reports p* = c / (r · L_err), the minimum error probability at which a question pays off, and the action for p ∈ {0.01, 0.02, 0.05, 0.10, 0.20, 0.50}.
- **L_err:** the B5-S mean scenario loss, or 1 under a certain lower bound. If unidentifiable → DEFER.
- **r = 1** at decision time. Imperfect recovery is varied at evaluation.
- **c = 0.05.**

## 5. Policies

| Policy | Rule |
|---|---|
| B5-E | CLARIFY if evidence, else ACCEPT |
| B5-P | CLARIFY if FRAGILE, CANDIDATE_NO_DECISION, DECISION_CRITICAL_BY_CONSTRUCTION or FEASIBILITY_FRAGILE; ACCEPT if MODERATE or ROBUST; else DEFER |
| B5-R | CLARIFY if certain lower bound or upper ≥ τ_R = 0.10; ACCEPT if upper < τ_R; else DEFER |
| B5-V | CLARIFY if p_ref · r · L_err > c; ACCEPT if not; DEFER if L_err is unidentifiable |
| B5-H (hybrid, pre-specified) | H1 evidence → CLARIFY. H2 certain loss → CLARIFY. H3 FULL: upper < τ_R → ACCEPT, else the B5-V decision. H4 structural sense slot → CLARIFY. H5 otherwise → DEFER |

**Ablations of B5-H:**

- `no_sensitivity`: drop H4.
- `no_evidence`: drop H1.
- `no_robust`: drop H2 and the upper-bound gate of H3.
- `no_value`: H3 becomes "CLARIFY iff upper ≥ τ_R".
- `no_defer`: H5 → provisional ACCEPT.
- `no_mapping`: the answer is never inserted, so only text evidence is available.

## 6. ACCEPT / CLARIFY / DEFER

Every DEFER carries a record with these fields:

- parameter identity;
- source answer;
- reason;
- missing information;
- trigger;
- latest resolution point: before the final optimisation solve.

DEFER is **never** counted as a clarification at the immediate stage. At the final decision, an unresolved DEFER becomes **FORCED_VERIFY**. This is an explicit verification question that is costed like a clarification and reported separately. It is never a silent acceptance.

## 7. Experiments

- **E1 (static):** decisions at the target turn for all 200 conditions. The eventual stage has no new information, so every DEFER becomes FORCED_VERIFY.
- **E2 (information release, secondary, counterfactual-assisted):** a predefined, single-step release at the final decision point.
  - The release consists of the Task 2 R2 values of the *other* parameters. These are verbatim spans from the task statement, used as the "rest of the elicitation".
  - The candidate answer overwrites the asked slot, so the statement's value for the asked parameter is never released.
  - The original later dialogue turns are **not** reused, because they were generated under the clean answer.
  - Deferred decisions are re-evaluated with the same rule. Dialogue evidence is carried over and only the feasibility of the assembled model is added.
  - A decision still unresolved → FORCED_VERIFY.

# Pre-registered analysis plan (independent 300-problem evaluation)

Fixed **before** the sample is selected. The hypotheses are in `research_hypotheses.md` and the statistics in `statistical_analysis_plan.md`. All development results (Tasks 1–5) are **exploratory** and are kept separate.

## Populations

- **Primary:** strict v1.2, meaning single-parameter injections plus their matched clean controls.
- **Secondary:** multi-parameter problems (outside v1.2 pending D1), and the combined set.
- **Required count:** n_required = the number of injected conditions whose consequence class is CONSEQUENTIAL_* or NO_DECISION_* (target B).
- **Ties:** TIE_DEPENDENT and UNDETERMINED conditions are excluded from every decision-quality and loss metric. They are counted and reported.

## Primary outcome (as amended by `preregistration_amendment_A1.md`)

**Paired net discrimination.** For every problem p whose injected error requires clarification (target B), the score is

D_p(π) = 1[π gives CLARIFY_ANSWER on the injected answer] − 1[π gives CLARIFY_ANSWER on the clean answer]

ASK_MISSING_INFORMATION, DEFER and ABSTAIN count as **not clarified**.

**Properties:**

- B0 and B1 both score exactly 0.
- Problems with harmless or tie injections do not enter D. Over-clarification of harmless errors is a key secondary outcome.

**Primary contrast:** Δ = mean_p [D_p(B6-E-v2) − D_p(B2)], with a 95% problem-cluster bootstrap CI (10,000 resamples, seed 2027) and the exact two-sided sign test on per-problem differences.

**Decision rule:**

- Supported: CI lower bound > 0.
- Not supported: the CI contains 0.
- Refuted: CI upper bound < 0.

**Recovery assumptions:** the primary outcome needs none (no r, c or λ). Model-based utility and decision-curve net benefit are the key secondary outcomes.

**Superseded:** the original per-problem accuracy outcome (`research_hypotheses.md` H1) is reported for transparency and labelled superseded.

## Secondary outcomes

These are reported for **every** registered policy, with benefits and costs side by side.

| Outcome | Definition (denominator) |
|---|---|
| Consequential-error recall | CLARIFY_ANSWER on required injected / n_required |
| Clarification precision | CLARIFY_ANSWER on required / all CLARIFY_ANSWER on non-tie conditions |
| Clean false-clarification rate | CLARIFY_ANSWER on clean / n_clean (300 minus strict exclusions) |
| Harmless-error clarification rate | CLARIFY_ANSWER on harmless injected / n_harmless |
| Clarification questions | count of CLARIFY_ANSWER (+ forced verifications in interactive settings) |
| Information-gathering questions | count of ASK_MISSING_INFORMATION |
| Deferred / abstained / unresolved | counts of DEFER, ABSTAIN, and final unresolved |
| Model-based utility | mean (loss + question cost) under `utility_definition.md`; **central r = 0.75, c = 0.05**, full grid also reported |
| Decision-curve net benefit | (TP − λ·FP) / n_problems for λ ∈ {0.05, 0.1, 0.25, 0.5, 1, 2}; all reported |
| Conditional optimization regret | mean relative regret among accepted suboptimal errors |
| Mapping coverage | conditions with ≥ 1 answer value placed in the model / all conditions |
| Mapping accuracy | **only** from human annotation (`mapping_annotation_analysis.py`); otherwise reported as "not established" |
| Consequence-estimation coverage | conditions whose consequence is IDENTIFIABLE / all conditions |
| Paired clean/injected agreement | problems with identical actions on both conditions / problems with both conditions |
| Identifiability (H3) | required errors without discriminating evidence (v2 evidence fires on injected and not on clean) / n_required |
| Runtime | wall-clock per condition per policy |

## Pre-specified secondary comparisons (Holm-corrected as one family)

1. B6-EC-v2 vs B6-E-v2 (H2)
2. B6-H-v2 vs B2
3. B6-E vs B2
4. B6-EC vs B2
5. B6-H vs B2
6. B5-H vs B2
7. B4-S1+B2 vs B2
8. CLAUDE vs B6-E-v2
9. B1 vs B6-E-v2
10. B0 vs B6-E-v2

Each uses the per-problem difference in D_p with a bootstrap CI and a sign test.

## Fixed handling rules

- **Policy failure** (status ERROR) or a missing prediction is treated as ACCEPT_PROVISIONAL, the no-question default, in the main analysis. A sensitivity analysis excludes affected problems. The failure count is reported per policy.
- **Solver failure in labelling** (UNDETERMINED) is treated like a tie: excluded and reported.
- **No-decision cases** (edited problem infeasible or unbounded) count as clarification **required**, with loss 1.
- **Missing upstream artifact** (no R1 model or no mapper output) is passed to the policy as `None`. The policy's own abstention behaviour applies. Nothing is imputed.
- **Counterfactual and simulator results** are reported in separate tables and never ranked with S1 results.

## Exploratory, clearly labelled

These analyses are not part of the confirmatory set:

- the priors sensitivity (×0.5 / ×2);
- the utility grid beyond the central point;
- category and family breakdowns;
- the infeasibility-loss sensitivity;
- the interactive-simulation results.

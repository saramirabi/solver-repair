# Utility definition

**Status:** this is **model-based utility**. It is not observed user benefit. The assumptions are in `cost_and_recovery_assumptions.json`.

## Normalised loss

For an injected answer whose consequence class is fixed by the Step 5B v1.2 evaluator (Gold IR, offline):

| Class | L |
|---|---|
| HARMLESS | 0 |
| CONSEQUENTIAL_SUBOPTIMAL | min(1, relative regret) |
| CONSEQUENTIAL_INFEASIBLE / MIXED | 1 |
| NO_DECISION (edited problem infeasible or unbounded) | 1 |
| TIE_DEPENDENT / UNDETERMINED | excluded (counted and reported separately) |

A clean answer has L = 0.

**Why feasibility failures and the largest regrets share the value 1.** A plan that violates a stated constraint is unusable, so it is treated as a total loss on the normalised scale. A suboptimal plan is usable and loses a fraction of the achievable objective. Capping relative regret at 1 makes a plan that loses all value equivalent to an infeasible one.

This choice is a value judgment. It is varied in a sensitivity analysis: infeasibility loss ∈ {1, 2} with regret uncapped (reported, not used for the primary outcome).

## Per-condition loss under the static S1 recovery model

| Action | Loss |
|---|---|
| ACCEPT_PROVISIONAL | L |
| CLARIFY_ANSWER | (1 − r)·L + c |
| ASK_MISSING_INFORMATION (no continuation) | L + c |
| DEFER / ABSTAIN | forced verification at the final decision: (1 − r)·L + c |

**The reported quantity** is the mean over conditions of loss plus question cost. Lower is better.

**Interactive settings** (see `interactive_evaluation_protocol.md`) add the cost of every question asked during the continuation.

## Why utility is not the primary outcome

r is not observed. Any ranking by utility depends on r and c (Tasks 2–4 showed ranking reversals between c = 0.05 and c = 0.2).

The primary outcome is therefore the static decision-quality score in `preregistered_analysis_plan.md`. Utility at the central values (r = 0.75, c = 0.05) is the key secondary outcome, and the **whole grid** is reported.

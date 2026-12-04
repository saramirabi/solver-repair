# Pre-registration amendment A1: primary outcome

**When:** Task 5, before any independent data exist (no evaluation problem selected or opened). The original H1 in `research_hypotheses.md` is left unchanged and frozen (`evidence_freeze.json`) as the audit trail. This amendment supersedes **only the H1 outcome definition**.

## What changed

| | Original H1 outcome | Amended H1 outcome (A1) |
|---|---|---|
| Definition | Per-problem number of correct decisions over both conditions, with clean or harmless correct = not clarified | **Paired net discrimination** on problems whose injected error requires clarification: D_p = 1[clarifies injected] − 1[clarifies clean] |
| Contrast | mean[S_p(B6-E-v2) − S_p(B2)] | mean[D_p(B6-E-v2) − D_p(B2)], 95% problem-cluster bootstrap CI and sign test |

## Why

A sanity check of the harness on the **development** cases showed that the original outcome is dominated by base rates. About two-thirds of all decisions should be "do not clarify", so **B0 (never clarify) scores almost as well as the best policy and better than B2**. The outcome rewards silence rather than discrimination. That is a defect of the metric, independent of which method wins.

**Selection criterion for the replacement,** fixed before looking at which policy benefits: the metric must give **exactly zero to both trivial policies** (B0 never asks, B1 always asks) and must use the clean/injected pairing. D_p meets both: it is the paired form of recall minus the false-clarification rate on the same problems.

## Does the amendment favour the proposed method?

No. Development values (exploratory) for every policy are reported here so that readers can judge.

**Mean D on the 47 development problems:**

| Policy | Mean D |
|---|---:|
| B0 | 0 |
| B1 | 0 |
| B4-S1 | 0.02 |
| B4-S1+B2 | 0.11 |
| B2 | 0.13 |
| B6-EC | 0.13 |
| B5-H | 0.15 |
| B6-E | 0.15 |
| B6-H | 0.17 |
| B6-E-v2 / B6-EC-v2 / B6-H-v2 | 0.19 |
| **CLAUDE** | **0.36** |

**B6-E-v2 − B2:**

| Outcome | Difference | 95% CI |
|---|---:|---|
| Original | +0.38 | [0.21, 0.54] (driven by asking fewer questions) |
| Amended | **+0.06** | **[−0.06, 0.19]** |

**The amendment makes H1 harder to support.**

## What is still reported

- **The original outcome** is reported for transparency, labelled *superseded*.
- **The decision curve** reports net benefit (TP − λ·FP) per problem for λ ∈ {0.05, 0.1, 0.25, 0.5, 1, 2}, together with model-based utility and the harmless-clarification rate as key secondary outcomes. They expose the exchange-rate dependence directly. In the development data, B1 is best for λ ≤ 0.1, and the Claude policy is best for λ ≥ 0.25.

# Statistical analysis plan

**Clustering unit: the problem.** The 600 conditions are 300 matched pairs and are **not** 600 independent observations. Every analysis resamples or pairs by problem.

| Item | Specification |
|---|---|
| Primary hypothesis | H1 (amended A1): Δ = mean_p [D_p(B6-E-v2) − D_p(B2)] > 0, where D_p is paired net discrimination over problems with a clarification-required injection (about 157 of 300 expected) |
| Primary comparator | B2 (rule-based baseline) |
| Effect size | Δ in net discrimination (range −2 … 2). Also reported as a standardised d = Δ / sd(per-problem differences). |
| Inference | 95% percentile problem-cluster bootstrap CI (10,000 resamples, seed 2027) plus an exact two-sided sign test on per-problem differences. α = 0.05 for the single primary test. |
| Secondary family | The 10 comparisons in `preregistered_analysis_plan.md`, Holm-adjusted (family-wise α = 0.05). CIs are reported unadjusted, with a note. |
| Proportion metrics | Recall, FCR and precision, each with a problem-cluster bootstrap CI. Paired policy contrasts by bootstrap of the per-problem difference. |
| Ties | TIE_DEPENDENT / UNDETERMINED conditions are excluded from scores; their count is reported. |
| No-decision cases | Required; loss 1 |
| Missing outcomes / failed policy runs | ACCEPT_PROVISIONAL default, plus an exclusion sensitivity analysis (see the pre-registered plan) |
| Failed solver runs in labelling | Labelled UNDETERMINED: excluded, counted, listed |
| Multi-parameter | Separate exploratory table |
| Result classes | **Exploratory development** (Tasks 1–5, the 100 problems); **confirmatory** (the 300 problems, primary and Holm-family results only); **counterfactual / simulator** (S2, information release): separate tables, never confirmatory |
| No promise of significance | The plan reports whatever is observed. A null or negative primary result is a valid outcome. |

The precision analysis is in `power_precision_report.md` (`power_precision_analysis.py`).

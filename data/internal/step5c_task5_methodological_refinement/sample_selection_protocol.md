# Sample selection protocol (independent 300-problem evaluation)

**Status: written before selection. NOTHING SELECTED. Execution requires user approval (A-E300 in the readiness report).**

## Sampling frame (metadata only; `eligibility_metadata_census.json`)

| Quantity | Value |
|---|---:|
| EVALUATION-partition conversations | 791 |
| Aligned with a gold problem | 777 distinct gold problems |
| Exact gold-id overlap with the 100 development problems | **0** |
| Exact gold-id overlap with any authorised-development problem | **0** |
| Site-eligible problems, projected from the development rate (269 / 287) | ≈ 728 (not verified) |

## Eligibility

Every rule is applied by a frozen script **in this order**, before any policy runs.

1. **P1 — partition and alignment.** EVALUATION partition, alignment TIER1 or TIER2. UNALIGNED and UNCERTAIN are excluded.
2. **P2 — disjointness.** The gold hash id is not among any authorised-development problem (checked: 0 overlap).
3. **P3 — near-duplicates.** Each candidate's problem statement is compared with the 100 development statements (character 5-gram Jaccard). Candidates with similarity ≥ 0.80 to any development problem are excluded. The threshold is declared here; only ids and scores are written.
   - This is evaluator-side processing of NL4OPT statements, done after approval.
4. **P4 — reference formulation.** The Gold IR converts (Step 4 converter, status ok), and the gold model solves to OPTIMAL (HiGHS).
5. **P5 — sites.** At least one site satisfies the Task 1 site rules E1–E7 (unchanged, frozen in `../step5c_task1_controlled_injection_100/s1_select.py`).
   - A site is a client answer to a non-opening agent question.
   - The turn is not injection-annotated.
   - There is no hedge.
   - The answer's numbers match single Gold-IR occurrences.
   - The parameter kind is supported.
6. **P6 — one conversation per problem.** If several conversations share a gold problem, the one with the smallest SHA-256(seed ‖ conversation_id) is kept.

## Stratified draw

**Order of operations:**

1. The eligible problems are listed by parameter category, without opening outcome information.
2. 300 problems are drawn by **proportional stratified random sampling** over the categories each problem can support: objective coefficient, constraint coefficient, RHS / resource limit, variable bound, objective sense, multi-parameter. The draw uses seed **20270300**.
3. Each problem gets one category. The category is drawn with probability proportional to the natural frequency of eligible sites of that category in the frame, without forcing equal allocation.

**Floors and multi-parameter cases:**

- **Floor:** if a category has fewer than 20 eligible problems, all are included and the remainder is redistributed proportionally.
- **Multi-parameter** problems are drawn, but analysed outside strict v1.2 (pending D1).

**Allocation:** the exact allocation is computed by the selection script from the frame counts and logged. It is not tuned to any policy.

**One site per problem:** the site is drawn uniformly among eligible sites of the drawn category, using SHA-256(seed ‖ problem ‖ site).

## Who sees what

- **The selection script** may read dialogue text and Gold IR, after approval. It writes ids, categories, site indices and hashes only.
- **Policy development** never sees the selected dialogues before the frozen policies run.
- **The perturbation generator and evaluator** (offline, isolated) read the Gold IR.

## Logging

The script hash, seed, frame counts, exclusions per rule, allocation and selected ids are logged in `selection_manifest_300.json`, which will be created at execution.

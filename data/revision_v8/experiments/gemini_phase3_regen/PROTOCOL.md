# Regeneration of the 11 Gemini baseline pairs with a phase-aware continuation

Written 2026-11-29, before any regeneration call.

**Defect.** In 11 Gemini baseline pairs the target answer (the client answer that states the injected value) comes after the phase-1 farewell. The baseline continuation (`clean_matched.continue_run`) always restarted phase 1 and regenerated the summaries, so these clean dialogues did not continue the erroneous dialogue. They were excluded (frozen v2: FAILED on the prefix check; erratum `validation_v2_1_erratum.md`). The original files are kept unchanged.

**Corrected continuation (same as the Prompt B pipeline, without the judge).** Copy the erroneous dialogue up to the target answer, replace the answer by the prepared correct answer at the same index, keep the original phase-2 summaries and the original phase-3 start (they were produced from the identical prefix, before the target), and continue in phase 3 with the frozen original prompts (`p3_agent_question`, `p3_client_answer`), the same model (gemini-3.1-flash-lite, API-default temperature) and at most ten agent turns in total. The client answers from the ORIGINAL (correct) statement. No judge, no statement or injection metadata for the agent.

**Validation.** Validation v2.1 (frozen, hash-checked; its prefix check allows the agent-agent boundary directly after the farewell), with one declared adaptation for phase-3 targets only: the check "summaries generated from the clean dialogue (not copied from the erroneous run)" is not applicable, because the summaries precede the target and are part of the identical prefix by construction. It is reported as NOT_APPLICABLE, never silently passed. Every other check is unchanged. A pair is valid only if all applicable checks pass.

**Reporting.** The frozen strict Gemini baseline result (103 pairs, v2) stays the primary result. The regenerated pairs are reported as a separate sample (103 + newly valid pairs), labelled as a post-hoc correction.

**Cost.** 11 dialogues, phase 3 only; at most about 20 short calls each (fewer, because the prefix already holds several agent turns). Cap: 300 calls.

## Addendum (2026-11-29, written AFTER the regeneration; post hoc)

All 11 regenerated pairs failed exactly one check under the declared protocol: "stopping condition consistent (farewell or 10-turn cap)". That check looks for the phase-1 farewell only AFTER the target answer (`CD[mi:]`); for a phase-3 target the phase-1 farewell lies in the identical prefix by definition, so the check fails for every correct phase-3 continuation. It is the same structural assumption that the v2.1 amendment corrected for the prefix check. Under the protocol as declared the result is therefore **0 valid of 11**, and the frozen 103-pair Gemini result stays primary.

As a separately labelled post-hoc analysis, `analyse_regen.py` also reports the pairs that pass every other check when the stopping check is evaluated over the whole dialogue (phase-1 farewell anywhere, phase 3 ended by its farewell or by the 10-turn cap). This adaptation was decided after seeing the results and is not used for the primary result.

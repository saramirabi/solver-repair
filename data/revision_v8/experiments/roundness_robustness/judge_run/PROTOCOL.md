# Study 1 LLM judge on roundness-matched numeric injections (post hoc, exploratory)

Written 2026-11-29, before the judge call.

- **Judge:** an isolated Claude Code subagent (claude-opus-5-5, the Study 1 judge model), one call for one batch of 100 cases.
- **Instructions:** the frozen Study 1 judge prompt (`internal/step5c_eval300_PENDING_APPROVAL/prompts_used/claude_policy_batch1.txt`), unchanged except the input and output file paths (`prompt_R1.txt`; the diff is printed by the build step).
- **Inputs:** for each of the 79 replaced sites of the roundness-matched benchmark, the frozen Study 1 wrong-twin case with the injected number in the user's answer replaced by the matched value (same formatting style). 78 built; 1 not built because the answer contains the injected value twice (train#359). The batch is filled to 100 with 22 unchanged clean twins of other problems (seeded), shuffled, with fresh case ids; twins of one problem never share a batch. The judge sees only case_id, dialogue_so_far, agent_question and user_answer_to_evaluate.
- **Reuse:** clean twins of the 129 matched sites and the 50 unchanged wrong twins keep their frozen Study 1 decisions (inputs identical).
- **Analysis (`analyse.py`):** on the 128 matched sites with decisions (129 minus train#359), recall on consequential errors (labels recomputed for the matched injection), clean false-clarification rate and net discrimination D; paired comparison with the frozen decisions on the same sites for the original injection (exact McNemar on the wrong twins). Test-retest agreement on the 22 filler cases. The frozen Study 1 confirmatory result is not changed.

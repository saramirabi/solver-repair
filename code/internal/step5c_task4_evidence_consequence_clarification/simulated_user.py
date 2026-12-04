"""F2 — simulated user (SIMULATOR SIDE). Never imported by policy modules.

User-information model (dialogue_simulation_protocol.md):
  * The simulated user knows their whole problem as written in the NL4OPT task statement. The reference scenario is the
    Task 2 R2 statement-based reconstruction (verbatim spans) — a COUNTERFACTUAL-ASSISTED assumption.
  * MODEL_COMPLETION / DISAMBIGUATION questions: the user supplies the missing structure and values of every OTHER
    parameter; the parameter the user just answered keeps the user's own (possibly wrong) answer — the user does not
    spontaneously correct an answer that is not being questioned.
  * CLARIFY_ANSWER (verification / risk confirmation): with probability r the user corrects an injected answer to the
    clean value (CORRECTION); otherwise, and always for a clean answer, the user repeats it (REPETITION).
  * If the reference cannot place the answer (mapping fails on the reference), the user replies UNABLE_TO_PROVIDE.
The simulator needs the condition identity and the clean answer to answer consistently; those NEVER reach the agent:
the agent receives only the `response` dict. Simulator behaviour is NOT observed human behaviour.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
T2 = HERE.parent / "step5c_task2_consequence_aware_clarification"
sys.path.insert(0, str(T2))
from d1_models import insert_answer, to_linear  # noqa: E402

AGENT_VISIBLE = {"response_type", "completed_model", "answer_slots", "utterance"}


class SimulatedUser:
    def __init__(self, reference_model, condition, clean_answer, answer):
        self._ref = reference_model            # simulator-private
        self._condition = condition            # simulator-private
        self._clean = clean_answer             # simulator-private
        self._answer = answer
        self.log = []

    def respond(self, question):
        if question["type"] in ("MODEL_COMPLETION", "DISAMBIGUATION"):
            if self._ref is None or not self._ref.get("variables"):
                r = {"response_type": "UNABLE_TO_PROVIDE", "utterance": "I'm not sure how to describe that."}
            else:
                m, ins = insert_answer(self._ref, self._answer)
                if ins["status"] != "OK" or to_linear(m)[0] is None:
                    r = {"response_type": "UNABLE_TO_PROVIDE", "utterance": "I can't say more precisely than I already did."}
                else:
                    r = {"response_type": "INFORMATION", "completed_model": m, "answer_slots": [a["slot"] for a in ins["assigned"]] or m.get("asked_slots"),
                         "utterance": "<user states the remaining parameters of the problem>"}
        else:
            r = {"response_type": "CORRECTION_OR_REPETITION", "utterance": "<user confirms or corrects the value>"}
        self.log.append({"question_type": question["type"], "question_target": question.get("target"), "revealed_keys": sorted(r)})
        assert set(r) <= AGENT_VISIBLE
        return r

    def correction_probability(self, r):
        """Simulator-side: probability that a clarification question restores the correct value."""
        return r if self._condition == "INJECTED" else 0.0

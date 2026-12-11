"""Request and response handling for a Kev/Jev `POST /v1/systemone` decision server.

Stdlib only: the gateway and router_eval/run_eval.py both load this file, so they
ask the same questions and map the answers to lanes the same way.
"""

from __future__ import annotations

import json
from pathlib import Path

QUESTIONS_PATH = Path(__file__).with_name("questions.json")
ROUTES = ("LOCAL_ONLY", "CLOUD_FAST", "CLOUD_HEAVY")
CONTEXT_LIMIT = 2000

# "rubric" strategy: yes/no questions in questions.json and the thresholds that turn them into a lane.
RUBRIC_QUESTIONS = ("hard", "supplied_text", "easy", "needs_knowledge", "moderate_work", "costly_if_wrong")
HARD = 0.5    # above this: CLOUD_HEAVY (an exact tie stays out of the expensive lane)
SIMPLE = 0.5  # supplied_text / easy
NEEDS = 0.5   # needs_knowledge / moderate_work
COSTLY = 0.5  # costly_if_wrong
MARGIN = 0.1  # within this distance of a threshold counts as a tie


def rubric_route(p: dict) -> str:
    """Map yes-probabilities to a lane, in the order of router_eval/router_prompt.txt."""
    if p["hard"] > HARD:
        return "CLOUD_HEAVY"
    costly = p["costly_if_wrong"] >= COSTLY
    if costly and p["hard"] >= HARD - MARGIN:
        return "CLOUD_FAST"
    simple = max(p["supplied_text"], p["easy"])
    if simple >= SIMPLE + MARGIN:
        return "LOCAL_ONLY"
    if simple > SIMPLE - MARGIN:  # unsure whether it is simple
        return "CLOUD_FAST" if costly else "LOCAL_ONLY"
    need = max(p["needs_knowledge"], p["moderate_work"])
    if need >= NEEDS + MARGIN or costly:
        return "CLOUD_FAST"
    return "LOCAL_ONLY"


def load_questions(strategy: str, path: Path = QUESTIONS_PATH) -> dict:
    """Return the questions a strategy sends, after checking they match what the code reads."""
    questions = json.loads(path.read_text(encoding="utf-8"))
    if strategy == "choice":
        lane = questions["lane"]
        if lane["type"] != "choice" or set(lane["criteria"]) != set(ROUTES):
            raise ValueError(f"'lane' must be a choice between {ROUTES}")
        return {"lane": lane, "has_pii": questions["has_pii"]}
    for name in RUBRIC_QUESTIONS:
        if questions[name]["type"] != "noul":
            raise ValueError(f"'{name}' must be a noul question")
    return {name: questions[name] for name in (*RUBRIC_QUESTIONS, "has_pii")}


def build_request(prompt: str, context: str, questions: dict, model: str) -> dict:
    state = f"USER PROMPT:\n{prompt}"
    if context:
        state += f"\n\nRETRIEVED LOCAL CONTEXT (truncated):\n{context[:CONTEXT_LIMIT]}"
    return {"model": model, "state": state, "questions": questions}


def _probability(value: object, name: str) -> float:
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"{name} missing or not a probability")
    return float(value)


def read_answers(data: dict, strategy: str) -> dict:
    """Turn a server reply into {route, confidence, reason, pii_probability}. Raises ValueError if malformed."""
    answers = data.get("answers") if isinstance(data, dict) else None
    if not isinstance(answers, dict):
        raise ValueError("no answers object in response")
    pii = answers.get("has_pii")
    pii = _probability(pii.get("noul") if isinstance(pii, dict) else None, "answers.has_pii.noul")

    if strategy == "choice":
        answer = answers.get("lane")
        if not isinstance(answer, dict) or answer.get("choice") not in ROUTES:
            raise ValueError("answers.lane.choice missing or not a lane")
        confidence = _probability(answer.get("confidence"), "answers.lane.confidence")
        return {"route": answer["choice"], "confidence": confidence,
                "reason": f"Kev picked {answer['choice']}.", "pii_probability": pii}

    p = {}
    for name in RUBRIC_QUESTIONS:
        answer = answers.get(name)
        p[name] = _probability(answer.get("noul") if isinstance(answer, dict) else None, f"answers.{name}.noul")
    route = rubric_route(p)
    # Not a calibrated figure: the strongest signal for the chosen lane.
    signals = {
        "CLOUD_HEAVY": ("hard",),
        "CLOUD_FAST": ("needs_knowledge", "moderate_work", "costly_if_wrong"),
        "LOCAL_ONLY": ("supplied_text", "easy"),
    }[route]
    return {
        "route": route,
        "confidence": max(p[name] for name in signals),
        "reason": "Kev rubric: " + " ".join(f"{k}={v:.2f}" for k, v in p.items()),
        "pii_probability": pii,
    }

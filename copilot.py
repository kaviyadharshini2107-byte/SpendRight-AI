"""Language-model layer: understands free-form requests and explains the plan.

The model never calculates. It receives the finished plan as text, and any reply containing a number
that is not in that text is thrown away. Without a model key, simple rule-based answers are used.
"""
import json
import re
from functools import lru_cache

import intent
from planner import inr, views

NUMBER = re.compile(r"\d+(?:,\d+)*(?:\.\d+)?")


def available() -> bool:
    return intent.llm_settings() is not None


def numbers(text: str) -> set:
    return {n.replace(",", "") for n in NUMBER.findall(text)}


def facts(pl, plan: dict) -> str:
    lines = [f"Goal: {plan['goal']}", f"Budget {inr(plan['budget'])}, planned spend {inr(plan['spend'])} (Simulated Rates).",
             f"Risk level: {plan['mode']}. Likely views {views(plan['p50'])}, bad case {views(plan['p10'])}, "
             f"good case {views(plan['p90'])} (per-post estimates added up)."]
    for _, r in plan["picks"].iterrows():
        lines.append(f"{r['creator_id']}: {inr(r['spend'])}, likely {views(r['p50'])} per post. {pl.reason(r, plan)}")
    lines += ["Held back: " + x for x in pl.held_back(plan)]
    lines += ["Risk: " + x for x in pl.risks(plan)]
    return "\n".join(lines)


@lru_cache(maxsize=128)
def _ask(prompt: str):
    reply = intent.llm_chat(prompt)
    if reply is None:
        raise ConnectionError  # not cached, so the next try calls again
    return reply.strip()


def _grounded(task: str, context: str):
    if not available():
        return None
    try:
        reply = _ask("You are a marketing colleague helping a brand manager. Use ONLY the facts below. Do not "
                     "calculate, estimate or add any number. Never call anyone fraudulent. Use simple English, "
                     f"at most 3 short sentences.\n\nFACTS:\n{context}\n\nTASK: {task}")
    except ConnectionError:
        return None
    return reply if numbers(reply) <= numbers(context + task) else None


def note(pl, plan: dict):
    return _grounded("Say what you recommend and the main trade-off.", facts(pl, plan))


def answer(question: str, pl, plan: dict) -> str:
    reply = _grounded(f"Answer this question: {question}. If the facts do not cover it, say so.", facts(pl, plan))
    if reply:
        return reply
    q = question.lower()
    if re.search(r"risk|wrong|fail|sure|confiden", q):
        return " ".join(pl.risks(plan))
    if re.search(r"held|flag|check|suspicious|fake", q):
        return " ".join(pl.held_back(plan)) or "Nobody was held back in this plan."
    if re.search(r"why|how|who|best", q) and not plan["picks"].empty:
        top = plan["picks"].iloc[0]
        return f"Largest spend is {top['creator_id']}. {pl.reason(top, plan)}"
    return (f"This plan spends {inr(plan['spend'])} with {views(plan['p50'])} likely views. Ask why, what could "
            "go wrong, or who was held back.")


def interpret(text: str):
    """Map wording the rules missed onto a supported action. Budgets are only read from the manager's words."""
    if not available():
        return None
    try:
        reply = _ask('A brand manager typed: "' + text + '"\nReturn only JSON {"action": one of "safer", '
                     '"riskier", "balanced", "allow_news", "block_news", "reset", "question", "unknown"}.')
        action = json.loads(reply[reply.index("{"):reply.rindex("}") + 1])["action"]
    except (ConnectionError, ValueError, KeyError, TypeError):
        return None
    table = {"safer": {"action": "mode", "mode": "Conservative"}, "riskier": {"action": "mode", "mode": "Aggressive"},
             "balanced": {"action": "mode", "mode": "Balanced"}, "allow_news": {"action": "news", "allow": True},
             "block_news": {"action": "news", "allow": False}, "reset": {"action": "reset"},
             "question": {"action": "question"}}
    return table.get(action)

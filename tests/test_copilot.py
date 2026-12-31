import copilot
import intent
from planner import Planner

GOAL = "We are launching a matte sunscreen for college students and we have ₹10,00,000"


def test_invented_numbers_are_rejected(monkeypatch):
    pl = Planner()
    plan = pl.plan(GOAL, 1_000_000)
    monkeypatch.setattr(copilot, "available", lambda: True)
    monkeypatch.setattr(intent, "llm_chat", lambda prompt: "Expect 99,999,999 views.")
    copilot._ask.cache_clear()
    assert copilot.note(pl, plan) is None
    assert "99,999,999" not in copilot.answer("what could go wrong?", pl, plan)
    monkeypatch.setattr(intent, "llm_chat", lambda prompt: "Back these creators, and test one post first.")
    copilot._ask.cache_clear()
    assert copilot.note(pl, plan) == "Back these creators, and test one post first."


def test_questions_are_not_read_as_commands():
    assert intent.parse_pushback("what is the risk?", [])["action"] == "question"
    assert intent.parse_pushback("cut the budget to ₹6,00,000", [])["action"] == "budget"

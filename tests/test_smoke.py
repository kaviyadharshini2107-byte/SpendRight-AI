"""Run: python -m pytest -q  (after python data_pipeline.py)"""
import re
from pathlib import Path

from streamlit.testing.v1 import AppTest

from intent import parse_amount, parse_pushback
from planner import Planner

ROOT = Path(__file__).resolve().parents[1]
GOAL = "We are launching a matte sunscreen for college students and we have ₹10,00,000"


def test_amounts():
    for text, want in {"₹10,00,000": 1_000_000, "cut to ₹6L": 600_000, "6 lakh": 600_000,
                       "Cut the budget to ₹6,00,000": 600_000, "budget 600k": 600_000}.items():
        assert parse_amount(text) == want, text


def test_constraints_respected():
    pl = Planner()
    base = pl.plan(GOAL, 1_000_000)
    assert 0 < base["spend"] <= 1_000_000
    gone = base["picks"]["creator_id"].iloc[0]
    assert gone not in set(pl.plan(GOAL, 1_000_000, excluded=[gone])["picks"]["creator_id"])
    cheap = pl.creators[(pl.creators["rate_inr"] < 100_000) & ~pl.creators["creator_id"].isin(base["picks"]["creator_id"])]
    pin = cheap["creator_id"].iloc[0]
    assert pin in set(pl.plan(GOAL, 600_000, pinned=[pin])["picks"]["creator_id"])
    for mode in ("Conservative", "Balanced", "Aggressive"):
        plan = pl.plan(GOAL, 600_000, mode)
        assert plan["spend"] <= 600_000
        if mode == "Conservative":
            assert not plan["picks"]["flagged"].any()


def test_no_names_on_disk():
    text = (ROOT / "data" / "processed" / "creators.csv").read_text()
    assert set(re.findall(r"^[^,]+", text, re.M)[1:]) <= {f"Creator_{i:02d}" for i in range(1, 5000)}


def test_captions_are_word_bags():
    for caption in Planner().posts["caption"].head(500):
        words = caption.split()
        assert words == sorted(words)


def test_app_flow():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not at.exception
    for text in ["Cut the budget to ₹6,00,000", "Why not Creator_09?", "Pin Creator_07", "Exclude Creator_02",
                 "allow news", "be aggressive", "play it safe", "banana", "what could go wrong?", "who was held back?", "reset"]:
        at.text_input(key="push_box").set_value(text).run()
        assert not at.exception, text
    at.select_slider(key="mode_slider").set_value("Aggressive").run()
    for button in [b.key for b in at.button]:
        at.button(key=button).click().run()
        assert not at.exception, button
    at.button(key="approve").click().run()
    assert not at.exception and at.success


def test_pushback_actions():
    ids = ["Creator_02", "Creator_09"]
    assert parse_pushback("Why not Creator_09?", ids)["action"] == "why_not"
    assert parse_pushback("Exclude Creator_02", ids)["action"] == "exclude"

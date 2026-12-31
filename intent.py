"""Turn plain English into structured intent. Numbers come only from the manager's own words.

A language model is optional (LLM_API_URL, LLM_API_KEY, LLM_MODEL: any OpenAI-compatible
chat endpoint). It may add search words. It never supplies budgets, views or prices.
"""
import json
import os
import re
import tomllib
import urllib.request
from pathlib import Path

DEFAULT_BUDGET = 1_000_000
PRODUCTS = {
    r"sunscreen|sun ?block|skin|serum|moisturi|face ?wash|cosmetic": "skin skincare face beauty makeup glow summer routine hair tips remedies",
    r"lipstick|makeup|beauty": "makeup beauty lipstick tutorial look bridal style",
    r"phone|gadget|earbud|laptop|headphone|app\b": "phone mobile smartphone review unboxing technology tech camera",
    r"snack|drink|food|beverage|noodle|chocolate": "food recipe snack cooking kitchen taste street",
    r"shoe|cloth|apparel|fashion|jeans": "fashion style outfit dress shopping wear",
    r"course|edtech|exam|coaching|learning": "exam preparation study course english learn",
    r"game|gaming": "game gaming gameplay",
    r"fitness|protein|gym": "fitness workout gym health yoga",
}
AUDIENCES = {
    r"college|student|youth|gen ?z|young": "college student girls boys friends funny comedy vlog life love",
    r"women|female|girls": "women girls ladies beauty fashion",
    r"\bmen\b|male|boys": "men boys bike style",
    r"parent|mom|family|home": "family home kids mom cooking",
}


def parse_amount(text: str):
    t = text.lower().replace(",", "").replace("₹", " rs ")
    m = re.search(r"(\d+(?:\.\d+)?)\s*(crore|cr\b|lakhs?|lacs?|l\b|k\b|thousand)", t)
    if m:
        unit = m.group(2)
        scale = 1e7 if unit.startswith("cr") else 1e3 if unit in ("k", "thousand") else 1e5
        return int(float(m.group(1)) * scale)
    m = re.search(r"(?:rs\.?|inr|budget(?:\s+(?:to|of|is))?)\s*(\d{4,9})", t) or re.search(r"(?<![_\d])(\d{5,9})(?!\d)", t)
    return int(m.group(1)) if m else None


SECRETS = Path(__file__).parent / ".streamlit" / "secrets.toml"
LAST_ERROR = ""


def llm_settings():
    """(url, key, model) from the environment or .streamlit/secrets.toml; None if not configured or switched off."""
    if os.getenv("SPENDRIGHT_NO_LLM"):
        return None
    saved = {}
    if SECRETS.exists():
        try:
            saved = tomllib.loads(SECRETS.read_text(encoding="utf-8-sig"))
        except (tomllib.TOMLDecodeError, UnicodeDecodeError):
            saved = {}
    values = [os.getenv(k) or saved.get(k) for k in ("LLM_API_URL", "LLM_API_KEY", "LLM_MODEL")]
    return tuple(values) if all(values) else None


def llm_chat(prompt: str):
    global LAST_ERROR
    settings = llm_settings()
    if not settings:
        LAST_ERROR = "not configured"
        return None
    url, key, model = settings
    body = json.dumps({"model": model, "temperature": 0, "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(url, body, {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.load(r)["choices"][0]["message"]["content"]
    except Exception as error:
        LAST_ERROR = f"{type(error).__name__}: {getattr(error, 'code', '')} {getattr(error, 'reason', '')}"
        return None  # the rule-based paths still work


def parse_goal(goal: str) -> dict:
    g = goal.lower()
    product, audience = [], []
    for pattern, words in PRODUCTS.items():
        if re.search(pattern, g):
            product += words.split()
    for pattern, words in AUDIENCES.items():
        if re.search(pattern, g):
            audience += words.split()
    used_llm = False
    reply = llm_chat("Campaign goal: " + goal + '\nReturn only JSON {"product":[...],"audience":[...]} with up to '
                     "12 lowercase English words each that would appear in relevant YouTube titles. No numbers.")
    if reply:
        try:
            data = json.loads(reply[reply.index("{"):reply.rindex("}") + 1])
            product += [w for w in data.get("product", []) if isinstance(w, str) and w.isalpha()]
            audience += [w for w in data.get("audience", []) if isinstance(w, str) and w.isalpha()]
            used_llm = True
        except (ValueError, AttributeError):
            pass
    if not product:  # unknown product: match on the goal's own words
        product = re.findall(r"[a-z]{4,}", g)
    budget = parse_amount(goal)
    return {"budget": budget or DEFAULT_BUDGET, "budget_stated": budget is not None,
            "product": list(dict.fromkeys(product)), "audience": list(dict.fromkeys(audience)), "used_llm": used_llm}


def creator_ids(text: str, known) -> list:
    by_number = {int(k.split("_")[1]): k for k in known}
    nums = [int(n) for n in re.findall(r"creator[\s_\-#]*0*(\d+)", text.lower())]
    return [by_number[n] for n in nums if n in by_number]


def parse_pushback(text: str, known) -> dict:
    """Return one action: budget | why_not | pin | exclude | unpin | mode | news | reset | unknown."""
    t = text.lower().strip()
    ids = creator_ids(t, known)
    if re.search(r"\breset\b|start over", t):
        return {"action": "reset"}
    if ids:
        if re.search(r"why\s*(not|isn|no\b|didn)|what about", t):
            return {"action": "why_not", "ids": ids}
        if re.search(r"unpin|allow|bring back", t):
            return {"action": "unpin", "ids": ids}
        if re.search(r"exclude|remove|drop|without|avoid|don'?t|\bno\b|skip", t):
            return {"action": "exclude", "ids": ids}
        if re.search(r"pin|include|add|keep|must|use|force", t):
            return {"action": "pin", "ids": ids}
        return {"action": "why_not", "ids": ids}
    if "creator" in t:
        return {"action": "unknown", "message": "I can't find that creator among those with enough history."}
    if re.search(r"news", t):
        return {"action": "news", "allow": not re.search(r"no news|exclude|remove|without|drop|block", t)}
    amount = parse_amount(t)
    if amount:
        return {"action": "budget", "amount": amount}
    if re.match(r"(what|why|how|which|who|is|are|does|explain|tell)\b", t):
        return {"action": "question"}
    for word, mode in (("conservative", "Conservative"), ("safe", "Conservative"), ("balanced", "Balanced"),
                       ("aggressive", "Aggressive"), ("risk", "Aggressive")):
        if word in t:
            if word == "risk" and re.search(r"less|lower|no |reduce", t):
                mode = "Conservative"
            return {"action": "mode", "mode": mode}
    return {"action": "unknown", "message": "Try: cut the budget to ₹6,00,000 · why not Creator_09? · "
                                            "pin Creator_07 · exclude Creator_02 · play it safe · reset"}

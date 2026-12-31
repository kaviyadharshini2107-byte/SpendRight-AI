"""Deterministic arbitration: how the three agents' opinions become one set of optimizer inputs.

Rules (applied in order, all visible to the manager):
 A1 Needs manual check  -> value x0.6 (Balanced) / x0.8 (Aggressive) / excluded (Conservative); max 1 post.
 A2 Rising AND flagged  -> the trend bonus is withheld and a "Why we held back" badge is raised.
 A3 Rising              -> +10% (Aggressive +25%).  Declining -> -10%.
 A4 Thin history (<5)   -> -15% and max 1 post.
 A5 Brand fit           -> value x (0.20 + 0.80 x fit).
 A6 News & Politics     -> excluded for consumer launches unless the manager allows it.
"""
import pandas as pd

QUANTILE_FOR = {"Conservative": "p10", "Balanced": "p50", "Aggressive": "p90"}
FLAG_MULT = {"Conservative": 0.0, "Balanced": 0.6, "Aggressive": 0.8}
THIN = 5


def arbitrate(creators: pd.DataFrame, fit: pd.Series, mode: str, allow_news: bool = False,
              enabled: bool = True) -> pd.DataFrame:
    c = creators.copy()
    c["fit"] = c["creator_id"].map(fit).fillna(0.0)
    value = c[QUANTILE_FOR[mode]].astype(float) * (0.20 + 0.80 * c["fit"])
    mult = pd.Series(1.0, index=c.index)
    max_posts = pd.Series(2, index=c.index)
    if enabled:
        rising, declining = c["trend"] == "Rising", c["trend"] == "Declining"
        flagged = c["flagged"].astype(bool)
        mult[rising & ~flagged] *= 1.25 if mode == "Aggressive" else 1.10
        mult[declining] *= 0.90
        mult[flagged] *= FLAG_MULT[mode]
        max_posts[flagged] = 1 if FLAG_MULT[mode] > 0 else 0
        thin = c["n_posts"] < THIN
        mult[thin] *= 0.85
        max_posts[thin] = max_posts[thin].clip(upper=1)
    if not allow_news:
        max_posts[c["category"] == "News & Politics"] = 0
    c["value"] = value * mult
    c["max_posts"] = max_posts
    return c


def badge(row) -> str:
    if row["flagged"] and row["trend"] == "Rising":
        return f"Why we held back: {row['category']} is rising, but {row['flag_reason']}. Needs manual check."
    if row["flagged"]:
        return f"Why we held back: {row['flag_reason']}. Needs manual check."
    return ""

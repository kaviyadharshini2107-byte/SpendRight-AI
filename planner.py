"""One plan from three agents: scoring, optimisation, diffs, explanations and the approval brief."""
import html
import time

import pandas as pd
from sklearn.cluster import KMeans

import data_pipeline as dp
from agents import arbitrator, campaign_auditor, optimizer
from intent import parse_goal


def inr(x) -> str:
    """Indian digit grouping: 1000000 -> ₹10,00,000."""
    n = int(round(x))
    s, sign = str(abs(n)), "-" if n < 0 else ""
    if len(s) > 3:
        head, tail, parts = s[:-3], s[-3:], []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        s = ",".join([head] + parts + [tail])
    return f"{sign}₹{s}"


def views(x) -> str:
    x = float(x)
    sign = "-" if x < 0 else ""
    x = abs(x)
    return sign + (f"{x/1e6:.2f}M" if x >= 1e6 else f"{x/1e3:.0f}K" if x >= 1e3 else f"{x:.0f}")


class Planner:
    def __init__(self):
        self.posts, self.creators, self.meta = dp.load_processed()
        t0 = pd.Timestamp(self.meta["t0"])
        self.fitter = campaign_auditor.BrandFit(dp.history(self.posts, t0), self.creators["creator_id"])
        km = KMeans(n_clusters=min(16, len(self.creators)), n_init=4, random_state=7)
        self.creators["pocket"] = km.fit_predict(self.fitter.matrix)
        self._goals = {}

    def goal(self, text: str) -> dict:
        if text not in self._goals:
            g = parse_goal(text)
            g["fit"] = self.fitter.score(g["product"], g["audience"])
            self._goals[text] = g
        return self._goals[text]

    def plan(self, goal: str, budget: int, mode: str = "Balanced", pinned=(), excluded=(),
             allow_news: bool = False, arbitrate: bool = True) -> dict:
        start = time.perf_counter()
        g = self.goal(goal)
        scored = arbitrator.arbitrate(self.creators, g["fit"], mode, allow_news, arbitrate)
        picks = optimizer.optimise(scored, budget, pinned, excluded)
        totals = {k: float((picks[k] * picks["posts"]).sum()) for k in ("p10", "p50", "p90")}
        totals["engagements"] = float((picks["p50"] * picks["posts"] * picks["engagement_rate"]).sum())
        return {"picks": picks, "scored": scored, "budget": budget, "mode": mode, "spend": int(picks["spend"].sum()),
                "ms": (time.perf_counter() - start) * 1000, "pinned": tuple(pinned), "excluded": tuple(excluded),
                "allow_news": allow_news, "goal": goal, **totals}

    def reason(self, r, plan) -> str:
        parts = [f"Back for {int(r['posts'])} post{'s' if r['posts'] > 1 else ''}."]
        ratio = r["vs_usual"]
        parts.append(f"Next post expected at {ratio:.2f}× their usual." if abs(ratio - 1) >= 0.05
                     else "Next post expected close to their usual.")
        parts.append(f"{r['category']} is {r['trend'].lower()}.")
        parts.append("Strong brand match." if r["fit"] >= 0.6 else "Partial brand match." if r["fit"] >= 0.25
                     else "Weak brand match; chosen mainly for reach.")
        if r["n_posts"] < 8:
            parts.append(f"Less sure: only {int(r['n_posts'])} past posts.")
        if r["creator_id"] in plan["pinned"]:
            parts.append("Pinned by you.")
        if r["flagged"]:
            parts.append("Needs manual check.")
        return " ".join(parts)

    def why_not(self, cid: str, plan: dict) -> dict:
        """Explain an absent creator, with the counterfactual plan that forces them in."""
        rows = plan["scored"][plan["scored"]["creator_id"] == cid]
        if rows.empty:
            return {"text": f"{cid} does not have enough history to score.", "forced": None}
        r = rows.iloc[0]
        if cid in set(plan["picks"]["creator_id"]):
            return {"text": f"{cid} is already in the plan.", "forced": None}
        why = []
        s = plan["scored"]
        col = arbitrator.QUANTILE_FOR[plan["mode"]]
        per_rupee = (s[col] / s["rate_inr"]).rank(pct=True)[rows.index[0]]
        if cid in plan["excluded"]:
            why.append("you excluded them")
        if r["category"] == "News & Politics" and not plan["allow_news"]:
            why.append("news channels are excluded for brand safety")
        if r["flagged"]:
            why.append(f"needs manual check: {r['flag_reason']}")
        if r["fit"] < 0.25:
            why.append("weak match to your brief")
        if r["n_posts"] < arbitrator.THIN:
            why.append(f"only {int(r['n_posts'])} past posts")
        if per_rupee < 0.75:
            why.append(f"predicted views per rupee beat only {per_rupee:.0%} of creators")
        if r["rate_inr"] > plan["budget"] * optimizer.MAX_SHARE:
            why.append("their Simulated Rate exceeds 25% of the budget")
        if not why:
            why.append("others give more fit-adjusted views per rupee, or cover a different audience pocket")
        forced = self.plan(plan["goal"], plan["budget"], plan["mode"], set(plan["pinned"]) | {cid},
                           set(plan["excluded"]) - {cid}, plan["allow_news"])
        if cid not in set(forced["picks"]["creator_id"]):
            forced, note = None, f" Their Simulated Rate {inr(r['rate_inr'])} does not fit this budget."
        else:
            note = " The strip below shows what forcing them in would change. The plan itself is unchanged."
        text = (f"{cid} is out because " + "; ".join(why) + f". Prediction: {views(r['p50'])} median "
                f"({views(r['p10'])}–{views(r['p90'])}), Simulated Rate {inr(r['rate_inr'])}." + note)
        return {"text": text, "forced": forced}

    def diff(self, before: dict, after: dict) -> dict:
        b = before["picks"].set_index("creator_id")["posts"].to_dict()
        a = after["picks"].set_index("creator_id")["posts"].to_dict()
        added, removed = sorted(set(a) - set(b)), sorted(set(b) - set(a))
        changed = sorted(k for k in set(a) & set(b) if a[k] != b[k])
        reasons = []
        if after["budget"] != before["budget"]:
            reasons.append(f"budget moved from {inr(before['budget'])} to {inr(after['budget'])}")
        if after["mode"] != before["mode"]:
            reasons.append(f"objective switched from {before['mode']} to {after['mode']}")
        for label, new, old in (("pinned", after["pinned"], before["pinned"]),
                                ("excluded", after["excluded"], before["excluded"])):
            if set(new) - set(old):
                reasons.append(f"you {label} {', '.join(sorted(set(new) - set(old)))}")
        if after["allow_news"] != before["allow_news"]:
            reasons.append("news channels " + ("allowed" if after["allow_news"] else "blocked"))
        return {"cost": after["spend"] - before["spend"], "median": after["p50"] - before["p50"],
                "low": after["p10"] - before["p10"], "added": added, "removed": removed, "changed": changed,
                "why": "; ".join(reasons) or "no inputs changed"}

    def held_back(self, plan: dict) -> list:
        """Where the agents disagree and what arbitration did about it (top cases by brand-weighted reach)."""
        s = plan["scored"]
        picks = plan["picks"]
        out = [f"{r['creator_id']} (in plan, capped at 1 post): {arbitrator.badge(r)}"
               for _, r in picks.iterrows() if r["flagged"]]
        clash = s[s["flagged"].astype(bool) & (s["trend"] == "Rising") & ~s["creator_id"].isin(picks["creator_id"])]
        if not plan["allow_news"]:
            clash = clash[clash["category"] != "News & Politics"]
        clash = clash[clash["rate_inr"] <= plan["budget"] * optimizer.MAX_SHARE]  # only ones we could have bought
        worth = clash[arbitrator.QUANTILE_FOR[plan["mode"]]] * (0.2 + 0.8 * clash["fit"])
        for i in worth.nlargest(2).index:
            r = clash.loc[i]
            out.append(f"{r['creator_id']}: {arbitrator.badge(r)} Given up: {views(r['p50'])} predicted median "
                       f"views for {inr(r['rate_inr'])}.")
        return out

    def risks(self, plan: dict) -> list:
        p = plan["picks"]
        if p.empty:
            return ["No plan fits these constraints."]
        contrib = p["p50"] * p["posts"]
        top = p.loc[contrib.idxmax()]
        drop = float((top["p50"] - top["p10"]) * top["posts"] / plan["p50"])
        rising = float(p.loc[p["trend"] == "Rising", "spend"].sum() / plan["spend"])
        lead = p.groupby("category")["spend"].sum().idxmax()
        lead_share = float(p.groupby("category")["spend"].sum().max() / plan["spend"])
        return [
            f"If {top['creator_id']} lands at its low estimate ({views(top['p10'])} a post), the plan's median total "
            f"falls {drop:.0%}. About 1 post in 5 falls outside our 80% range, in either direction.",
            f"{lead_share:.0%} of spend is in {lead}. If that topic cools, the plan weakens. "
            f"{rising:.0%} of spend is on topics Trend Scout calls Rising.",
            "The model learned only from videos that reached India's trending list (2017–18). A sponsored post "
            "that never trends can fall far below the low estimate. Test one post before paying for the rest.",
        ]

    def news_question(self, plan: dict):
        """Ask only if the answer would change the plan."""
        if plan["allow_news"]:
            return None
        other = self.plan(plan["goal"], plan["budget"], plan["mode"], plan["pinned"], plan["excluded"], True)
        n = int((other["picks"]["category"] == "News & Politics").sum())
        if not n:
            return None
        return (f"One question: I left news channels out for brand safety. Allowing them would add {n} to the plan "
                f"({views(other['p50'] - plan['p50'])} median views). Type “allow news” if that is fine.")

    def brief(self, plan: dict, approved: bool) -> tuple:
        status = "APPROVED" if approved else "DRAFT, awaiting approval"
        lines = [f"# Creator campaign approval brief ({status})", "",
                 f"**Goal:** {plan['goal']}", f"**Objective:** {plan['mode']} · **Budget:** {inr(plan['budget'])} · "
                 f"**Planned spend (Simulated Rates):** {inr(plan['spend'])}",
                 f"**Planning date in data:** {self.meta['t0'][:10]}", "",
                 f"**Sum of per-post estimates:** low {views(plan['p10'])} · median {views(plan['p50'])} · high "
                 f"{views(plan['p90'])} views. These sums are not a calibrated range for the whole campaign.", "",
                 "| Creator | Posts | Spend (Simulated Rate) | Per post: low / median / high | Check |",
                 "|---|---|---|---|---|"]
        for _, r in plan["picks"].iterrows():
            lines.append(f"| {r['creator_id']} | {r['posts']} | {inr(r['spend'])} | {views(r['p10'])} / "
                         f"{views(r['p50'])} / {views(r['p90'])} | {'Needs manual check' if r['flagged'] else 'No flag'} |")
        lines += ["", "## Held back"] + [f"- {x}" for x in (self.held_back(plan) or ["Nothing held back."])]
        lines += ["", "## What could prove us wrong"] + [f"- {x}" for x in self.risks(plan)]
        md = "\n".join(lines)
        rows, out = [], []
        for ln in lines:
            esc = html.escape(ln.replace("**", ""))
            if ln.startswith("|"):
                if not ln.startswith("|---"):
                    rows.append("<tr>" + "".join(f"<td>{c.strip()}</td>" for c in esc.strip("|").split("|")) + "</tr>")
                continue
            if rows:
                out.append("<table>" + "".join(rows) + "</table>")
                rows = []
            tag, text = ("h1", esc[2:]) if ln.startswith("# ") else ("h2", esc[3:]) if ln.startswith("## ") else ("p", esc)
            if text:
                out.append(f"<{tag}>{text}</{tag}>")
        doc = ("<!doctype html><meta charset='utf-8'><title>Approval brief</title><style>body{font:13px system-ui;"
               "max-width:760px;margin:24px auto}h1{font-size:19px}h2{font-size:15px}table{border-collapse:collapse;"
               "width:100%}td{border:1px solid #ddd;padding:4px 8px}</style>" + "".join(out))
        return md, doc

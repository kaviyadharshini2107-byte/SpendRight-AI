"""The four validation checks. Run after data_pipeline.py:  python evaluate.py

NOTE: views, likes and comments are SNAPSHOT values recorded when the video appeared on the trending
list (per the Kaggle dataset metadata), not lifetime totals and not values known before publishing.
The first snapshot per video is used. All videos here trended, so results are conditional on trending.
"""
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import data_pipeline as dp
from agents import arbitrator, optimizer, trend_scout
from planner import Planner, inr, views

os.environ["SPENDRIGHT_NO_LLM"] = "1"  # plans being scored must not change with a model key
OUT = Path(__file__).parent / "outputs"
GOAL = "We are launching a matte sunscreen for college students and we have ₹10,00,000"
BUDGET = 1_000_000


def table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
    return head + "\n" + "\n".join("| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False))


def errors(actual, pred) -> dict:
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    ape = np.abs(a - p) / a
    return {"MAE (views)": f"{np.mean(np.abs(a - p)):,.0f}", "Median APE": f"{np.median(ape):.1%}",
            "MAPE": f"{ape.mean():.1%}", "Log MAE": f"{np.mean(np.abs(np.log(a) - np.log(p))):.3f}"}


def cluster_ci(test, a, b, n=2000, seed=7):
    """95% CI of (model log error - baseline log error), resampling whole creators."""
    d = np.abs(np.log(test["views"]) - np.log(test[a])) - np.abs(np.log(test["views"]) - np.log(test[b]))
    g = d.groupby(test["creator_id"]).agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (n, len(g)))
    boots = g[idx, 0].sum(1) / g[idx, 1].sum(1)
    return float(d.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def checks_1_to_3(pl: Planner):
    t0 = pd.Timestamp(pl.meta["t0"])
    later = pl.posts[pl.posts["published_at"] >= t0]
    test = later[["creator_id", "published_at", "views"]].merge(pl.creators, on="creator_id")
    hist = dp.history(pl.posts, t0)
    drift = trend_scout.forecast(pl.posts, t0).set_index("topic")["label"]
    mult = test["category"].map(drift).map({"Rising": 1.1, "Declining": 0.9}).fillna(1.0)
    methods = {"SpendRight LightGBM P50": "p50", "(a) Creator rolling average (last 5)": "rolling_avg_views",
               "(b) Heuristic proxy: median x trend rule (NOT a language model)": "heuristic",
               "Extra: creator median": "median_views"}
    test["heuristic"] = test["median_views"] * mult
    llm = OUT / "llm_guesses.csv"
    if llm.exists():
        test["llm"] = test["creator_id"].map(dict(pd.read_csv(llm).values))
        test_llm = test.dropna(subset=["llm"])
        methods["(b) Language-model guess"] = "llm"
    rows = []
    for name, col in methods.items():
        sub = test_llm if col == "llm" else test
        rows.append({"Method": name, "Posts": len(sub), **errors(sub["views"], sub[col])})
    t1 = pd.DataFrame(rows)
    cis = []
    for name, col in list(methods.items())[1:]:
        sub = (test_llm if col == "llm" else test).reset_index(drop=True)
        diff, lo, hi = cluster_ci(sub, "p50", col)
        verdict = "model better" if hi < 0 else "baseline better" if lo > 0 else "no clear difference"
        cis.append({"Against": name, "Log-error difference (model minus baseline)": f"{diff:+.3f}",
                    "95% CI": f"[{lo:+.3f}, {hi:+.3f}]", "Reading": verdict})

    inside = (test["views"] >= test["p10"]) & (test["views"] <= test["p90"])
    week = ((test["published_at"] - t0).dt.days // 14).clip(upper=3).map(
        {0: "Days 0-13", 1: "Days 14-27", 2: "Days 28-41", 3: "Days 42+"})
    hist_band = pd.cut(test["n_posts"], [0, 4, 9, 29, 10_000], labels=["3-4 posts", "5-9", "10-29", "30+"])
    cal = [{"Slice": "All later posts", "Posts": len(test), "Inside P10-P90": f"{inside.mean():.1%}", "Target": "80%"}]
    for groups, order in ((hist_band, hist_band.cat.categories), (week, ["Days 0-13", "Days 14-27", "Days 28-41", "Days 42+"])):
        for g in order:
            m = groups == g
            if m.any():
                cal.append({"Slice": str(g), "Posts": int(m.sum()), "Inside P10-P90": f"{inside[m].mean():.1%}", "Target": "80%"})
    tails = {"below_p10": float((test["views"] < test["p10"]).mean()), "below_p50": float((test["views"] < test["p50"]).mean()),
             "above_p90": float((test["views"] > test["p90"]).mean()), "coverage": float(inside.mean()),
             "width": float((test["p90"] / test["p10"]).median()),
             "eligible_share": len(test) / len(later), "test_posts": len(test), "test_creators": test["creator_id"].nunique(),
             "history": len(hist)}

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.barh([m.split(" (NOT")[0].replace(": median x trend rule", "") for m in t1["Method"]][::-1], t1["Log MAE"].astype(float)[::-1], color="#C2410C")
    ax.set_xlabel("Mean absolute log error on later posts (lower is better)")
    fig.tight_layout(); fig.savefig(OUT / "check12_errors.png", dpi=170); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3))
    part = cal
    ax.bar([r["Slice"] for r in part], [float(r["Inside P10-P90"][:-1]) for r in part], color="#0F766E")
    ax.axhline(80, color="black", ls="--", lw=1); ax.set_ylim(0, 100); ax.set_ylabel("% inside interval")
    ax.tick_params(axis="x", rotation=30, labelsize=8)
    fig.tight_layout(); fig.savefig(OUT / "check3_calibration.png", dpi=170); plt.close(fig)
    return t1, pd.DataFrame(cis), pd.DataFrame(cal), tails


def actuals(pl: Planner, picks: pd.DataFrame) -> dict:
    """Realised post-T0 views: creator's mean later views x posts bought."""
    t0 = pd.Timestamp(pl.meta["t0"])
    mean_later = pl.posts[pl.posts["published_at"] >= t0].groupby("creator_id")["views"].mean()
    got = picks["creator_id"].map(mean_later)
    each = got.fillna(0) * picks["posts"]
    total, spend = float(each.sum()), int(picks["spend"].sum())
    med_later = pl.posts[pl.posts["published_at"] >= t0].groupby("creator_id")["views"].median()
    typical = float((picks["creator_id"].map(med_later).fillna(0) * picks["posts"]).sum())
    seen = got.notna()
    seen_spend = picks.loc[seen, "spend"].sum()
    return {"total": total, "spend": spend, "creators": len(picks), "silent": int((~seen).sum()),
            "typical": typical, "top_share": float(each.max() / total) if total else 0.0,
            "per_lakh": total / spend * 1e5 if spend else 0.0,
            "seen_per_lakh": float((got[seen] * picks.loc[seen, "posts"]).sum() / seen_spend * 1e5) if seen_spend else 0.0,
            "fit": float(np.average(picks["fit"], weights=picks["spend"])) if spend else 0.0}


def greedy(ranked: pd.DataFrame, budget: int) -> pd.DataFrame:
    """Buy one post each down the ranking, then second posts, until the budget is spent."""
    posts, left = {}, budget
    for _ in range(2):
        for i, r in ranked.iterrows():
            if r["rate_inr"] <= left and r["rate_inr"] <= budget * optimizer.MAX_SHARE:
                posts[i] = posts.get(i, 0) + 1
                left -= r["rate_inr"]
    picks = ranked.loc[list(posts)].copy()
    picks["posts"] = [posts[i] for i in picks.index]
    picks["spend"] = picks["posts"] * picks["rate_inr"]
    return picks


def portfolios(pl: Planner, creators: pd.DataFrame) -> dict:
    t0 = pd.Timestamp(pl.meta["t0"])
    g = pl.goal(GOAL)
    pool = arbitrator.arbitrate(creators, g["fit"], "Balanced")
    hist = dp.history(pl.posts, t0)
    pool["reach"] = pool["creator_id"].map(hist.groupby("creator_id")["views"].sum())
    eligible = pool[pool["max_posts"] > 0]
    out = {"SpendRight AI (as shipped)": optimizer.optimise(pool, BUDGET)}
    plain = pool.assign(value=pool["p50"].astype(float), max_posts=2)
    out["SpendRight model only (no brand fit or rules)"] = optimizer.optimise(plain, BUDGET)
    rolling = plain.assign(value=plain["rolling_avg_views"])
    out["Same optimizer, rolling average instead of model"] = optimizer.optimise(rolling, BUDGET)
    out["Most-followed proxy (top total past views)"] = greedy(pool.sort_values("reach", ascending=False), BUDGET)
    out["Most-followed proxy, same brand-safety filter"] = greedy(eligible.sort_values("reach", ascending=False), BUDGET)
    relevant = eligible[eligible["fit"] >= 0.3]
    out["Most-followed, brand-relevant creators only (fit >= 0.3)"] = greedy(relevant.sort_values("reach", ascending=False), BUDGET)
    return out


BRIEFS = {"Sunscreen / college students": GOAL,
          "Smartphone / young men": "Launching a budget smartphone for young men, budget ₹10 lakh",
          "Snack / families": "We are promoting a new snack for families with ₹10 lakh",
          "Fashion / women": "A fashion clothing line for women, ₹10 lakh"}


def robustness(pl: Planner) -> pd.DataFrame:
    """Same frozen model, four briefs, two budgets. Nothing is chosen after seeing these."""
    rows = []
    for name, brief in BRIEFS.items():
        for budget in (600_000, 1_000_000):
            g = pl.goal(brief)
            pool = arbitrator.arbitrate(pl.creators, g["fit"], "Balanced")
            hist = dp.history(pl.posts, pd.Timestamp(pl.meta["t0"]))
            pool["reach"] = pool["creator_id"].map(hist.groupby("creator_id")["views"].sum())
            eligible = pool[pool["max_posts"] > 0].sort_values("reach", ascending=False)
            ours = actuals(pl, optimizer.optimise(pool, budget))
            big = actuals(pl, greedy(eligible, budget))
            rel = actuals(pl, greedy(eligible[eligible["fit"] >= 0.3], budget))
            rows.append({"Brief": name, "Budget": inr(budget), "SpendRight": views(ours["total"]),
                         "Most-followed": views(big["total"]), "Most-followed, relevant only": views(rel["total"]),
                         "Fit: ours / followed / relevant": f"{ours['fit']:.2f} / {big['fit']:.2f} / {rel['fit']:.2f}"})
    return pd.DataFrame(rows)


def check_4(pl: Planner):
    base = {name: actuals(pl, p) for name, p in portfolios(pl, pl.creators).items()}
    rng = np.random.default_rng(7)
    g = pl.goal(GOAL)
    pool = arbitrator.arbitrate(pl.creators, g["fit"], "Balanced")
    rand = [actuals(pl, greedy(pool.sample(frac=1, random_state=int(s)), BUDGET))["total"]
            for s in rng.integers(0, 1e9, 200)]
    t4 = pd.DataFrame([{"Portfolio": n, "Actual later views": views(r["total"]), "Spend": inr(r["spend"]),
                        "Views per ₹1 lakh": views(r["per_lakh"]), "Median-post basis": views(r["typical"]),
                        "Biggest creator share": f"{r['top_share']:.0%}", "Creators": r["creators"],
                        "No later post": r["silent"], "Per ₹1 lakh, posting creators only": views(r["seen_per_lakh"]),
                        "Brand fit": f"{r['fit']:.2f}"} for n, r in base.items()])

    cards = {"Tier card (shipped)": pl.creators["rate_inr"],
             "Price proportional to past views": (pl.creators["median_views"] * 0.25).clip(8000, 400000).round(),
             "One flat price (₹50,000)": pd.Series(50_000, index=pl.creators.index)}
    rows = []
    for name, rate in cards.items():
        res = {n: actuals(pl, p) for n, p in portfolios(pl, pl.creators.assign(rate_inr=rate.astype(int))).items()}
        rows.append({"Simulated rate card": name,
                     "SpendRight": views(res["SpendRight AI (as shipped)"]["total"]),
                     "Model only": views(res["SpendRight model only (no brand fit or rules)"]["total"]),
                     "Rolling avg": views(res["Same optimizer, rolling average instead of model"]["total"]),
                     "Most-followed": views(res["Most-followed proxy (top total past views)"]["total"])})

    names = list(base)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.barh(names[::-1], [base[n]["total"] / 1e6 for n in names][::-1], color="#C2410C")
    ax.axvline(np.median(rand) / 1e6, color="black", ls="--", lw=1, label="median random portfolio")
    ax.set_xlabel("Actual views on later posts, million (₹10 lakh budget, Simulated Rates)")
    ax.legend(fontsize=8); ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout(); fig.savefig(OUT / "check4_backtest.png", dpi=170); plt.close(fig)
    rand_info = (float(np.median(rand)), float(np.mean(np.array(rand) < base[names[0]]["total"])))
    return t4, pd.DataFrame(rows), rand_info


def trend_check(pl: Planner) -> pd.DataFrame:
    """Did topics labelled Rising actually gain engagement share after T0?"""
    t0 = pd.Timestamp(pl.meta["t0"])
    tr = trend_scout.forecast(pl.posts, t0)
    later = trend_scout.weekly_share(pl.posts[pl.posts["published_at"] >= t0]).mean()
    tr["change"] = tr["topic"].map(later).fillna(0) - tr["recent_share"]
    g = tr.groupby("label")["change"].agg(["size", "mean", lambda s: (s > 0).mean()])
    g.columns = ["Topics", "mean", "up"]
    return pd.DataFrame([{"Trend Scout label": i, "Topics": int(r.Topics), "Mean change in share after T0": f"{r['mean']*100:+.2f} pts",
                          "Share that went up": f"{r.up:.0%}"} for i, r in g.iterrows()])


def main() -> None:
    OUT.mkdir(exist_ok=True)
    pl = Planner()
    t1, ci, cal, tails = checks_1_to_3(pl)
    t4, cards, (rand_median, beat) = check_4(pl)
    tr = trend_check(pl)
    rob = robustness(pl)
    text = "\n\n".join([
        "# Validation results",
        f"Planning date T0 = {pl.meta['t0'][:10]}. History: {tails['history']:,} posts. Later posts scored: "
        f"{tails['test_posts']:,} from {tails['test_creators']} creators ({tails['eligible_share']:.0%} of all later posts; "
        "the rest come from creators with fewer than 3 earlier posts).",
        "Views, likes and comments are snapshot values recorded at trending time (Kaggle metadata). "
        "No follower counts exist in this dataset.",
        "## 1 and 2. Temporal test and baselines", table(t1), table(ci),
        "## 3. Calibration of the 80% range", table(cal),
        f"Below P10: {tails['below_p10']:.1%} (ideal 10%). Below P50: {tails['below_p50']:.1%} (ideal 50%). "
        f"Above P90: {tails['above_p90']:.1%} (ideal 10%). Median P90/P10 width: {tails['width']:.1f}x.",
        "## 4. ₹10,00,000 backtest", table(t4),
        f"Median of 200 random portfolios: {views(rand_median)}. SpendRight beat {beat:.0%} of them.",
        "### Sensitivity to the simulated rate card (actual later views)", table(cards),
        "Median-post basis uses each creator's median later post instead of the mean, so one viral video counts less. "
        "Brand fit is our own TF-IDF score, not an outcome.",
        "### Robustness across briefs and budgets (actual later views)", table(rob),
        "## Extra: Trend Scout direction check", table(tr)])
    (OUT / "results.md").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

"""Influencer Intel: LightGBM quantile regression with split-conformal (CQR) calibration.

Target: log(views of a later post) - log(creator's median views known at the planning date).
All features are frozen at the planning date, so training mirrors how the model is used.
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from agents import trend_scout

QUANTILES = (0.10, 0.50, 0.90)
MIN_POSTS = 3
CAL_DAYS = 28
HORIZON_DAYS = 42
FEATURES = ["n_posts", "base", "spread", "last_ratio", "recent_ratio", "like_rate", "comment_rate",
            "posts_per_week", "days_since_last", "topic_slope", "topic_share", "category_code"]


def creator_features(posts: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
    h = posts[(posts["published_at"] < t) & (posts["observed_at"] < t)].sort_values("published_at", kind="stable").copy()
    h["logv"] = np.log(h["views"])
    h["lr"] = h["likes"] / h["views"]
    h["cr"] = h["comments"] / h["views"]
    g = h.groupby("creator_id", sort=True)
    f = g.agg(n_posts=("logv", "size"), base=("logv", "median"), spread=("logv", "std"),
              last=("logv", "last"), like_rate=("lr", "median"), comment_rate=("cr", "median"),
              first_at=("published_at", "first"), last_at=("published_at", "last"),
              median_views=("views", "median"))
    f["recent_ratio"] = g["logv"].apply(lambda s: s.tail(3).mean()) - f["base"]
    f["rolling_avg_views"] = g["views"].apply(lambda s: s.tail(5).mean())
    f = f[f["n_posts"] >= MIN_POSTS].copy()
    f["last_ratio"] = f["last"] - f["base"]
    span = (f["last_at"] - f["first_at"]).dt.total_seconds() / 86400
    f["posts_per_week"] = f["n_posts"] / (span / 7).clip(lower=1)
    f["days_since_last"] = (t - f["last_at"]).dt.total_seconds() / 86400
    f["category"] = g["category"].agg(lambda s: s.mode().iat[0]).reindex(f.index)
    tr = trend_scout.forecast(posts, t).set_index("topic")
    f["topic_slope"] = f["category"].map(tr["slope_per_week"]).fillna(0.0)
    f["topic_share"] = f["category"].map(tr["recent_share"]).fillna(0.0)
    cats = sorted(posts["category"].unique())
    f["category_code"] = f["category"].map({c: i for i, c in enumerate(cats)}).astype(int)
    return f.reset_index()


def samples(posts: pd.DataFrame, cutoff: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Posts published in [cutoff, end) and snapshotted before end, with features frozen at cutoff."""
    f = creator_features(posts, cutoff)
    y = posts[(posts["published_at"] >= cutoff) & (posts["published_at"] < end) & (posts["observed_at"] < end)]
    s = y[["creator_id", "post_id", "views"]].merge(f, on="creator_id", suffixes=("", "_hist"))
    s["y"] = np.log(s["views"]) - s["base"]
    return s


def train(posts: pd.DataFrame, t0: pd.Timestamp) -> dict:
    t_cal = t0 - pd.Timedelta(days=CAL_DAYS)
    start = posts["observed_at"].min() + pd.Timedelta(days=42)
    frames, c = [], start.normalize()
    while c <= t_cal - pd.Timedelta(days=14):
        frames.append(samples(posts, c, min(c + pd.Timedelta(days=HORIZON_DAYS), t_cal)))
        c += pd.Timedelta(days=14)
    tr = pd.concat(frames, ignore_index=True)
    cal = samples(posts, t_cal, t0)
    if len(tr) < 200 or len(cal) < 50:
        raise ValueError(f"Not enough history: {len(tr)} training and {len(cal)} calibration rows.")
    models = {q: LGBMRegressor(objective="quantile", alpha=q, n_estimators=300, learning_rate=0.02,
                               num_leaves=15, min_child_samples=60, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, reg_lambda=1.0, random_state=7, n_jobs=1,
                               deterministic=True, force_row_wise=True, verbose=-1)
                 .fit(tr[FEATURES], tr["y"], categorical_feature=["category_code"]) for q in QUANTILES}
    lo, hi = models[0.10].predict(cal[FEATURES]), models[0.90].predict(cal[FEATURES])
    score = np.maximum(lo - cal["y"].to_numpy(), cal["y"].to_numpy() - hi)
    level = min(1.0, np.ceil((len(score) + 1) * 0.80) / len(score))
    q_hat = float(np.quantile(score, level, method="higher"))
    info = {"train_rows": len(tr), "calibration_rows": len(cal), "conformal_adjustment_log": round(q_hat, 4),
            "calibration_start": str(t_cal.date())}
    return {"models": models, "q_hat": q_hat, "info": info}


def predict(model: dict, posts: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
    """Next-post interval per eligible creator, in views, as of time t."""
    f = creator_features(posts, t)
    raw = {q: m.predict(f[FEATURES]) for q, m in model["models"].items()}
    lo, mid, hi = raw[0.10] - model["q_hat"], raw[0.50], raw[0.90] + model["q_hat"]
    stacked = np.sort(np.vstack([lo, mid, hi]), axis=0)  # no quantile crossing
    for name, ratio in zip(("p10", "p50", "p90"), stacked):
        f[name] = np.exp(f["base"] + ratio).round()
    f["vs_usual"] = (f["p50"] / f["median_views"]).round(2)
    f["engagement_rate"] = f["like_rate"] + f["comment_rate"]
    keep = ["creator_id", "category", "n_posts", "median_views", "rolling_avg_views", "days_since_last",
            "engagement_rate", "p10", "p50", "p90", "vs_usual"]
    return f[keep]

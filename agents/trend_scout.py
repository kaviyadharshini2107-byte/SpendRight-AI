"""Trend Scout: slope of weekly topic engagement velocity, using only data known before the cutoff."""
import numpy as np
import pandas as pd

WEEKS = 8
THRESHOLD = 0.03  # +/-3% per week


def weekly_share(posts: pd.DataFrame) -> pd.DataFrame:
    """Share of each week's engagement velocity (likes+comments per day live) held by each topic."""
    age = (posts["observed_at"] - posts["published_at"]).dt.total_seconds().div(86400).clip(lower=1)
    velocity = (posts["likes"] + posts["comments"]) / age
    week = posts["observed_at"].dt.tz_localize(None).dt.to_period("W")
    table = velocity.groupby([week, posts["category"]]).sum().unstack(fill_value=0)
    return table.div(table.sum(axis=1), axis=0)


def forecast(posts: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
    hist = posts[(posts["published_at"] < t) & (posts["observed_at"] < t)]
    share = weekly_share(hist)
    share = share[share.index.end_time < t.tz_localize(None)].tail(WEEKS)  # complete weeks only
    rows = []
    x = np.arange(len(share))
    for topic in share.columns:
        y = np.log(share[topic].to_numpy() + 0.005)
        slope = float(np.polyfit(x, y, 1)[0]) if len(x) >= 3 else 0.0
        label = "Rising" if slope > THRESHOLD else "Declining" if slope < -THRESHOLD else "Stable"
        rows.append((topic, slope, label, float(share[topic].tail(4).mean())))
    return pd.DataFrame(rows, columns=["topic", "slope_per_week", "label", "recent_share"])

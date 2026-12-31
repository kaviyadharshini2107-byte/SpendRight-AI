"""Load raw YouTube trending data, anonymise creators, build the T0 split, rate card and agent scores.

Run:  python data_pipeline.py
Raw files go in data/ (never committed). Anonymised outputs go to data/processed/.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = DATA / "processed"
SALT = "spendright-v1"
MIN_POSTS = 3
MIN_CREATORS_PER_TERM = 15  # rarer words (incl. channel names) are never written to disk

CATEGORIES = {1: "Film & Animation", 2: "Autos & Vehicles", 10: "Music", 15: "Pets & Animals",
              17: "Sports", 19: "Travel & Events", 20: "Gaming", 22: "People & Blogs", 23: "Comedy",
              24: "Entertainment", 25: "News & Politics", 26: "Howto & Style", 27: "Education",
              28: "Science & Technology", 29: "Nonprofits & Activism", 30: "Movies", 43: "Shows"}

SCHEMA_PRIMARY = {"channel_id": "channel", "video_published_at": "published_at", "video_title": "title",
                  "video_tags": "tags", "video_category_id": "category", "video_view_count": "views",
                  "video_like_count": "likes", "video_comment_count": "comments"}
SCHEMA_FALLBACK = {"channel_title": "channel", "publish_time": "published_at", "title": "title",
                   "tags": "tags", "category_id": "category", "views": "views", "likes": "likes",
                   "comment_count": "comments"}


def detect_file() -> tuple[Path, dict]:
    """Prefer Dataset 1 (Parquet/CSV with channel_id); otherwise INvideos.csv."""
    files = sorted(DATA.glob("*.parquet")) + sorted(DATA.glob("*.csv"))
    for schema in (SCHEMA_PRIMARY, SCHEMA_FALLBACK):
        ranked = sorted(files, key=lambda p: (p.name != "INvideos.csv") if schema is SCHEMA_FALLBACK else 0)
        for f in ranked:
            if f.suffix == ".parquet":
                import pyarrow.parquet as pq  # only needed for Dataset 1 Parquet
                cols = pq.ParquetFile(f).schema.names
            else:
                cols = pd.read_csv(f, nrows=0, encoding_errors="replace").columns
            if set(schema) <= set(cols):
                return f, schema
    raise FileNotFoundError(f"No supported dataset in {DATA}. Put Dataset 1 or INvideos.csv there.")


def load_raw() -> tuple[pd.DataFrame, str]:
    path, schema = detect_file()
    raw = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, encoding_errors="replace", low_memory=False)
    country = next((c for c in raw.columns if "trending_country" in c), None)
    if country is not None:
        india = raw[raw[country].astype(str).str.lower().isin(["in", "india"])]
        raw = india if len(india) else raw
    trend_col = next((c for c in raw.columns if "trending" in c and "date" in c), None)
    df = raw.rename(columns=schema)
    df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce", utc=True)
    if trend_col:
        s = raw[trend_col].astype(str)
        fmt = "%y.%d.%m" if re.fullmatch(r"\d\d\.\d\d\.\d\d", s.iloc[0]) else None
        seen = pd.to_datetime(s, format=fmt, errors="coerce", utc=True)
        df["observed_at"] = seen + pd.Timedelta(hours=23, minutes=59)
    else:  # no snapshot date: assume a post is observed 3 days after publishing
        df["observed_at"] = df["published_at"] + pd.Timedelta(days=3)
    for c in ("views", "likes", "comments", "category"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if "video_error_or_removed" in df:
        df = df[df["video_error_or_removed"].astype(str) != "True"]
    df = df.dropna(subset=["channel", "published_at", "observed_at", "views"])
    df = df[df["views"] > 0]
    return df, path.name


def strip_names(captions: pd.Series, channels: pd.Series) -> list:
    """Remove every channel's name phrase, and each creator's own name words, from captions."""
    from intent import AUDIENCES, PRODUCTS

    topical = {w for words in (*PRODUCTS.values(), *AUDIENCES.values()) for w in words.split()}
    token = lambda text: re.findall(r"[a-z]{3,}", text.lower())
    phrases, joined = defaultdict(set), set()
    for name in channels.unique():
        parts = token(name)
        squashed = re.sub(r"[^a-z]", "", name.lower())
        if parts:
            phrases[parts[0]].add(tuple(parts))
        if len(squashed) >= 3 and squashed not in topical:
            joined.add(squashed)
    cleaned = []
    for caption, name in zip(captions, channels):
        words = token(caption)
        drop = set()
        for i, w in enumerate(words):
            for phrase in phrases.get(w, ()):
                if tuple(words[i:i + len(phrase)]) == phrase:
                    drop.update(range(i, i + len(phrase)))
        own = set(token(name)) - topical
        cleaned.append(" ".join(w for i, w in enumerate(words) if i not in drop and w not in own and w not in joined))
    return cleaned


def anonymise(df: pd.DataFrame) -> pd.DataFrame:
    """One row per video (first snapshot), channel replaced by Creator_NN. The mapping is never saved."""
    df = df.sort_values("observed_at", kind="stable")
    # video_id is corrupted to '#NAME?' in part of the CSV, so de-duplicate on content instead.
    df = df.drop_duplicates(subset=["channel", "title", "published_at"], keep="first").copy()
    names = sorted(df["channel"].astype(str).unique(),
                   key=lambda n: hashlib.sha256((SALT + n).encode()).hexdigest())
    ids = {n: f"Creator_{i:02d}" for i, n in enumerate(names, 1)}
    df["creator_id"] = df["channel"].astype(str).map(ids)
    df = df.sort_values(["published_at", "creator_id"], kind="stable").reset_index(drop=True)
    df["post_id"] = [f"P{i:06d}" for i in range(1, len(df) + 1)]
    tags = df["tags"].fillna("").astype(str).str.replace("[none]", "", regex=False)
    df["caption"] = (df["title"].fillna("").astype(str) + " " + tags.str.replace(r'[|"]+', " ", regex=True)).str.lower()
    df["category"] = df["category"].fillna(0).astype(int).map(CATEGORIES).fillna("Other")
    df[["likes", "comments"]] = df[["likes", "comments"]].fillna(0)
    df["caption"] = strip_names(df["caption"], df["channel"].astype(str))
    return df[["creator_id", "post_id", "published_at", "observed_at", "caption", "category",
               "views", "likes", "comments"]]


def scrub_captions(posts: pd.DataFrame) -> pd.DataFrame:
    """Keep only widely shared words, in alphabetical order, so names and phrases cannot be read back."""
    tok = posts["caption"].str.findall(r"[a-z]{3,}")
    users = defaultdict(set)
    for cid, words in zip(posts["creator_id"], tok):
        for w in words:
            users[w].add(cid)
    keep = {w for w, s in users.items() if len(s) >= MIN_CREATORS_PER_TERM}
    return posts.assign(caption=[" ".join(sorted(w for w in words if w in keep)) for words in tok])


def split_time(posts: pd.DataFrame) -> pd.Timestamp:
    return posts["published_at"].quantile(0.80).normalize()


def history(posts: pd.DataFrame, t: pd.Timestamp) -> pd.DataFrame:
    """Only what was knowable at time t: published AND snapshotted before t."""
    return posts[(posts["published_at"] < t) & (posts["observed_at"] < t)]


def _hash_unit(key: str) -> float:
    return int(hashlib.sha256((SALT + key).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


TIERS = [(50_000, "Nano", 12_000), (200_000, "Micro", 35_000), (600_000, "Mid", 80_000),
         (1_500_000, "Macro", 160_000), (float("inf"), "Mega", 300_000)]


def rate_card(median_views: pd.Series) -> pd.DataFrame:
    """Deterministic tier price (pre-T0 median views) with a fixed +/-15% per-creator spread."""
    rows = []
    for cid, mv in median_views.items():
        _, tier, base = next(t for t in TIERS if mv < t[0])
        rate = int(round(base * (0.85 + 0.30 * _hash_unit(cid)), -2))
        rows.append((cid, tier, rate, "Simulated Rate"))
    return pd.DataFrame(rows, columns=["creator_id", "tier", "rate_inr", "label"])


def prepare() -> tuple[pd.DataFrame, pd.Timestamp, str]:
    raw, source = load_raw()
    posts = scrub_captions(anonymise(raw))
    return posts, split_time(posts), source


def load_processed() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    posts = pd.read_csv(OUT / "posts.csv.gz", parse_dates=["published_at", "observed_at"], keep_default_na=False)
    creators = pd.read_csv(OUT / "creators.csv", keep_default_na=False)
    meta = json.loads((OUT / "meta.json").read_text())
    return posts, creators, meta


def main() -> None:
    from agents import campaign_auditor, influencer_intel, trend_scout

    OUT.mkdir(parents=True, exist_ok=True)
    posts, t0, source = prepare()
    hist = history(posts, t0)
    model = influencer_intel.train(posts, t0)
    preds = influencer_intel.predict(model, posts, t0)
    trends = trend_scout.forecast(posts, t0)
    audit = campaign_auditor.audit(hist, preds["creator_id"])
    creators = preds.merge(audit, on="creator_id", how="left")
    creators["trend"] = creators["category"].map(trends.set_index("topic")["label"]).fillna("Stable")
    rates = rate_card(creators.set_index("creator_id")["median_views"])
    creators = creators.merge(rates.drop(columns="label"), on="creator_id")

    posts.to_csv(OUT / "posts.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    creators.to_csv(OUT / "creators.csv", index=False)
    rates.to_csv(OUT / "simulated_rates.csv", index=False)
    trends.to_csv(OUT / "trends.csv", index=False)
    meta = {"source_file": source, "t0": t0.isoformat(), "posts": len(posts),
            "creators_total": int(posts["creator_id"].nunique()), "creators_eligible": len(creators),
            "history_posts": len(hist), "test_posts": int((posts["published_at"] >= t0).sum()),
            "excluded_snapshot_after_t0": int(((posts["published_at"] < t0) & (posts["observed_at"] >= t0)).sum()),
            "first_snapshot": str(posts["observed_at"].min().date()),
            "last_snapshot": str(posts["observed_at"].max().date()), "model": model["info"]}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print(creators["trend"].value_counts().to_dict(), "flagged:", int(creators["flagged"].sum()))


if __name__ == "__main__":
    main()

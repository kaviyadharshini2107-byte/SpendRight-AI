"""Campaign Auditor: unusual engagement patterns (Isolation Forest + robust z) and TF-IDF brand fit.

A flag means "Needs manual check". It is not a finding of wrongdoing.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

Z_LIMIT = 3.0


def _robust_z(s: pd.Series) -> pd.Series:
    mad = (s - s.median()).abs().median() * 1.4826
    return (s - s.median()) / (mad if mad > 1e-9 else 1.0)


def audit(history: pd.DataFrame, creator_ids: pd.Series) -> pd.DataFrame:
    h = history.copy()
    h["log_like"] = np.log((h["likes"] + 1) / h["views"])
    h["log_comment"] = np.log((h["comments"] + 1) / h["views"])
    h["log_views"] = np.log(h["views"])
    g = h.groupby("creator_id")
    f = pd.DataFrame({
        "like": g["log_like"].median(), "comment": g["log_comment"].median(),
        "like_sd": g["log_like"].std(), "spike": g["log_views"].max() - g["log_views"].median(),
        "category": g["category"].agg(lambda s: s.mode().iat[0])}).loc[list(creator_ids)].fillna(0)
    # Compare engagement against creators in the same topic, not the whole platform.
    z = pd.DataFrame({
        "like-to-view ratio": f.groupby("category")["like"].transform(_robust_z),
        "comment-to-view ratio": f.groupby("category")["comment"].transform(_robust_z),
        "view spike vs own usual": _robust_z(f["spike"])}, index=f.index)
    forest = IsolationForest(n_estimators=200, contamination=0.06, random_state=7)
    X = f[["like", "comment", "like_sd", "spike"]]
    outlier = forest.fit_predict(X) == -1
    extreme = z.abs().max(axis=1) > Z_LIMIT
    flagged = extreme | (outlier & (z.abs().max(axis=1) > 2.0))
    worst = z.abs().idxmax(axis=1)
    reason = [f"{w} is unusually {'high' if z.loc[i, w] > 0 else 'low'} (z={z.loc[i, w]:+.1f})" if flag else ""
              for i, w, flag in zip(z.index, worst, flagged)]
    return pd.DataFrame({"creator_id": f.index, "flagged": flagged.to_numpy(), "flag_reason": reason})


class BrandFit:
    """TF-IDF cosine similarity between the campaign brief and each creator's past captions."""

    def __init__(self, history: pd.DataFrame, creator_ids):
        docs = history.groupby("creator_id").apply(
            lambda d: " ".join(d["caption"]) + " " + " ".join(d["category"].str.lower()), include_groups=False)
        self.ids = list(creator_ids)
        self.vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, max_features=6000,
                                   token_pattern=r"[a-z]{3,}")
        self.matrix = self.vec.fit_transform(docs.reindex(self.ids).fillna(""))

    def score(self, product_terms: list, audience_terms: list) -> pd.Series:
        parts = []
        for terms, weight in ((product_terms, 0.65), (audience_terms, 0.35)):
            sim = cosine_similarity(self.vec.transform([" ".join(terms)]), self.matrix)[0] if terms else np.zeros(len(self.ids))
            top = np.quantile(sim, 0.98) if sim.max() > 0 else 1.0
            parts.append(weight * np.clip(sim / (top or sim.max() or 1.0), 0, 1))
        return pd.Series(parts[0] + parts[1], index=self.ids)

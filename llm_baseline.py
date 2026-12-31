"""Optional check-2 baseline: ask a real language model to guess from the same pre-T0 information.

Put LLM_API_URL, LLM_API_KEY, LLM_MODEL in .streamlit/secrets.toml (OpenAI-compatible chat endpoint), then:
    python llm_baseline.py && python evaluate.py
Guesses are cached in outputs/llm_guesses.csv, so evaluation is reproducible afterwards.
"""
import re
import sys
import time
from pathlib import Path

import pandas as pd

import data_pipeline as dp
import intent

CACHE = Path(__file__).parent / "outputs" / "llm_guesses.csv"


def main() -> None:
    if not intent.llm_settings():
        sys.exit("Add LLM_API_URL, LLM_API_KEY and LLM_MODEL to .streamlit/secrets.toml first. No guesses were made.")
    posts, creators, meta = dp.load_processed()
    t0 = pd.Timestamp(meta["t0"])
    hist = dp.history(posts, t0).sort_values("published_at")
    wanted = set(posts.loc[posts["published_at"] >= t0, "creator_id"]) & set(creators["creator_id"])
    done = dict(pd.read_csv(CACHE).values) if CACHE.exists() else {}
    failures = 0
    for i, cid in enumerate(sorted(wanted - set(done)), 1):
        h = hist[hist["creator_id"] == cid]
        prompt = (f"A YouTube creator in the {h['category'].mode().iat[0]} category (India). Views of their recent "
                  f"posts, oldest first: {h['views'].tail(10).astype(int).tolist()}. Guess the views of their next "
                  "post. Reply with one integer only.")
        reply = intent.llm_chat(prompt)
        if reply is None and "429" in intent.LAST_ERROR:  # rate limit: wait once, then retry
            time.sleep(60)
            reply = intent.llm_chat(prompt)
        if reply is None:
            failures += 1
            print("Call failed:", intent.LAST_ERROR)
            if failures >= 5:
                break
        else:
            failures = 0
        time.sleep(4)  # stay under free-tier per-minute limits
        m = re.search(r"\d[\d,]*", reply or "")
        if m:
            done[cid] = int(m.group().replace(",", ""))
        if i % 20 == 0 or i == 1:
            pd.DataFrame(done.items(), columns=["creator_id", "guess"]).to_csv(CACHE, index=False)
            print(f"{len(done)}/{len(wanted)}")
    pd.DataFrame(done.items(), columns=["creator_id", "guess"]).to_csv(CACHE, index=False)
    print(f"Saved {len(done)} of {len(wanted)} guesses to {CACHE}")


if __name__ == "__main__":
    main()

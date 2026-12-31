# SpendRight AI

A one-screen campaign planning co-pilot: say the goal and budget, get a creator spending plan with ranges, push back, approve.
Built for EnCode "Spend It Right".

## Reproduce (3 commands, Python 3.11+)

Place `INvideos.csv` (Kaggle `datasnaek/youtube-new`) or Dataset 1 (`canerkonuk/youtube-trending-videos-global`) in `data/`, then:

```bash
pip install -r requirements.txt
python data_pipeline.py && python evaluate.py && python make_report.py
streamlit run app.py
```

The anonymised outputs in `data/processed/` are committed, so the app also runs without the raw file.
Tests: `pip install pytest && python -m pytest -q`.

## System design

```
data/ (raw, git-ignored) ─> data_pipeline.py ─ anonymise, T0 split, Simulated Rates
                                   │
      agents/trend_scout.py   agents/influencer_intel.py   agents/campaign_auditor.py
                                   │
                        agents/arbitrator.py ─> agents/optimizer.py (PuLP)
                                   │
     intent.py (goal, pushback) ─> planner.py (plan, diff, why-not, brief) ─> app.py
```

Training happens once in `data_pipeline.py`. The app only optimises over saved predictions, so re-planning is fast.

## What the results say

See `outputs/results.md`. In short: the 80% range covered 80.2% of later posts; the model beat three non-LLM baselines
on log error; the shipped portfolio did **not** beat a most-followed (reach) proxy on raw views.

## Privacy

Creators appear only as `Creator_NN`. The name mapping is never saved. Stored captions drop channel-name phrases, the creator's
own name words and rare words, and are sorted alphabetically. Do not commit the raw Kaggle files. Matching exact view counts against the public source could still
re-identify a channel. All prices are **Simulated Rates**. A flag means "Needs manual check", nothing more.

## Language model

Create `.streamlit/secrets.toml` (git-ignored) with any OpenAI-compatible chat endpoint:

```toml
LLM_API_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
LLM_API_KEY = "your key"
LLM_MODEL = "gemini-3.8-flash"
```

It reads free-form requests, answers questions and writes a short note (`copilot.py`). It never supplies budgets,
views or prices, and replies with numbers that are not in the plan are discarded. Without a key, rules are used.
Check 2 language-model baseline: `python llm_baseline.py && python evaluate.py && python make_report.py`.

## Deploy to Streamlit Community Cloud

Push to GitHub, create an app with main file `app.py`. `packages.txt` installs `libgomp1` for LightGBM.
For the model, paste the same three lines into the app's Secrets.

## Known limits

Trending-only India data from 2017-18, no follower counts (reach proxy used), rule-based parsing by default,
and a Trend Scout whose "Rising" call did not hold after the planning date.

## Data licence

Check the licence shown on the dataset's Kaggle page before publishing.

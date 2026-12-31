# SpendRight AI: spend it right, before it is spent

EnCode, Code to Innovate (UDGAM '27). Problem statement: Spend It Right.

## 1. Problem

A brand manager has a goal and a budget, and must pay creators before knowing how content will perform. Familiar names get the money, and databases add data without making the decision. SpendRight takes one sentence, proposes a plan with a range, says what it gave up, and re-plans when the manager disagrees.

## 2. Solution and architecture

One screen: goal, three-step sensitivity control, plain-English pushback, before/after strip, plan, disagreements, risks, approval and export.

```
goal sentence ─> intent parser (rules; LLM adds words, reads requests, explains)
                        │
   Trend Scout ──── Influencer Intel ──── Campaign Auditor
   topic slope      LightGBM P10/P50/P90   Isolation Forest + z, TF-IDF fit
                        │
               Deterministic arbitrator (rules A1-A6)
                        │
               PuLP optimizer (budget, 25% cap, audience pockets)
                        │
        one plan + held-back badges + risks + approval brief
```

With a model key, a language model reads free-form requests, answers questions and writes a short note from the finished plan; a reply containing a number not found in the plan is discarded. No language model produces a number. Budgets come from the manager's words, predictions from the trained model, prices from a Simulated Rate card.

## 3. Data and rate card

Source: public Kaggle dataset datasnaek/youtube-new, file INvideos.csv (India trending videos, snapshots from 14 Nov 2017 to 14 Jun 2018). One row per video, first trending snapshot: 16,785 posts from 1,425 channels. 825 creators have at least 3 posts before the planning date and can be scored. The loader also accepts Dataset 1 (canerkonuk/youtube-trending-videos-global); it was not used for these results.

**Privacy.** Channel names become Creator_NN before anything is saved. Stored captions drop channel-name phrases and each creator's own name words, keep only words used by at least 15 creators, and are stored in alphabetical order. No creator was contacted. Exact view counts could still be matched back to the public source, so anonymisation is not absolute.

**Time split.** T0 = 24 Apr 2018 (80th percentile of publish dates). Training uses only posts both published and snapshotted before T0.

**Simulated Rate card.** Tier by median pre-T0 views, with a fixed ±15% spread per creator: Nano (<50K) ₹12,000; Micro (<200K) ₹35,000; Mid (<600K) ₹80,000; Macro (<1.5M) ₹1,60,000; Mega ₹3,00,000. These are assumptions, not market prices.

**Snapshot fields.** Views, likes and comments were recorded at scrape time (Kaggle metadata). They are not lifetime totals. The dataset has no follower counts.

## 4. Agents, arbitration and optimizer

**Trend Scout.** Each topic is a YouTube category. It fits a slope to eight weeks of the topic's share of engagement velocity; above +3% a week is Rising, below -3% Declining.

**Influencer Intel.** Three LightGBM quantile models (0.10, 0.50, 0.90) predict log views relative to the creator's own median. Features are frozen at the planning date: history size, level, spread, recent momentum, engagement rates, posting frequency, recency and topic trend. Training uses rolling cutoffs. The last 28 days before T0 are held out for split-conformal calibration (CQR). Calibration is time-ordered, so the 80% guarantee is approximate under drift.

**Campaign Auditor.** Isolation Forest plus robust z-scores on like and comment ratios (within topic) and view spikes. A flag reads "Needs manual check"; it is not an accusation. Brand fit is TF-IDF cosine similarity between the brief and past captions, 65% product words and 35% audience words.

**Arbitrator.** Flagged: value x0.6 and one post (Aggressive x0.8; Conservative excludes). Rising and flagged: no trend bonus, and a "Why we held back" badge. Rising +10% (Aggressive +25%), Declining -10%. Fewer than 5 posts: -15%, one post. Value scales by 0.20 + 0.80 x brand fit. News channels are excluded unless allowed.

**Optimizer.** Integer program over 0, 1 or 2 posts per creator; the second is worth 70%. No creator takes over 25% of budget, and extra creators from one audience cluster are penalised. A pin overrides the cap and the audit, and stays labelled. A re-plan takes well under 200 ms on the development machine.

## 5. Validation results

### Checks 1 and 2: later posts and baselines

{{table:0}}

{{table:1}}

The model has the lowest absolute, median percentage and log error. Its MAPE is worse than the creator-median and heuristic baselines, because MAPE punishes over-prediction on very small videos. The gain is real but modest.

{{llm}}

### Check 3: is the 80% range honest?

{{table:2}}

Coverage is on target overall. It is weakest for creators with 3-4 posts and drifts down further from T0. The ranges are wide: the high estimate is typically about five times the low one.

### Check 4: ₹10,00,000 backtest

{{table:3}}

**The shipped plan does not beat reach on raw views.** The most-followed proxy delivered more, and the rolling-average optimizer far more. The rolling average bought view spikes: one flagged creator supplied over half of its total, and its brand fit is near zero. On the median-post basis the shipped plan and the most-followed proxy are close. Among brand-relevant creators only, the shipped plan did better at this budget.

{{table:4}}

Against the most-followed proxy, SpendRight is behind on the tier card and when price follows past views, and ahead at a flat price. The result depends heavily on prices we had to simulate.

{{table:5}}

Across four briefs and two budgets, SpendRight loses to the unfiltered most-followed proxy in all eight. It beats the brand-relevant version in seven of eight; it loses on sunscreen at ₹6,00,000.

## 6. Honest limits

- **Trend Scout did not forecast well here.** All four topics it called Rising lost engagement share after T0. It moves the plan by about 10%, and should not be trusted alone.
- **Trending-only data.** Every video trended, so estimates are conditional on trending. A normal sponsored post may do much worse.
- **Channels, not only creators.** Many are broadcasters or media houses. Data is from 2017-18.
- **Audience overlap** is approximated by caption clusters; no audience data exists.
- **Flags and brand fit are unvalidated.** There are no ground-truth labels, and fit is our own text score.
- **Campaign totals** are sums of per-post estimates, not a calibrated campaign-level range.
- **Missing later posts** count as zero in the backtest; the table also shows the alternative.
- **Without a model key**, understanding and answers are rule-based and limited. The number check does not catch wrong wording or numbers spelled out in words.

**Next:** test one paid post per pick before full spend, retrain on sponsored-post outcomes, and add real rates and audience data.

"""PuLP integer program: buy 0-2 posts per creator to maximise risk-adjusted views within budget."""
import pandas as pd
import pulp

SECOND_POST = 0.70      # diminishing return for a second post to the same audience
MAX_SHARE = 0.25        # no creator takes more than 25% of the budget
OVERLAP_PENALTY = 0.25  # per extra creator in the same audience pocket, as a share of a typical pick
POOL = 140


def optimise(c: pd.DataFrame, budget: int, pinned=(), excluded=(), max_share: float = MAX_SHARE,
             overlap: float = OVERLAP_PENALTY) -> pd.DataFrame:
    pinned, excluded = set(pinned), set(excluded)
    c = c[~c["creator_id"].isin(excluded)].copy()
    pin = c["creator_id"].isin(pinned)
    c.loc[pin, "max_posts"] = c.loc[pin, "max_posts"].clip(lower=1)
    ok = c[(c["max_posts"] > 0) & (c["rate_inr"] <= budget * max_share) & (c["value"] > 0)]
    # Candidate pruning keeps the solve fast: best value per rupee, best absolute value, and pins.
    pool = pd.concat([ok.loc[(ok["value"] / ok["rate_inr"]).nlargest(POOL).index],
                      ok.loc[ok["value"].nlargest(40).index], c[c["creator_id"].isin(pinned)]])
    pool = pool[~pool.index.duplicated()].sort_values("creator_id")
    empty = pool.assign(posts=0, spend=0).iloc[0:0]
    if pool.empty:
        return empty
    prob = pulp.LpProblem("spendright", pulp.LpMaximize)
    x = {(i, k): pulp.LpVariable(f"x_{i}_{k}", cat="Binary") for i in pool.index for k in (1, 2)}
    typical = float(pool["value"].quantile(0.75))
    extra = {p: pulp.LpVariable(f"e_{p}", lowBound=0) for p in pool["pocket"].unique()}
    prob += (pulp.lpSum(x[i, 1] * pool.at[i, "value"] + x[i, 2] * pool.at[i, "value"] * SECOND_POST
                        for i in pool.index)
             - overlap * typical * pulp.lpSum(extra.values()))
    prob += pulp.lpSum((x[i, 1] + x[i, 2]) * int(pool.at[i, "rate_inr"]) for i in pool.index) <= budget
    for i in pool.index:
        r = pool.loc[i]
        prob += x[i, 2] <= x[i, 1]
        if r["max_posts"] < 2 or 2 * r["rate_inr"] > budget * max_share:
            prob += x[i, 2] == 0
        if r["creator_id"] in pinned:
            prob += x[i, 1] == 1
    for p, e in extra.items():
        prob += e >= pulp.lpSum(x[i, 1] for i in pool.index[pool["pocket"] == p]) - 1
    status = prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=2, gapRel=0.01, threads=1))
    if pulp.LpStatus[status] == "Infeasible":
        return empty
    pool["posts"] = [int(round((x[i, 1].value() or 0) + (x[i, 2].value() or 0))) for i in pool.index]
    plan = pool[pool["posts"] > 0].copy()
    plan["spend"] = plan["posts"] * plan["rate_inr"]
    if plan["spend"].sum() > budget:  # guards against a time-limited solve returning an invalid point
        return empty
    return plan.sort_values(["spend", "creator_id"], ascending=[False, True])

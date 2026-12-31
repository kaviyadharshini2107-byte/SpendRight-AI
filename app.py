"""SpendRight AI: one screen from goal to approved plan.  Run: streamlit run app.py"""
import html

import streamlit as st

import copilot
import data_pipeline as dp
from intent import parse_pushback
from planner import Planner, inr, views

st.set_page_config(page_title="SpendRight AI", page_icon="🎯", layout="wide")
EXAMPLE = "We are launching a matte sunscreen for college students and we have ₹10,00,000"
MODES = ["Conservative", "Balanced", "Aggressive"]
MODE_HELP = {"Conservative": "protects the low estimate (P10); manual-check creators excluded",
             "Balanced": "maximises the median estimate (P50)",
             "Aggressive": "chases the high estimate (P90) and rising topics"}

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;600;800&display=swap');
.stApp{background:radial-gradient(900px 500px at 8% -5%,#ffe4d5,transparent 60%),radial-gradient(900px 500px at 100% 0%,#ede9fe,transparent 55%),#fbfaff}
.stApp h1,.stApp h2,.stApp p,.stApp label,.stApp button,.stApp input,.card,.hero{font-family:'Plus Jakarta Sans',system-ui,sans-serif}
[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:2rem;max-width:900px}
.brand{text-align:center;margin-bottom:12px}
.brand .name{font-size:2.5rem;font-weight:800;background:linear-gradient(90deg,#ea580c,#db2777,#7c3aed);-webkit-background-clip:text;color:transparent}
.brand .tag{color:#6b6478}
.stTextInput input{padding:14px 16px;font-size:1rem}
.stTextInput [data-baseweb="input"]{border-radius:14px;background:#fff;box-shadow:0 6px 20px rgba(76,29,149,.08)}
.stButton button,.stDownloadButton button{border-radius:999px;border:1px solid #e9e3f5;background:#fff;font-weight:600;transition:.15s}
.stButton button:hover{transform:translateY(-2px);box-shadow:0 8px 18px rgba(124,58,237,.18)}
.stButton button[kind="primary"]{background:linear-gradient(90deg,#ea580c,#db2777,#7c3aed);border:0;color:#fff;padding:.7rem}
[data-testid="stExpander"] details{border-radius:14px;background:#fff;border:1px solid #ece8f6}
.hero{border-radius:24px;padding:28px 30px;margin:10px 0 18px;color:#fff;background:linear-gradient(125deg,#1e1b4b,#5b21b6 55%,#be185d);box-shadow:0 18px 40px rgba(76,29,149,.25)}
.hero .lead{opacity:.8;font-size:.95rem}.hero .big{font-size:3.2rem;font-weight:800;line-height:1.15}
.stats{display:flex;gap:12px;margin-top:18px;flex-wrap:wrap}
.stat{flex:1;min-width:150px;background:rgba(255,255,255,.13);border-radius:14px;padding:11px 14px;font-size:.8rem}
.stat b{display:block;font-size:1.25rem}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:14px;margin-bottom:20px}
.card{background:#fff;color:#1e1b2e;border-radius:18px;padding:16px;border:1px solid #ece8f6;box-shadow:0 6px 18px rgba(30,27,75,.06)}
.row{display:flex;align-items:center;gap:11px}
.dot{width:44px;height:44px;border-radius:50%;display:flex;align-items:center;justify-content:center;color:#fff;font-weight:800;font-size:.8rem}
.meta{color:#7b7488;font-size:.78rem}
.pay{font-size:1.35rem;font-weight:800;margin-top:12px}
.bar{height:7px;border-radius:99px;background:#f1eef9;margin:8px 0}.bar i{display:block;height:7px;border-radius:99px}
.flag{background:#fef3c7;color:#92400e;border-radius:99px;padding:2px 9px;font-size:.72rem;font-weight:600}
.changed{border-radius:16px;padding:14px 18px;background:#ecfdf5;border:1px solid #a7f3d0;color:#064e3b;margin-bottom:6px}
</style>""", unsafe_allow_html=True)

COLOURS = ["#ea580c", "#db2777", "#7c3aed", "#2563eb", "#0d9488", "#ca8a04"]


def plain(x) -> str:
    """Views the way an Indian manager would say them."""
    x = abs(float(x))
    if x >= 1e7:
        return f"{x / 1e7:.1f} crore"
    return f"{x / 1e5:.1f} lakh" if x >= 1e5 else f"{x:,.0f}"


@st.cache_resource(show_spinner="Loading models and creator data…")
def load_planner() -> Planner:
    if not (dp.OUT / "creators.csv").exists():
        dp.main()
    return Planner()


pl = load_planner()
ss = st.session_state
esc = html.escape


def defaults(goal: str) -> dict:
    return {"goal": goal, "budget": pl.goal(goal)["budget"], "pinned": (), "excluded": (), "allow_news": False,
            "mode": ss.get("mode_slider", "Balanced")}


if "inputs" not in ss:
    ss.inputs, ss.previous, ss.why, ss.note, ss.approved = defaults(EXAMPLE), None, None, "", None
    ss.mode_slider, ss.question = "Balanced", None


def change(**new) -> None:
    ss.previous, ss.why, ss.note, ss.question = dict(ss.inputs), None, "", None
    ss.inputs = {**ss.inputs, **new}


def on_goal() -> None:
    goal = ss.goal_box.strip()
    if goal:
        ss.inputs, ss.previous, ss.why, ss.note, ss.question = defaults(goal), None, None, "", None


def on_slider() -> None:
    change(mode=ss.mode_slider)


def on_pushback() -> None:
    text, ss.push_box = ss.push_box.strip(), ""
    apply(text)


def apply(text: str) -> None:
    ss.question = None
    if not text:
        return
    act = parse_pushback(text, pl.creators["creator_id"])
    if act["action"] == "unknown" and "creator" not in text.lower():
        act = copilot.interpret(text) or {"action": "question"}
    cur = ss.inputs
    kind = act["action"]
    if kind == "budget":
        change(budget=act["amount"])
    elif kind == "pin":
        change(pinned=tuple(sorted(set(cur["pinned"]) | set(act["ids"]))),
               excluded=tuple(sorted(set(cur["excluded"]) - set(act["ids"]))))
    elif kind == "exclude":
        change(excluded=tuple(sorted(set(cur["excluded"]) | set(act["ids"]))),
               pinned=tuple(sorted(set(cur["pinned"]) - set(act["ids"]))))
    elif kind == "unpin":
        change(pinned=tuple(sorted(set(cur["pinned"]) - set(act["ids"]))),
               excluded=tuple(sorted(set(cur["excluded"]) - set(act["ids"]))))
    elif kind == "mode":
        ss.mode_slider = act["mode"]
        change(mode=act["mode"])
    elif kind == "news":
        change(allow_news=act["allow"])
    elif kind == "reset":
        ss.mode_slider = "Balanced"
        change(**defaults(cur["goal"]) | {"mode": "Balanced"})
    elif kind == "question":
        ss.question, ss.why, ss.previous = text, None, None
    elif kind == "why_not":
        ss.why, ss.previous, ss.note = act["ids"][0], None, ""
    else:
        ss.note = act["message"]


def strip(before: dict, after: dict, title: str) -> None:
    d = pl.diff(before, after)
    money = "Same cost" if not d["cost"] else f"{inr(abs(d['cost']))} {'more' if d['cost'] > 0 else 'less'}"
    seen = "same likely views" if not d["median"] else f"{plain(d['median'])} {'more' if d['median'] > 0 else 'fewer'} likely views"
    moves = [f"{label}: {', '.join(d[key])}" for label, key in (("Added", "added"), ("Removed", "removed"),
                                                             ("Posts changed", "changed")) if d[key]]
    st.markdown(f"<div class='changed'><b>{esc(title)}:</b> {money}, {seen}.<br>"
                f"{esc(' · '.join(moves) or 'Same creators.')}<br><small>Because {esc(d['why'])}.</small></div>",
                unsafe_allow_html=True)


st.markdown("<div class='brand'><div class='name'>SpendRight AI</div><div class='tag'>Know who to pay before you "
            "spend a rupee</div></div>", unsafe_allow_html=True)
st.text_input("What are you promoting, and what is your budget?", value=EXAMPLE, key="goal_box", on_change=on_goal)

inputs = ss.inputs
goal_info = pl.goal(inputs["goal"])
plan = pl.plan(**inputs)
picks = plan["picks"]

if ss.note:
    st.info(ss.note)
if ss.previous:
    strip(pl.plan(**ss.previous), plan, "What changed")
if ss.question:
    st.info(copilot.answer(ss.question, pl, plan))
if ss.why:
    answer = pl.why_not(ss.why, plan)
    st.info(answer["text"])
    if answer["forced"]:
        strip(plan, answer["forced"], f"If you add {ss.why}")

if picks.empty:
    st.warning("No creator fits these limits. Try a bigger budget.")
else:
    st.markdown(f"<div class='hero'><div class='lead'>Your plan can reach about</div>"
                f"<div class='big'>{plain(plan['p50'])} views</div><div class='stats'>"
                f"<div class='stat'>You spend<b>{inr(plan['spend'])}</b>Simulated Rates</div>"
                f"<div class='stat'>Creators<b>{len(picks)}</b>{int(picks['posts'].sum())} posts</div>"
                f"<div class='stat'>Bad case to good case<b>{plain(plan['p10'])} – {plain(plan['p90'])}</b>views</div>"
                f"</div></div>", unsafe_allow_html=True)
    colleague = copilot.note(pl, plan)
    if colleague:
        st.info(colleague, icon="💬")
    st.markdown("**Who to pay**")
    most = float(picks["spend"].max())
    cards = []
    for n, (_, r) in enumerate(picks.iterrows()):
        colour = COLOURS[n % len(COLOURS)]
        flag = " <span class='flag'>⚠ Check first</span>" if r["flagged"] else ""
        cards.append(
            f"<div class='card'><div class='row'><div class='dot' style='background:{colour}'>"
            f"{r['creator_id'].split('_')[1]}</div><div><b>{r['creator_id']}</b>{flag}"
            f"<div class='meta'>{esc(r['category'])}</div></div></div><div class='pay'>{inr(r['spend'])}</div>"
            f"<div class='bar'><i style='width:{100 * r['spend'] / most:.0f}%;background:{colour}'></i></div>"
            f"<div class='meta'>{int(r['posts'])} post(s) · about <b>{plain(r['p50'] * r['posts'])}</b> views</div></div>")
    st.markdown("<div class='grid'>" + "".join(cards) + "</div>", unsafe_allow_html=True)

st.markdown("**Ask a question or change the plan**")
quick = [("Spend ₹6 lakh", "cut the budget to ₹6,00,000"), ("Play it safe", "be conservative"),
         ("Take more risk", "be aggressive"), ("Start over", "reset")]
for col, (label, command) in zip(st.columns(len(quick)), quick):
    col.button(label, key=f"q_{command}", on_click=apply, args=(command,), use_container_width=True)
st.text_input("Or type it", key="push_box", on_change=on_pushback,
              placeholder="What could go wrong?  ·  Why not Creator_09?")
with st.expander("Risk level"):
    st.select_slider("Risk level", MODES, key="mode_slider", on_change=on_slider, label_visibility="collapsed")
    st.caption(MODE_HELP[ss.mode_slider])

if picks.empty:
    st.stop()

with st.expander("Why these creators?"):
    for _, r in picks.iterrows():
        st.markdown(f"**{r['creator_id']}**: {pl.reason(r, plan)} Per post {views(r['p10'])} to {views(r['p90'])}.")
    st.caption("Understood as: " + ", ".join(goal_info["product"][:4] or ["general"]) + " · audience: "
               + ", ".join(goal_info["audience"][:3] or ["not stated"]))
held = pl.held_back(plan)
with st.expander(f"⚠️ Who did we hold back, and why? ({len(held)})"):
    for item in held or ["Nobody was held back in this plan."]:
        st.markdown(f"- {item}")
with st.expander("What could go wrong?"):
    for x in pl.risks(plan):
        st.markdown(f"- {x}")
question = pl.news_question(plan)
if question:
    st.info(question)

signature = (tuple(sorted(inputs.items())), plan["spend"])
if st.button("✅ Approve this plan", key="approve", type="primary", use_container_width=True):
    ss.approved = signature
approved = ss.approved == signature
if approved:
    st.success("Plan approved.")
st.download_button("Download summary", pl.brief(plan, approved)[1], "approval_brief.html", "text/html",
                   use_container_width=True)
st.caption(f"Based on India trending videos up to {pl.meta['t0'][:10]}. Creator names are hidden.")

"""
Restaurant Menu Recommender · T.I.M.E. Generative AI Mini-Project AI-08
Streamlit + Groq API + pandas

Run locally:  streamlit run app.py
"""
from __future__ import annotations

import base64
from pathlib import Path

import pandas as pd
import streamlit as st

import core
import llm

SAMPLE_CSV = Path(__file__).parent / "data" / "restaurant_menu.csv"
ALLERGEN_OPTIONS = list(core.ALLERGEN_SYNONYMS.keys())
SPICE_LABELS = {0: "Any", 1: "1 · Not spicy", 2: "2 · Mild", 3: "3 · Medium", 4: "4 · Spicy", 5: "5 · Very spicy"}

st.set_page_config(page_title="Menu Recommender", page_icon="🍽️", layout="wide")

_DOODLES = "data:image/svg+xml;base64," + base64.b64encode((Path(__file__).parent / "assets" / "doodles.svg").read_bytes()).decode()
st.markdown("""
<style>
.stApp { background-color: #F6EAD7; background-image: url("__DOODLES__"), radial-gradient(#E3C9A3 2.5px, transparent 3px);
    background-size: 900px 900px, 22px 22px; }
[data-testid="stAppViewContainer"], [data-testid="stHeader"] { background: transparent !important; }
.checker-banner { height: 30px; margin: 0 0 18px 0; border-radius: 8px; border: 2px solid #7A3B1D;
    background-image: repeating-linear-gradient(90deg, #B5541E 0 14px, #F6EAD7 14px 28px); }
h1, h2, h3, h4 { color: #7A3B1D !important; }
[data-testid="stSidebar"] { background: #EAD7BC; }
[data-testid="stVerticalBlockBorderWrapper"] { background: #FFFDF8; border-radius: 16px;
    border: 1.5px solid #C9822B !important; box-shadow: 0 4px 12px rgba(122, 59, 29, 0.12); }
[data-testid="stMetric"] { background: #FFFDF8; border-radius: 14px; padding: 12px 16px; border: 1.5px solid #C9822B; }
[data-testid="stMetricValue"] { color: #7A3B1D !important; }
[data-testid="stTextArea"] [data-baseweb="textarea"] { background: #FFFFFF !important; border: 3px solid #C9822B !important;
    border-radius: 14px !important; }
[data-testid="stTextArea"] textarea { background: #FFFFFF !important; color: #2B1A10 !important;
    caret-color: #2B1A10; -webkit-text-fill-color: #2B1A10; }
[data-testid="stTextArea"] textarea::placeholder { color: #9A8573 !important; -webkit-text-fill-color: #9A8573; }
.stButton > button { border-radius: 999px; font-weight: 600; border-color: #C9822B; }
.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"] { background: #B5541E !important;
    color: #FFF3E6 !important; border-color: #B5541E !important; }
[data-testid="stSlider"] div[role="slider"] { background: transparent !important; box-shadow: none !important;
    border: none !important; width: 30px !important; height: 30px !important; }
[data-testid="stSlider"] div[role="slider"]::after { content: "☕"; font-size: 24px; line-height: 1;
    position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%); }
</style>
<div class="checker-banner"></div>
""".replace("__DOODLES__", _DOODLES), unsafe_allow_html=True)

# ----------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("🍽️ Menu Recommender")
    st.caption("Describe what you feel like eating. Every suggestion comes only from the uploaded menu.")
    version = st.radio("Preference-extraction prompt", ["v2", "v1"], index=0,
                       help="v2 = improved prompt (default). v1 = first version, kept for the before/after test.")
    st.caption(f"Model: `{llm.get_setting('GROQ_MODEL', llm.DEFAULT_MODEL)}` on Groq")
    st.divider()
    st.markdown(
        "**⚠️ Allergen note**\n\n"
        "Allergen information comes **only from the menu file**. It may be incomplete or wrong. "
        "If you have a serious allergy, always confirm with the restaurant staff."
    )
    st.markdown(
        "**🔒 Privacy**\n\nYour request and the matching menu rows are sent to the Groq API. "
        "Don't type personal details (phone numbers, addresses, health records)."
    )


# ----------------------------------------------------------------------------- helpers
def get_llm():
    if "llm" not in st.session_state:
        st.session_state.llm = llm.GroqLLM()
    return st.session_state.llm


def set_form_from_prefs(p: core.Preferences):
    st.session_state.f_diet = p.diet
    st.session_state.f_no_budget = p.max_budget is None
    st.session_state.f_budget = int(p.max_budget) if p.max_budget is not None else 500
    st.session_state.f_spice = p.spice or 0
    st.session_state.f_cuisines = p.cuisines
    st.session_state.f_allergens = [a for a in p.avoid_allergens if a in allergen_choices()]


def allergen_choices() -> list[str]:
    menu = st.session_state.get("menu")
    extra = sorted({a for s in menu["allergen_set"] for a in s} - set(ALLERGEN_OPTIONS)) if menu is not None else []
    return ALLERGEN_OPTIONS + extra


def spice_icons(n: int) -> str:
    return "🌶️" * n


def dish_card(d: dict, rank: int | None = None):
    with st.container(border=True):
        title = f"{'#' + str(rank) + ' · ' if rank else ''}{d['dish_name']}"
        st.markdown(f"#### {title}")
        st.markdown(f"**₹{d['price']:.0f}** · {d['cuisine']} · {'🟢 Veg' if d['veg'] else '🔴 Non-veg'} · {spice_icons(d['spice_level'])}")
        if d.get("reason"):
            st.write(("💬 " if d["source"] == "AI" else "🧮 ") + d["reason"])
        st.caption(f"Allergens (from menu): {d['allergens'] or 'none'} · ID {d['item_id']}")


# ----------------------------------------------------------------------------- 1. menu
st.title("🍽️ Restaurant Menu Recommender")
st.write("Upload a menu, tell us your taste, diet and budget in one sentence, and get dishes **only from that menu**.")

st.subheader("1 · Upload the menu")
c1, c2 = st.columns([3, 1])
with c1:
    uploaded = st.file_uploader("Menu CSV", type=["csv"],
                                help="Columns: " + ", ".join(core.REQUIRED_COLUMNS) + " (+ optional category)")
with c2:
    use_sample = st.toggle("Use sample menu", value=uploaded is None)

source = uploaded if uploaded is not None else (SAMPLE_CSV if use_sample else None)
if source is None:
    st.info("Upload a CSV or switch on **Use sample menu** to start.")
    st.stop()

try:
    report = core.load_menu(source)
except core.MenuError as e:
    st.error(f"❌ {e}")
    st.stop()

menu = report.menu
source_name = uploaded.name if uploaded is not None else "sample menu"
if st.session_state.get("menu_source") != source_name:  # new menu -> forget old results
    for k in ["prefs", "prefs_notes", "raw_prefs", "result", "filter"]:
        st.session_state.pop(k, None)
    st.session_state.menu_source = source_name
st.session_state.menu = menu

m1, m2, m3, m4 = st.columns(4)  # all numbers from pandas, not the AI
m1.metric("Dishes", len(menu))
m2.metric("Cuisines", menu["cuisine"].nunique())
m3.metric("Veg dishes", int(menu["veg"].sum()))
m4.metric("Price range", f"₹{menu['price'].min():.0f}–{menu['price'].max():.0f}")
if report.dropped_rows:
    st.warning(f"{len(report.dropped_rows)} invalid row(s) were skipped: " + "; ".join(report.dropped_rows[:8]))
with st.expander("Preview menu", expanded=False):
    st.dataframe(menu.drop(columns=["allergen_set"]), hide_index=True)

# ----------------------------------------------------------------------------- 2. request
st.subheader("2 · What do you feel like?")
examples = ["Something veg and spicy under ₹250",
            "I'm allergic to nuts. Chinese dinner, 400 max",
            "Not spicy at all, kid-friendly, under 200",
            "Lactose intolerant, very spicy South Indian with chicken"]
ex_cols = st.columns(len(examples))
for col, ex in zip(ex_cols, examples):
    if col.button(ex):
        st.session_state.request = ex

text = st.text_area("Your request", key="request", height=80,
                    placeholder="e.g. Veg, medium spicy, North Indian, under ₹300, no nuts please")

if st.button("🔎 Understand my request", type="primary", disabled=not (text or "").strip()):
    cuisines = sorted(menu["cuisine"].unique())
    with st.spinner("Reading your request…"):
        try:
            raw = llm.extract_preferences(get_llm(), text, cuisines, version)
            ai_ok = True
        except llm.AIError as e:
            st.error(f"AI step failed: {e}  Using the rule-based reader instead. Please check the preferences below.")
            raw, ai_ok = {}, False
    prefs, notes = core.clean_preferences(raw, text, menu)
    st.session_state.raw_prefs = raw if ai_ok else {"(AI unavailable)": True}
    st.session_state.prefs = prefs
    st.session_state.prefs_notes = notes
    st.session_state.pop("result", None)
    set_form_from_prefs(prefs)

# ----------------------------------------------------------------------------- 3. confirm preferences
if "prefs" in st.session_state:
    st.subheader("3 · Check your preferences")
    st.caption("This is what the AI understood. Fix anything that's wrong, then press **Find my dishes**.")
    for n in st.session_state.prefs_notes:
        st.info(n)

    with st.container(border=True):
        a, b, c = st.columns(3)
        diet = a.selectbox("Diet", ["any", "veg", "non-veg"], key="f_diet")
        no_budget = b.checkbox("No budget limit", key="f_no_budget")
        budget = b.number_input("Max total budget (₹)", min_value=0, step=10, key="f_budget", disabled=no_budget)
        spice = c.select_slider("Spice", options=list(SPICE_LABELS), format_func=SPICE_LABELS.get, key="f_spice")
        d, e = st.columns(2)
        cuisines = d.multiselect("Cuisines (empty = any)", sorted(menu["cuisine"].unique()), key="f_cuisines")
        allergens = e.multiselect("Avoid allergens", allergen_choices(), key="f_allergens")
        go = st.button("🍛 Find my dishes", type="primary")

    with st.expander("Raw AI output (JSON)"):
        st.json(st.session_state.raw_prefs)

    if go:
        prefs = core.Preferences(diet=diet, max_budget=None if no_budget else float(budget),
                                 spice=spice or None, cuisines=cuisines, avoid_allergens=allergens,
                                 notes=st.session_state.prefs.notes)
        st.session_state.prefs = prefs
        fr = core.filter_menu(menu, prefs)  # HARD filters before the AI
        st.session_state.filter = fr
        if fr.candidates.empty:
            st.session_state.result = None
        else:
            with st.spinner("Picking dishes from the menu…"):
                try:
                    ai = llm.recommend(get_llm(), text, prefs.as_dict(), core.candidates_for_prompt(fr.candidates))
                    st.session_state.ai_error = None
                except llm.AIError as err:
                    ai = {}
                    st.session_state.ai_error = str(err)
            st.session_state.result = core.verify_recommendations(ai, fr.candidates, menu, prefs)

# ----------------------------------------------------------------------------- 4. results
if "filter" in st.session_state and "result" in st.session_state:
    fr: core.FilterResult = st.session_state.filter
    prefs: core.Preferences = st.session_state.prefs
    st.subheader("4 · Your recommendations")

    k = fr.counts
    st.caption(f"Menu filter (pandas): {k['menu']} dishes → diet {k['after_diet']} → allergens {k['after_allergens']} "
               f"→ budget {k['after_budget']}" + (f" → taste {k['after_preferences']}" if "after_preferences" in k else ""))

    result = st.session_state.result
    if result is None:
        st.error("😕 " + fr.empty_reason)
        st.caption("No AI call was made, because there was nothing safe to recommend.")
    else:
        if st.session_state.get("ai_error"):
            st.warning(f"AI step failed ({st.session_state.ai_error}). Showing the best matches from the menu filter instead.")
        for n in fr.relaxed + result.notes:
            st.info(n)

        problems = core.safety_audit(result, menu, prefs)  # last independent check, removes unsafe items
        if problems:
            st.error("Safety check removed unsafe items: " + "; ".join(problems))

        cols = st.columns(3)
        for i, (col, dish) in enumerate(zip(cols, result.picks), start=1):
            with col:
                dish_card(dish, i)

        if result.combo:
            cb = result.combo
            st.markdown("#### 🍱 Suggested combo")
            with st.container(border=True):
                x, y, z = st.columns([2, 2, 1])
                x.markdown(f"**Main:** {cb['main']['dish_name']}  \n₹{cb['main']['price']:.0f}")
                y.markdown(f"**Side:** {cb['side']['dish_name']}  \n₹{cb['side']['price']:.0f}")
                within = prefs.max_budget is None or cb["total"] <= prefs.max_budget
                z.metric("Total", f"₹{cb['total']:.0f}",
                         delta=("within budget" if within else "over budget") if prefs.max_budget else None)
                if cb.get("reason"):
                    st.write(("💬 " if cb["source"] == "AI" else "🧮 ") + cb["reason"])
        else:
            st.info("No main + side pair fits within your budget.")

        if result.rejected:
            with st.expander(f"🛡️ {len(result.rejected)} AI suggestion(s) rejected by the menu check"):
                for r in result.rejected:
                    st.write("• " + r)

        st.caption("💬 = reason written by the AI · 🧮 = added by the pandas filter · "
                   "Prices and totals come from the menu file, computed with pandas.")

st.divider()
st.caption("Allergen data comes from the menu file only and may be incomplete. Always check with restaurant staff. "
           "Made for the T.I.M.E. Generative AI mini-project AI-08.")

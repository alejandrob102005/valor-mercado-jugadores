"""
Who is undervalued? Explaining football players' market value with machine learning.

Streamlit app with three pages:
  1. Player profile   - actual vs. model value of a 2025/26 player and why (SHAP in euros)
  2. Bargain ranking  - players the model values above the market
  3. Simulator        - value of a hypothetical profile in the market of any season

Run from the repository root:  streamlit run app.py
Needs the outputs of 02_preprocessing.ipynb and 03_modeling.ipynb.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
from xgboost import XGBRegressor

PROCESSED = "data/processed/"
MODELS = "models/"

# Same features and categories as in 03_modeling.ipynb
FEATURES = ["age", "sub_position", "league", "minutes_share", "starts_pct", "goals_p90", "assists_p90",
            "cards_p90", "team_ppg", "height_in_cm", "foot", "minutes_share_prev", "ga_p90_prev"]
CATEGORICAL = ["sub_position", "league", "foot"]
TEST_SEASON = 2025

LEAGUE_NAMES = {"GB1": "Premier League", "ES1": "LaLiga", "IT1": "Serie A", "L1": "Bundesliga", "FR1": "Ligue 1"}
FEATURE_LABELS = {
    "age": "Age", "sub_position": "Position", "league": "League", "minutes_share": "Share of minutes",
    "starts_pct": "Share of starts", "goals_p90": "Goals per 90", "assists_p90": "Assists per 90",
    "cards_p90": "Cards per 90", "team_ppg": "Team points per game", "height_in_cm": "Height",
    "foot": "Foot", "minutes_share_prev": "Share of minutes (prev. season)", "ga_p90_prev": "G+A per 90 (prev. season)",
}
PAGES = ["Player profile", "Bargain ranking", "Simulator"]
GREEN, RED, GREY = "#2a9d8f", "#d1495b", "#8c8c8c"


# ---------------------------------------------------------------- data and model
@st.cache_data
def load_data():
    df = pd.read_csv(PROCESSED + "player_season.csv")
    preds = pd.read_csv(PROCESSED + "predictions_2025_26.csv")
    categories = {col: sorted(df[col].dropna().unique()) for col in CATEGORICAL}
    market_index = df.groupby("season")["market_index"].first().to_dict()
    test = df[df["season"] == TEST_SEASON].merge(
        preds[["player_id", "predicted_value_eur", "ratio", "new_player"]], on="player_id")
    return df, test, categories, market_index


@st.cache_resource
def load_model():
    model = XGBRegressor()
    model.load_model(MODELS + "model.json")
    return model, shap.TreeExplainer(model)


df, test, CATEGORIES, MARKET_INDEX = load_data()
model, explainer = load_model()


def to_model_input(frame: pd.DataFrame) -> pd.DataFrame:
    """Features in the model's order, with the same categories as in training."""
    X = frame[FEATURES].copy()
    for col in CATEGORICAL:
        X[col] = pd.Categorical(X[col], categories=CATEGORIES[col])
    return X


def to_eur(log_rel: float, season: int) -> float:
    """Undo the target: value = expm1(log_value_rel + market index of the season)."""
    return float(np.expm1(log_rel + MARKET_INDEX[season]))


def fmt_m(value: float) -> str:
    return f"€{value / 1e6:,.1f}M"


def fmt_feature(name: str, value) -> str:
    if pd.isna(value):
        return "no data"
    if name == "league":
        return LEAGUE_NAMES.get(value, value)
    if name in ("sub_position", "foot"):
        return str(value)
    if name in ("minutes_share", "starts_pct", "minutes_share_prev"):
        return f"{value:.0%}"
    if name == "age":
        return f"{value:.0f}"
    if name == "height_in_cm":
        return f"{value:.0f} cm"
    return f"{value:.2f}"


# ---------------------------------------------------------------- SHAP waterfall in euros
def shap_waterfall(row: pd.DataFrame, season: int, top: int = 6) -> go.Figure:
    """SHAP values are additive in log units. We walk through them from the base value and
    convert each step to euros, so the bars add up from the median player to the model value."""
    explanation = explainer(to_model_input(row))
    contrib = pd.Series(explanation.values[0], index=FEATURES)
    order = contrib.abs().sort_values(ascending=False).index
    main, rest = list(order[:top]), list(order[top:])

    cum = float(explanation.base_values[0])
    labels, values = ["Median player of the cohort"], [to_eur(cum, season)]
    for feat in main:
        labels.append(f"{FEATURE_LABELS[feat]} = {fmt_feature(feat, row.iloc[0][feat])}")
        values.append(to_eur(cum + contrib[feat], season) - to_eur(cum, season))
        cum += contrib[feat]
    if rest:
        labels.append(f"Other {len(rest)} variables")
        rest_sum = contrib[rest].sum()
        values.append(to_eur(cum + rest_sum, season) - to_eur(cum, season))
        cum += rest_sum
    labels.append("Model value")
    values.append(to_eur(cum, season))

    measures = ["absolute"] + ["relative"] * (len(values) - 2) + ["total"]
    fig = go.Figure(go.Waterfall(
        orientation="h", y=labels, x=[v / 1e6 for v in values], measure=measures,
        text=[fmt_m(values[0])] + [f"{v / 1e6:+,.1f}" for v in values[1:-1]] + [fmt_m(values[-1])],
        textposition="outside", cliponaxis=False,
        increasing={"marker": {"color": GREEN}}, decreasing={"marker": {"color": RED}},
        totals={"marker": {"color": "#257de0"}}, connector={"line": {"color": "#cccccc"}},
    ))
    fig.update_layout(height=60 + 42 * len(labels), margin=dict(l=10, r=60, t=10, b=30),
                      yaxis=dict(autorange="reversed"), xaxis_title="€ million", showlegend=False)
    return fig


# ---------------------------------------------------------------- navigation
st.set_page_config(page_title="Who is undervalued?", page_icon="⚽", layout="wide")

if "page" not in st.session_state:
    st.session_state.page = PAGES[0]
if "player_id" not in st.session_state:
    st.session_state.player_id = int(test.sort_values("market_value_in_eur", ascending=False)["player_id"].iloc[0])


def open_profile(player_id: int):
    st.session_state.player_id = int(player_id)
    st.session_state.page = "Player profile"


with st.sidebar:
    st.title("Who is undervalued?")
    st.caption("Market value of Big Five players explained with machine learning")
    st.radio("Page", PAGES, key="page", label_visibility="collapsed")
    st.divider()
    st.caption(f"Model: XGBoost trained on 2021/22–2024/25 and evaluated on 2025/26 "
               f"({len(test):,} players). Data: Transfermarkt.")


# ---------------------------------------------------------------- page 1: player profile
def page_profile():
    st.header("Player profile · 2025/26")
    options = test.sort_values("name")
    ids = options["player_id"].tolist()
    label = dict(zip(options["player_id"], options["name"] + " · " + options["club_name"]))
    if st.session_state.player_id not in ids:
        st.session_state.player_id = ids[0]
    player_id = st.selectbox("Search a player", ids, index=ids.index(st.session_state.player_id),
                             format_func=label.get)
    st.session_state.player_id = player_id
    p = test[test["player_id"] == player_id].iloc[0]

    st.subheader(p["name"])
    st.caption(f"{p['sub_position']} · {p['club_name']} ({p['league_name']}) · {p['age']:.0f} years · "
               f"{p['minutes']:,.0f} league minutes · {p['goals_p90'] + p['assists_p90']:.2f} G+A per 90"
               + (" · not seen by the model in training" if p["new_player"] else ""))

    c1, c2, c3 = st.columns(3)
    c1.metric("Market value (Transfermarkt)", fmt_m(p["market_value_in_eur"]))
    c2.metric("Model value", fmt_m(p["predicted_value_eur"]))
    verdict = "valued above the market" if p["ratio"] > 1 else "valued below the market"
    c3.metric("Model / market", f"{p['ratio']:.2f}×", verdict,
              delta_color="normal" if p["ratio"] > 1 else "inverse")

    st.markdown("##### Why the model gives this value")
    st.caption("Each bar is the effect of one variable, in euros, starting from the median player of the "
               "2025/26 cohort. Green bars raise the value and red bars lower it.")
    st.plotly_chart(shap_waterfall(test[test["player_id"] == player_id], TEST_SEASON), width="stretch")


# ---------------------------------------------------------------- page 2: bargain ranking
def page_ranking():
    st.header("Bargain ranking · 2025/26")
    st.caption("Players the model values above their market value, sorted by the ratio model / market.")

    f1, f2, f3, f4 = st.columns([1.3, 1.3, 1.2, 1])
    leagues = f1.multiselect("League", sorted(test["league_name"].unique()))
    positions = f2.multiselect("Position", sorted(test["sub_position"].dropna().unique()))
    oldest = int(np.ceil(test["age"].max()))
    max_age = f3.slider("Maximum age", 17, oldest, oldest)
    min_value = f4.number_input("Min. market value (€M)", 0.0, 200.0, 0.0, step=0.5)
    only_new = st.checkbox("Only players not seen by the model in training")

    r = test[(test["age"] <= max_age) & (test["market_value_in_eur"] >= min_value * 1e6)]
    if leagues:
        r = r[r["league_name"].isin(leagues)]
    if positions:
        r = r[r["sub_position"].isin(positions)]
    if only_new:
        r = r[r["new_player"]]
    r = r.sort_values("ratio", ascending=False).reset_index(drop=True)

    table = pd.DataFrame({
        "Player": r["name"], "Club": r["club_name"], "League": r["league_name"],
        "Position": r["sub_position"], "Age": r["age"].round(0).astype(int),
        "Market (€M)": r["market_value_in_eur"] / 1e6, "Model (€M)": r["predicted_value_eur"] / 1e6,
        "Model / market": r["ratio"],
    })
    st.caption(f"{len(table):,} players · select a row to open the profile")
    event = st.dataframe(
        table, hide_index=True, width="stretch", height=430, on_select="rerun", selection_mode="single-row",
        column_config={
            "Market (€M)": st.column_config.NumberColumn(format="%.1f"),
            "Model (€M)": st.column_config.NumberColumn(format="%.1f"),
            "Model / market": st.column_config.ProgressColumn(
                format="%.2f×", min_value=0, max_value=max(float(table["Model / market"].max()), 1.0)
                if len(table) else 1.0),
        })
    rows = event.selection.rows
    if rows:
        chosen = r.iloc[rows[0]]
        st.button(f"Open profile of {chosen['name']}", type="primary",
                  on_click=open_profile, args=(chosen["player_id"],))

    st.info("A high ratio means the market pays less than the model expects for this profile. The model "
            "does not see injuries, contracts or the level of other leagues, so these are candidates to "
            "study, not signing recommendations. For example, a player who arrived mid-season from a "
            "weaker league keeps the goals he scored there.", icon="ℹ️")


# ---------------------------------------------------------------- page 3: simulator
def page_simulator():
    st.header("Simulator")
    st.caption("Build a player profile and see what the model thinks it is worth. The model predicts value "
               "relative to the median player of a season, so the same profile can be priced in the market "
               "of any season.")

    ref = test  # defaults: medians of the 2025/26 cohort
    left, right = st.columns([1.15, 1])
    with left:
        a, b = st.columns(2)
        sub_position = a.selectbox("Position", CATEGORIES["sub_position"],
                                   index=CATEGORIES["sub_position"].index("Centre-Forward"))
        league = b.selectbox("League", CATEGORIES["league"], index=CATEGORIES["league"].index("GB1"),
                             format_func=LEAGUE_NAMES.get)
        age = a.slider("Age", 17, 40, 24)
        team_ppg = b.slider("Team points per game", 0.3, 2.7, round(float(ref["team_ppg"].median()), 1), 0.05)
        minutes_share = a.slider("Share of possible minutes", 0.25, 1.0, 0.75, 0.05, format="%.2f")
        starts_pct = b.slider("Share of starts", 0.0, 1.0, 0.75, 0.05, format="%.2f")
        goals_p90 = a.slider("Goals per 90", 0.0, 1.2, 0.40, 0.01)
        assists_p90 = b.slider("Assists per 90", 0.0, 0.8, 0.12, 0.01)
        with st.expander("More variables"):
            c, d = st.columns(2)
            height = c.slider("Height (cm)", 165, 205, 183)
            foot = d.selectbox("Foot", CATEGORIES["foot"], index=CATEGORIES["foot"].index("right"))
            cards_p90 = c.slider("Cards per 90", 0.0, 0.9, round(float(ref["cards_p90"].median()), 2), 0.01)
            has_prev = d.checkbox("Played ≥900 minutes last season", value=True)
            ms_prev = c.slider("Share of minutes last season", 0.25, 1.0, 0.7, 0.05, disabled=not has_prev)
            ga_prev = d.slider("G+A per 90 last season", 0.0, 1.5, 0.45, 0.01, disabled=not has_prev)

    profile = pd.DataFrame([{
        "age": float(age), "sub_position": sub_position, "league": league, "minutes_share": minutes_share,
        "starts_pct": starts_pct, "goals_p90": goals_p90, "assists_p90": assists_p90, "cards_p90": cards_p90,
        "team_ppg": team_ppg, "height_in_cm": float(height), "foot": foot,
        "minutes_share_prev": ms_prev if has_prev else np.nan, "ga_p90_prev": ga_prev if has_prev else np.nan,
    }])
    pred_rel = float(model.predict(to_model_input(profile))[0])

    with right:
        seasons = sorted(MARKET_INDEX)
        season = st.selectbox("Market of season", seasons, index=len(seasons) - 1,
                              format_func=lambda s: f"{s}/{str(s + 1)[-2:]}")
        value = to_eur(pred_rel, season)
        st.metric("Estimated market value", fmt_m(value),
                  f"{np.exp(pred_rel):.1f}× the median player of the cohort", delta_color="off")

        by_season = pd.DataFrame({"season": [f"{s}/{str(s + 1)[-2:]}" for s in seasons],
                                  "value": [to_eur(pred_rel, s) / 1e6 for s in seasons]})
        fig = go.Figure(go.Bar(x=by_season["season"], y=by_season["value"],
                               marker_color=["#257de0" if s == season else "#b8d4f5" for s in seasons],
                               text=[f"{v:.1f}" for v in by_season["value"]], textposition="outside",
                               cliponaxis=False))
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="€ million",
                          title=dict(text="Same profile in the market of each season", font=dict(size=14)))
        st.plotly_chart(fig, width="stretch")

    st.markdown("##### Why the model gives this value")
    st.plotly_chart(shap_waterfall(profile, season), width="stretch")


{"Player profile": page_profile, "Bargain ranking": page_ranking, "Simulator": page_simulator}[st.session_state.page]()

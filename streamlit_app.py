from pathlib import Path

import pandas as pd
import streamlit as st
import altair as alt

PRED_DIR = Path(__file__).parent / "predictions"

st.set_page_config(page_title="Super XV Predictor", page_icon="🏉", layout="centered")
OUTCOMES = {"top8": "Top 8", "semis": "Semi-finals", "final": "Final",
            "champion": "Champion", "relegated": "Relegated"}


@st.cache_data
def load_data():
    history = pd.read_csv(PRED_DIR / "history.csv")
    history = history.drop_duplicates(["round", "team"], keep="last")
    # One file per round; if a round was predicted twice, keep the latest file
    rounds = {}
    for path in sorted((PRED_DIR / "games").glob("*.csv")):
        rnd = int(path.stem.split("_round")[1])
        rounds[rnd] = pd.read_csv(path)
    return history, rounds


history, rounds = load_data()
latest = history[history["games_played"] == history["games_played"].max()]
last_round = int(latest["round"].iloc[0])
games_played = int(latest["games_played"].iloc[0])
date = rounds[max(rounds)]["date"].iloc[0]

st.title("🏉 Super XV Predictor")
st.caption(f"Updated {date} · after round {last_round} ({games_played} of 66 games played)")

tab_season, tab_round, tab_teams, tab_about = st.tabs(["Season", "Rounds", "Teams", "About"])

PCT = ["top8", "semis", "final", "champion", "relegated"]
LABELS = {"team": "Team", "points": "Exp. points", "top8": "Top 8", "semis": "Semis",
          "final": "Final", "champion": "Champion", "relegated": "Relegated"}

with tab_season:
    table = latest[["team", "points"] + PCT].rename(columns=LABELS).set_index("Team")
    pct_cols = [LABELS[c] for c in PCT]
    styled = (table.style
              .format({c: "{:.0%}" for c in pct_cols})
              .background_gradient(subset=pct_cols, cmap="Greens", vmin=0, vmax=1))
    st.dataframe(styled, width="stretch", height=460)

with tab_round:
    options = sorted(rounds, reverse=True)  # most recent round first
    rnd = st.selectbox("Round", options, format_func=lambda r: f"Round {r}")
    g = rounds[rnd]

    table = pd.DataFrame({
        "Home": g["home"],
        "Away": g["away"],
        "Expected score": g["exp_pts_home"].astype(str) + "–" + g["exp_pts_away"].astype(str),
        "Expected tries": g["exp_tries_home"].map("{:.1f}".format) + "–" + g["exp_tries_away"].map("{:.1f}".format),
        "Home win": g["p_home_win"],
        "Draw": g["p_draw"],
        "Away win": g["p_away_win"],
    })
    if "pts_home" in g and g["pts_home"].notna().any():
        table["Result"] = g.apply(
            lambda r: f"{r.pts_home:.0f}–{r.pts_away:.0f}" if pd.notna(r.pts_home) else "", axis=1)

    probs = ["Home win", "Draw", "Away win"]
    styled = (table.style
              .format({c: "{:.0%}" for c in probs})
              .background_gradient(subset=probs, cmap="Greens", vmin=0, vmax=1)
              .hide(axis="index"))
    st.dataframe(styled, width="stretch", hide_index=True)

with tab_teams:
    teams = list(latest.sort_values("points", ascending=False)["team"])
    team = st.selectbox("Team", teams)

    # 1. Current chances, with the change since the previous round
    t = history[history["team"] == team].sort_values("round")
    now = t.iloc[-1]
    before = t.iloc[-2] if len(t) > 1 else now
    if games_played < 66:
        st.markdown(f"**Expected points in the regular phase: {now['points']}**")
    else:
        st.markdown(f"**Points in the regular phase: {now['points']}**")
    for key, label in OUTCOMES.items():
        change = round(100 * (now[key] - before[key]))
        arrow = f" ({'▲' if change > 0 else '▼'} {abs(change)} pp since round {int(before['round'])})" if change else ""
        st.progress(float(now[key]), text=f"{label}: **{now[key]:.0%}**{arrow}")

    # 2. Evolution of one outcome, this team against the others
    st.subheader("Round by round")
    outcome = st.segmented_control("Show", list(OUTCOMES), default="champion",
                                   format_func=OUTCOMES.get) or "champion"
    data = history[["round", "team", outcome]].rename(columns={outcome: "p"})
    data["selected"] = data["team"] == team
    others = alt.Chart(data[~data["selected"]]).mark_line(color="lightgrey", strokeWidth=1).encode(
        x=alt.X("round:O", title="After round"),
        y=alt.Y("p:Q", title=OUTCOMES[outcome], axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        detail="team:N", tooltip=["team", alt.Tooltip("p:Q", format=".0%")])
    selected = alt.Chart(data[data["selected"]]).mark_line(point=True, strokeWidth=3, color="#2e7d32").encode(
        x="round:O", y="p:Q", tooltip=["team", alt.Tooltip("p:Q", format=".0%")])
    st.altair_chart(others + selected, width="stretch")
    st.caption(f"{team} in green, other teams in grey.")

    # 3. Games of this team: next game and past predictions vs results
    st.subheader("Games")
    rows = []
    for rnd, g in sorted(rounds.items()):
        for r in g[(g["home"] == team) | (g["away"] == team)].itertuples():
            home = r.home == team
            p_win = r.p_home_win if home else r.p_away_win
            played = "pts_home" in g and pd.notna(r.pts_home)
            result, check = "", ""
            if played:
                won = (r.pts_home > r.pts_away) if home else (r.pts_away > r.pts_home)
                check = "✓" if (p_win >= 0.5) == won else "✗"
                result = f"{r.pts_home:.0f}–{r.pts_away:.0f} {check}"
            rows.append({
                "Round": rnd,
                "Game": f"{r.home} – {r.away}",
                "Expected score": f"{r.exp_pts_home}–{r.exp_pts_away}",
                f"{team} win": p_win,
                "Result": result,
            })
    if rows:
        table = pd.DataFrame(rows).sort_values("Round", ascending=False)
        st.dataframe(table.style.format({f"{team} win": "{:.0%}"}),
                     width="stretch", hide_index=True)
    else:
        st.write("No predicted games yet.")

with tab_about:
    st.markdown(
        "Weekly predictions for the **Super XV**, the Portuguese rugby championship. "
        "Every week the model is updated with the latest results and predicts the next round "
        "and the rest of the season."
    )

    st.subheader("How it works")
    st.markdown(
        "- **Team strength:** a rating for each team, fitted on all games played so far. "
        "Big wins count less than their margin, so blowouts don't dominate.\n"
        "- **Tries and points:** from the difference in strength, the model expects a number of "
        "tries for each team, then adds conversions (75%) and penalties (more frequent in close games).\n"
        "- **Season:** the rest of the season is simulated 10,000 times with the official format "
        "and bonus-point rules. Each probability is the share of simulated seasons in which it happened."
    )

    st.subheader("How good is it")
    st.image(str(Path(__file__).parent / "figures/brier.png"))
    st.markdown(
        "In a backtest on 122 past games (each predicted only with earlier games), the model is "
        "**20% more accurate than Elo**, the standard rating system in sports, and picks the winner "
        "in 86% of games."
    )

    # Live record: predictions saved before the games, compared with the results
    record = []
    for rnd, g in sorted(rounds.items()):
        if "pts_home" not in g:
            continue
        done = g.dropna(subset=["pts_home"])
        if done.empty:
            continue
        y = (done["pts_home"] > done["pts_away"]).astype(float)
        y[done["pts_home"] == done["pts_away"]] = 0.5
        picked = (done["p_home_win"] >= done["p_away_win"]) == (y == 1)
        record.append({"Round": rnd, "Games": len(done),
                       "Winners picked": f"{picked.sum()}/{len(done)}",
                       "Brier": round(((done["p_home_win"] - y) ** 2).mean(), 3)})
    st.markdown("**Live record** (predictions saved before each round):")
    if record:
        st.dataframe(pd.DataFrame(record), hide_index=True)
    else:
        st.caption("Starts after round 8.")

    st.subheader("Data and code")
    st.markdown(
        "Results from the Portuguese Rugby Federation (2026/27), Flashscore and Wikipedia (2025/26). "
        "Code, model details and full results on "
        "[GitHub](https://github.com/guilherneves/superxv-predictor).\n\n"
        "Made by Guilherme Neves · [LinkedIn](https://www.linkedin.com/in/guilherme-neves-6042722b9/)"
    )
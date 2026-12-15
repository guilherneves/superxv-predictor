"""Weekly update: download results, clean them, check last predictions and predict again."""
import runpy
from datetime import date

import numpy as np
import pandas as pd

from superxv.data.matches import ROOT, load_all
from superxv.history import SEASON, fit_up_to, snapshot
from superxv.predict import next_games, predict_games

PRED_DIR = ROOT / "predictions"
HISTORY = PRED_DIR / "history.csv"      # season table, one snapshot per update
GAMES_LOG = PRED_DIR / "games_log.csv"  # every game prediction, with the real result once played
RESULT_COLS = ["pts_home", "pts_away", "tries_home", "tries_away"]


def fill_results(log, fixtures):
    """Add the real result to predicted games that have been played since."""
    played = fixtures[fixtures["played"]][["home", "away"] + RESULT_COLS]
    log = log.drop(columns=[c for c in RESULT_COLS if c in log], errors="ignore")
    return log.merge(played, on=["home", "away"], how="left")


def report(log, since):
    """How did the predictions made before `since` do on the games just played?"""
    done = log.dropna(subset=["pts_home"])
    done = done[done["date"] < since].sort_values("date").groupby(["home", "away"]).tail(1)
    new = done[done["date"] == done["date"].max()] if len(done) else done
    if new.empty:
        return
    print(f"\nLast predictions ({new['date'].iloc[0]}) vs results:")
    for g in new.itertuples():
        fav, p = (g.home, g.p_home_win) if g.p_home_win >= g.p_away_win else (g.away, g.p_away_win)
        winner = g.home if g.pts_home > g.pts_away else g.away if g.pts_away > g.pts_home else "draw"
        ok = "✓" if winner == fav else "✗"
        print(f"  {ok} {g.home} {g.pts_home:.0f}–{g.pts_away:.0f} {g.away} "
              f"(predicted {g.exp_pts_home}–{g.exp_pts_away}, {fav} {p:.0%})")
    y = np.where(new["pts_home"] > new["pts_away"], 1.0,
                 np.where(new["pts_home"] < new["pts_away"], 0.0, 0.5))
    print(f"  Brier score: {np.mean((new['p_home_win'] - y) ** 2):.3f}")


def main(download=True):
    # 1. Download and clean the latest results
    if download:
        runpy.run_module("superxv.data.fetch", run_name="__main__")
        runpy.run_module("superxv.data.clean", run_name="__main__")

    fixtures = load_all()
    fixtures = fixtures[fixtures["season"] == SEASON]
    last_round = int(fixtures.loc[fixtures["played"], "round"].max())
    games_played = int(fixtures["played"].sum())
    today = date.today().isoformat()
    PRED_DIR.mkdir(exist_ok=True)

    # 2. Check the previous predictions against what happened
    log = pd.read_csv(GAMES_LOG) if GAMES_LOG.exists() else pd.DataFrame()
    if len(log):
        log = fill_results(log, fixtures)
        log.to_csv(GAMES_LOG, index=False)
        report(log, today)

    history = pd.read_csv(HISTORY) if HISTORY.exists() else pd.DataFrame()
    if len(history) and games_played in set(history["games_played"]) and len(log):
        print(f"\nNo new games since the last update ({games_played} played).")
        return

    # 3. New predictions: season table and upcoming games
    model = fit_up_to(last_round)
    if not (len(history) and games_played in set(history["games_played"])):
        new = snapshot(last_round, date=today, model=model)
        pd.concat([history, new], ignore_index=True).to_csv(HISTORY, index=False)

    upcoming = predict_games(model, next_games(fixtures))
    upcoming.insert(0, "date", today)
    log = log[log["date"] != today] if len(log) else log  # one prediction per game per day
    pd.concat([log, upcoming], ignore_index=True).to_csv(GAMES_LOG, index=False)

    latest = pd.read_csv(HISTORY)
    latest = latest[latest["games_played"] == games_played]
    pct = ["top8", "semis", "final", "champion", "relegated"]
    print(f"\nPredictions after round {last_round} ({games_played} games played):")
    print(latest[["team", "points"] + pct]
          .to_string(index=False, formatters={c: "{:.0%}".format for c in pct}))
    print("\nUpcoming games:")
    for g in upcoming.itertuples():
        print(f"  R{g.round}: {g.home} {g.exp_pts_home}–{g.exp_pts_away} {g.away} | "
              f"home {g.p_home_win:.0%}, away {g.p_away_win:.0%}, close {g.p_close:.0%}")


if __name__ == "__main__":
    main()
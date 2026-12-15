"""Weekly update: download results, check last week's predictions and predict again."""
import runpy
from datetime import date

import numpy as np
import pandas as pd

from superxv.data.matches import ROOT, load_all
from superxv.history import SEASON, fit_up_to, snapshot
from superxv.predict import next_games, predict_games

PRED_DIR = ROOT / "predictions"
HISTORY = PRED_DIR / "history.csv"  # season probabilities, one snapshot per week
GAMES_DIR = PRED_DIR / "games"      # one file per week with the next round's games
RESULT_COLS = ["pts_home", "pts_away", "tries_home", "tries_away"]
PCT = ["top8", "semis", "final", "champion", "relegated"]


def fill_results(fixtures):
    """Add the real results to every weekly games file."""
    played = fixtures[fixtures["played"]][["home", "away"] + RESULT_COLS]
    for path in sorted(GAMES_DIR.glob("*.csv")):
        games = pd.read_csv(path).drop(columns=RESULT_COLS, errors="ignore")
        games.merge(played, on=["home", "away"], how="left").to_csv(path, index=False)


def report(path):
    """Compare a weekly games file with what happened."""
    games = pd.read_csv(path).dropna(subset=["pts_home"])
    if games.empty:
        return
    print(f"\nPredictions of {path.stem} vs results:")
    for g in games.itertuples():
        fav, p = (g.home, g.p_home_win) if g.p_home_win >= g.p_away_win else (g.away, g.p_away_win)
        winner = g.home if g.pts_home > g.pts_away else g.away if g.pts_away > g.pts_home else "draw"
        print(f"  {'✓' if winner == fav else '✗'} {g.home} {g.pts_home:.0f}–{g.pts_away:.0f} {g.away} "
              f"(predicted {g.exp_pts_home}–{g.exp_pts_away}, {fav} {p:.0%})")
    y = np.where(games["pts_home"] > games["pts_away"], 1.0,
                 np.where(games["pts_home"] < games["pts_away"], 0.0, 0.5))
    print(f"  Brier score: {np.mean((games['p_home_win'] - y) ** 2):.3f}")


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
    GAMES_DIR.mkdir(parents=True, exist_ok=True)

    # 2. Check last week's predictions against what happened
    fill_results(fixtures)
    earlier = [p for p in sorted(GAMES_DIR.glob("*.csv")) if not p.stem.startswith(today)]
    if earlier:
        report(earlier[-1])

    upcoming = next_games(fixtures)
    games_file = GAMES_DIR / f"{today}_round{last_round + 1:02d}.csv"
    history = pd.read_csv(HISTORY) if HISTORY.exists() else pd.DataFrame()
    already_done = len(history) and games_played in set(history["games_played"])
    if already_done and any(GAMES_DIR.glob(f"*_round{last_round + 1:02d}.csv")):
        print(f"\nNo new games since the last update ({games_played} played).")
        return

    # 3. New predictions: season probabilities and next round's games
    model = fit_up_to(last_round)
    if not already_done:
        new = snapshot(last_round, date=today, model=model)
        pd.concat([history, new], ignore_index=True).to_csv(HISTORY, index=False)

    predictions = predict_games(model, upcoming)
    predictions.insert(0, "date", today)
    predictions.to_csv(games_file, index=False)

    latest = pd.read_csv(HISTORY)
    latest = latest[latest["games_played"] == games_played]
    print(f"\nSeason after round {last_round} ({games_played} games played):")
    print(latest[["team", "points"] + PCT]
          .to_string(index=False, formatters={c: "{:.0%}".format for c in PCT}))
    print(f"\nRound {last_round + 1} (saved to {games_file.relative_to(ROOT)}):")
    for g in predictions.itertuples():
        print(f"  {g.home} {g.exp_pts_home}–{g.exp_pts_away} {g.away} | "
              f"home {g.p_home_win:.0%}, away {g.p_away_win:.0%}, close {g.p_close:.0%}")


if __name__ == "__main__":
    main()
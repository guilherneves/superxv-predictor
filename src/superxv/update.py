"""Weekly update: download results, clean them, predict and save."""
import runpy
from datetime import date

import pandas as pd

from superxv.data.matches import ROOT, load_all
from superxv.history import SEASON, fit_up_to, snapshot
from superxv.predict import next_games, predict_games

PRED_DIR = ROOT / "predictions"
HISTORY = PRED_DIR / "history.csv"
NEXT_GAMES = PRED_DIR / "next_games.csv"


def main(download=True):
    # 1. Download and clean the latest results
    if download:
        runpy.run_module("superxv.data.fetch", run_name="__main__")
        runpy.run_module("superxv.data.clean", run_name="__main__")

    fixtures = load_all()
    fixtures = fixtures[fixtures["season"] == SEASON]
    last_round = int(fixtures.loc[fixtures["played"], "round"].max())
    games_played = int(fixtures["played"].sum())

    history = pd.read_csv(HISTORY) if HISTORY.exists() else pd.DataFrame()
    new_games = not (len(history) and games_played in set(history["games_played"]))
    if not new_games and NEXT_GAMES.exists():
        print(f"No new games since the last update ({games_played} played).")
        return

    # 2. Fit the model once and use it for both predictions
    today = date.today().isoformat()
    model = fit_up_to(last_round)

    PRED_DIR.mkdir(exist_ok=True)
    if new_games:
        new = snapshot(last_round, date=today, model=model)
        pd.concat([history, new], ignore_index=True).to_csv(HISTORY, index=False)

    upcoming = predict_games(model, next_games(fixtures))
    upcoming.insert(0, "date", today)
    upcoming.to_csv(NEXT_GAMES, index=False)

    print(f"Saved predictions after round {last_round} ({games_played} games played): "
          f"season table and {len(upcoming)} upcoming games.")


if __name__ == "__main__":
    main()
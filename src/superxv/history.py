"""Season predictions round by round, using only the games played up to each round."""
import pandas as pd

from superxv.backtest import load_games
from superxv.data.matches import load_all
from superxv.match import fit_match_model
from superxv.season import simulate_season

SEASON = "2026/27"
COLUMNS = ["date", "round", "games_played", "team", "points",
           "top8", "semis", "final", "champion", "relegated"]


def fit_up_to(up_to_round):
    """Match model fitted on the games played up to `up_to_round`."""
    games = load_games()
    known = (games["season"] != SEASON) | (games["round"] <= up_to_round)
    return fit_match_model(games[known], SEASON)


def snapshot(up_to_round, n=10000, date=None, model=None):
    """Prediction after `up_to_round`: games of later rounds are treated as not played."""
    if model is None:
        model = fit_up_to(up_to_round)

    fixtures = load_all()
    fixtures = fixtures[fixtures["season"] == SEASON].copy()
    fixtures["played"] = fixtures["played"] & (fixtures["round"] <= up_to_round)

    summary, _ = simulate_season(model, fixtures, n=n)
    summary = summary.rename(columns={"exp_points": "points"})
    summary["points"] = summary["points"].round().astype(int)
    summary["date"] = date
    summary["round"] = up_to_round
    summary["games_played"] = int(fixtures["played"].sum())
    return summary[COLUMNS]


def rebuild_history(n=10000):
    """Snapshots from round 0 to the last round with a game played.
    Assumes games were played in their scheduled round."""
    fixtures = load_all()
    fixtures = fixtures[fixtures["season"] == SEASON]
    last_round = int(fixtures.loc[fixtures["played"], "round"].max())
    return pd.concat([snapshot(r, n) for r in range(last_round + 1)], ignore_index=True)
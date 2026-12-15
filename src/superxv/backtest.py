import numpy as np
import pandas as pd

from superxv.data.matches import load_all


def load_games():
    """Played games in chronological order, with margin and result."""
    games = load_all()
    games = games[games["played"]].copy()
    games["margin"] = games["pts_home"] - games["pts_away"]
    games["phase_order"] = games["phase"].map({"regular": 0, "title": 1, "relegation": 1})
    games = games.sort_values(["season", "date", "phase_order", "round"]).reset_index(drop=True)
    games["result"] = np.sign(games["margin"]).map({1: 1.0, 0: 0.5, -1: 0.0})
    return games


def warmup_mask(games):
    """First two rounds of 2025/26: used to learn, not to evaluate."""
    return ((games["season"] == "2025/26") & (games["phase"] == "regular")
            & (games["round"] <= 2))


def brier(p, y):
    return np.mean((p - y) ** 2)


def log_loss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p)))


def accuracy(p, y):
    p, y = np.asarray(p), np.asarray(y)
    decided = y != 0.5
    return np.mean((p[decided] > 0.5) == (y[decided] == 1))


def evaluate(name, p, y):
    return {"model": name, "games": len(y),
            "brier": round(brier(p, y), 3),
            "log_loss": round(log_loss(p, y), 3),
            "accuracy": f"{accuracy(p, y):.0%}"}

def elo_backtest(games, k=40, home_adv=20):
    """Elo with margin of victory, game by game."""
    ratings, probs = {}, []
    for g in games.itertuples():
        new_team_rating = 1500 if g.season == "2025/26" else min(ratings.values())
        r_h = ratings.get(g.home, new_team_rating)
        r_a = ratings.get(g.away, new_team_rating)
        p = 1 / (1 + 10 ** (-(r_h + home_adv - r_a) / 400))
        probs.append(p)
        change = k * np.log(abs(g.margin) + 1) * (g.result - p)
        ratings[g.home] = r_h + change
        ratings[g.away] = r_a - change
    return np.array(probs), pd.Series(ratings).sort_values(ascending=False)
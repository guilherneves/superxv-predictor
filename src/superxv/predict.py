"""Predictions for the next games."""
import numpy as np
import pandas as pd

from superxv.match import simulate_from_d


def margin_draws(model, home, away, n, rng):
    """Expected margins d including the uncertainty of the ratings."""
    teams = list(model.ratings.index)
    d = model.expected_margin(home, away)
    if home in teams and away in teams:
        i, j = 1 + teams.index(home), 1 + teams.index(away)
        c = model.cov
        var = c[0, 0] + c[i, i] + c[j, j] + 2 * c[0, i] - 2 * c[0, j] - 2 * c[i, j]
    else:
        var = 2 * np.mean(np.diag(model.cov)[1:])  # team without games
    return rng.normal(d, np.sqrt(max(var, 0)), n)


def predict_games(model, games, n=10000, seed=0):
    """One row per game: win probabilities, expected score, bonus points, close game."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in games.itertuples():
        d = margin_draws(model, g.home, g.away, n, rng)
        th, ta, ph, pa = simulate_from_d(model, d, rng)
        m = ph - pa
        rows.append({
            "round": g.round, "home": g.home, "away": g.away,
            "p_home_win": np.mean(m > 0), "p_draw": np.mean(m == 0), "p_away_win": np.mean(m < 0),
            "exp_pts_home": round(ph.mean()), "exp_pts_away": round(pa.mean()),
            "exp_tries_home": round(th.mean(), 1), "exp_tries_away": round(ta.mean(), 1),
            "p_off_bonus_home": np.mean((th >= 4) & (th - ta >= 3)),
            "p_off_bonus_away": np.mean((ta >= 4) & (ta - th >= 3)),
            "p_def_bonus_home": np.mean((m < 0) & (m >= -7)),
            "p_def_bonus_away": np.mean((m > 0) & (m <= 7)),
            "p_close": np.mean(np.abs(m) <= 7),
        })
    return pd.DataFrame(rows)


def next_games(fixtures):
    """Games to play in the next round, plus any postponed games from earlier rounds."""
    to_play = fixtures[~fixtures["played"]]
    if to_play.empty:
        return to_play
    played_rounds = fixtures.loc[fixtures["played"], "round"]
    next_round = (played_rounds.max() + 1) if len(played_rounds) else 1
    next_round = max(next_round, to_play["round"].min())
    return to_play[to_play["round"] <= next_round]
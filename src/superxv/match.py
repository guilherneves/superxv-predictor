from dataclasses import dataclass

import numpy as np
import pandas as pd

from superxv.backtest import warmup_mask
from superxv.kicking import CONV, fit_penalties
from superxv.massey import W_PREV, fit_massey, massey_backtest
from superxv.tries import expected_tries, fit_tries


@dataclass
class MatchModel:
    home_adv: float
    ratings: pd.Series
    a: float
    b: float
    c0: float
    c1: float

    def expected_margin(self, home, away):
        r_h = self.ratings.get(home, self.ratings.min())
        r_a = self.ratings.get(away, self.ratings.min())
        return self.home_adv + r_h - r_a


def fit_match_model(games, season):
    """Fit the three layers on all played games, for predicting `season`."""
    played = games.copy()

    # Layer 1: ratings on all games (previous seasons weigh less)
    weights = np.where(played["season"] == season, 1.0, W_PREV)
    home_adv, ratings, _ = fit_massey(played, weights)

    # Layers 2 and 3: fitted on the out-of-sample d of each game
    _, played["d"] = massey_backtest(played)
    data = played[~warmup_mask(played)].dropna(subset=["tries_home"])
    a, b = fit_tries(data)
    c0, c1 = fit_penalties(data)
    return MatchModel(home_adv, ratings.sort_values(ascending=False), a, b, c0, c1)


def simulate_match(model, home, away, n, rng):
    """Simulate n games. Returns tries and points for home and away."""
    d = model.expected_margin(home, away)
    mu_h, mu_a = expected_tries(model.a, model.b, d)
    lam = np.exp(model.c0 + model.c1 * abs(d))

    def team(mu):
        tries = rng.poisson(mu, n)
        points = 5 * tries + 2 * rng.binomial(tries, CONV) + 3 * rng.poisson(lam, n)
        return tries, points

    tries_h, pts_h = team(mu_h)
    tries_a, pts_a = team(mu_a)
    return tries_h, tries_a, pts_h, pts_a
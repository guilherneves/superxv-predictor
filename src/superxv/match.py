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
    cov: np.ndarray  # covariance of [home_adv, ratings...]
    a: float
    b: float
    c0: float
    c1: float

    def expected_margin(self, home, away, neutral=False):
        r_h = self.ratings.get(home, self.ratings.min())
        r_a = self.ratings.get(away, self.ratings.min())
        return (0 if neutral else self.home_adv) + r_h - r_a


def rating_covariance(train, weights, sigma, teams):
    """Covariance of the Massey estimates: σ² (XᵀWX)⁻¹."""
    col = {t: i + 1 for i, t in enumerate(teams)}
    X = np.zeros((len(train) + 1, len(teams) + 1))
    for row, (h, a) in enumerate(zip(train["home"], train["away"])):
        X[row, 0] = 1
        X[row, col[h]] = 1
        X[row, col[a]] = -1
    X[-1, 1:] = 1
    w = np.append(weights, 1.0)
    return sigma ** 2 * np.linalg.pinv(X.T @ (X * w[:, None]))


def fit_match_model(games, season):
    """Fit the three layers on all played games, for predicting `season`."""
    played = games.copy()

    # Layer 1: ratings on all games (previous seasons weigh less)
    weights = np.where(played["season"] == season, 1.0, W_PREV)
    home_adv, ratings, sigma = fit_massey(played, weights)
    cov = rating_covariance(played, weights, sigma, list(ratings.index))

    # Layers 2 and 3: fitted on the out-of-sample d of each game
    _, played["d"] = massey_backtest(played)
    data = played[~warmup_mask(played)].dropna(subset=["tries_home"])
    a, b = fit_tries(data)
    c0, c1 = fit_penalties(data)
    return MatchModel(home_adv, ratings, cov, a, b, c0, c1)


def simulate_from_d(model, d, rng):
    """Simulate games given an array of expected margins d (one per simulation)."""
    d = np.asarray(d, dtype=float)
    mu_h, mu_a = expected_tries(model.a, model.b, d)
    lam = np.exp(model.c0 + model.c1 * np.abs(d))

    def team(mu):
        tries = rng.poisson(mu)
        points = 5 * tries + 2 * rng.binomial(tries, CONV) + 3 * rng.poisson(lam)
        return tries, points

    tries_h, pts_h = team(mu_h)
    tries_a, pts_a = team(mu_a)
    return tries_h, tries_a, pts_h, pts_a


def simulate_match(model, home, away, n, rng, neutral=False):
    """Simulate n games between two teams with fixed ratings."""
    d = np.full(n, model.expected_margin(home, away, neutral))
    return simulate_from_d(model, d, rng)
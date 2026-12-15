from statistics import NormalDist

import numpy as np
import pandas as pd

S = 50          # tanh scale
W_PREV = 0.5    # weight of previous-season games
SIGMA_MIN = 10  # minimum error (points, tanh scale)


def fit_massey(train, weights):
    """Weighted Massey least squares on 50·tanh(margin/50)."""
    teams = sorted(set(train["home"]) | set(train["away"]))
    col = {t: i + 1 for i, t in enumerate(teams)}
    X = np.zeros((len(train) + 1, len(teams) + 1))
    y = np.zeros(len(train) + 1)
    for row, (h, a, m) in enumerate(zip(train["home"], train["away"], train["margin"])):
        X[row, 0] = 1
        X[row, col[h]] = 1
        X[row, col[a]] = -1
        y[row] = S * np.tanh(m / S)
    X[-1, 1:] = 1

    w = np.append(weights, 1.0)
    sw = np.sqrt(w)
    coef = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]

    resid = (y - X @ coef)[:-1]
    dof = max(weights.sum() - len(teams), 1)
    sigma = max(np.sqrt(np.sum(weights * resid ** 2) / dof), SIGMA_MIN)
    return coef[0], pd.Series(coef[1:], index=teams), sigma


def massey_backtest(games):
    """P(home win) and expected margin d for each game, using only previous games."""
    probs, expected = [], []
    for i, g in enumerate(games.itertuples()):
        train = games.iloc[:i]
        if len(train) < 6:
            probs.append(0.5)
            expected.append(0.0)
            continue
        weights = np.where(train["season"] == g.season, 1.0, W_PREV)
        home_adv, ratings, sigma = fit_massey(train, weights)
        r_h = ratings.get(g.home, ratings.min())
        r_a = ratings.get(g.away, ratings.min())
        d = home_adv + r_h - r_a
        expected.append(d)
        probs.append(NormalDist(0, sigma).cdf(d))
    return np.array(probs), np.array(expected)
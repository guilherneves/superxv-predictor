import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import binom, poisson

CONV = 0.75  # conversion rate (FPR table, 2026/27)


def team_rows(games):
    """One row per team per game: tries, kick points and |d|."""
    tries = np.r_[games["tries_home"], games["tries_away"]].astype(int)
    points = np.r_[games["pts_home"], games["pts_away"]].astype(int)
    return pd.DataFrame({
        "tries": tries,
        "kick_points": points - 5 * tries,
        "abs_d": np.r_[games["d"].abs(), games["d"].abs()],
    })


def kick_likelihood(kick_points, tries, lam):
    """P(kick points | tries, λ), summing over the possible number of conversions."""
    total = 0.0
    for c in range(tries + 1):
        rest = kick_points - 2 * c
        if rest >= 0 and rest % 3 == 0:
            total += binom.pmf(c, tries, CONV) * poisson.pmf(rest // 3, lam)
    return total


def fit_penalties(games):
    """Fit c0, c1 of log λ = c0 + c1·|d| by maximum likelihood."""
    rows = team_rows(games)

    def neg_log_lik(params):
        lam = np.exp(params[0] + params[1] * rows["abs_d"].values)
        lik = [kick_likelihood(k, t, l)
               for k, t, l in zip(rows["kick_points"], rows["tries"], lam)]
        return -np.sum(np.log(np.maximum(lik, 1e-12)))

    res = minimize(neg_log_lik, x0=[0.0, 0.0], method="Nelder-Mead")
    return res.x
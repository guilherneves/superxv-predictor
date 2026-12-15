import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln


def poisson_logpmf(k, mu):
    return k * np.log(mu) - mu - gammaln(k + 1)


def expected_tries(a, b, d):
    """Expected tries (home, away) given the expected margin d."""
    return np.exp(a + b * d), np.exp(a - b * d)


def fit_tries(data):
    """Fit a, b of the Poisson tries model by maximum likelihood."""
    d = data["d"].values
    th = data["tries_home"].values.astype(int)
    ta = data["tries_away"].values.astype(int)

    def neg_log_lik(params):
        a, b = params
        mu_h, mu_a = expected_tries(a, b, d)
        return -(poisson_logpmf(th, mu_h) + poisson_logpmf(ta, mu_a)).sum()

    res = minimize(neg_log_lik, x0=[1.3, 0.03], method="Nelder-Mead")
    return res.x
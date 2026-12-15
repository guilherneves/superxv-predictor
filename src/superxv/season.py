"""Monte Carlo simulation of a full Super XV season (format 2026/27)."""
import numpy as np
import pandas as pd

from superxv.match import simulate_from_d

# Assumptions not covered by the regulation (see README)
GROUP_A = [0, 3, 4, 7]  # regular-phase positions 1, 4, 5, 8 (serpentine)
GROUP_B = [1, 2, 5, 6]  # positions 2, 3, 6, 7
NEUTRAL_FINAL_PHASE = True  # groups, semis, finals and Plate on neutral ground


class Table:
    """Standings for n simulations at once (arrays of shape n × teams)."""

    def __init__(self, n, n_teams):
        self.points = np.zeros((n, n_teams))
        self.wins = np.zeros((n, n_teams))
        self.pts_diff = np.zeros((n, n_teams))
        self.tries_for = np.zeros((n, n_teams))
        self.tries_diff = np.zeros((n, n_teams))

    def add(self, home, away, th, ta, ph, pa):
        n = len(self.points)
        rows = np.arange(n)
        home = np.broadcast_to(home, n)
        away = np.broadcast_to(away, n)
        th, ta, ph, pa = (np.broadcast_to(x, n) for x in (th, ta, ph, pa))
        m = ph - pa
        off_h = (th >= 4) & (th - ta >= 3)
        off_a = (ta >= 4) & (ta - th >= 3)
        pts_h = 4 * (m > 0) + 2 * (m == 0) + off_h + ((m < 0) & (m >= -7))
        pts_a = 4 * (m < 0) + 2 * (m == 0) + off_a + ((m > 0) & (m <= 7))
        for team, pts, win, diff, tf, td in [(home, pts_h, m > 0, m, th, th - ta),
                                             (away, pts_a, m < 0, -m, ta, ta - th)]:
            np.add.at(self.points, (rows, team), pts)
            np.add.at(self.wins, (rows, team), win)
            np.add.at(self.pts_diff, (rows, team), diff)
            np.add.at(self.tries_for, (rows, team), tf)
            np.add.at(self.tries_diff, (rows, team), td)

    def ranking(self, teams, rng):
        """Order of `teams` (best first) in each simulation, using the tie-breaks
        of RGC art. 31.3: points, wins, points difference, tries, try difference.
        Remaining ties are broken at random."""
        cols = np.asarray(teams)
        if cols.ndim == 1:
            cols = np.broadcast_to(cols, (len(self.points), len(cols)))
        rows = np.arange(len(self.points))[:, None]
        key = (self.points[rows, cols] * 1e15 + self.wins[rows, cols] * 1e13
               + (self.pts_diff[rows, cols] + 5000) * 1e8
               + self.tries_for[rows, cols] * 1e5
               + (self.tries_diff[rows, cols] + 500) * 1e2
               + rng.integers(0, 100, cols.shape))
        order = np.argsort(-key, axis=1)
        return np.take_along_axis(cols, order, axis=1)


def expected_margin(R, home, away, neutral):
    rows = np.arange(len(R))
    d = R[rows, 1 + np.broadcast_to(home, len(R))] - R[rows, 1 + np.broadcast_to(away, len(R))]
    return d if neutral else d + R[:, 0]


def play(model, R, table, home, away, rng, neutral=False):
    d = expected_margin(R, home, away, neutral)
    table.add(home, away, *simulate_from_d(model, d, rng))


def knockout(model, R, home, away, rng, neutral=True):
    """Winner and loser of a knockout game (draws: most tries, then 50/50)."""
    d = expected_margin(R, home, away, neutral)
    th, ta, ph, pa = simulate_from_d(model, d, rng)
    home_wins = ((ph > pa) | ((ph == pa) & (th > ta))
                 | ((ph == pa) & (th == ta) & (rng.random(len(d)) < 0.5)))
    return np.where(home_wins, home, away), np.where(home_wins, away, home)


def simulate_season(model, fixtures, n=10000, seed=0):
    """Simulate the rest of the season n times.

    fixtures: regular-phase games of the season (played and to play),
    with columns home, away, played, pts_home, pts_away, tries_home, tries_away.
    Returns a summary per team and the probability of each final position.
    """
    rng = np.random.default_rng(seed)
    teams = sorted(set(fixtures["home"]) | set(fixtures["away"]))
    idx = {t: i for i, t in enumerate(teams)}

    # Ratings of the season's teams (a team without games gets the lowest rating)
    model_teams = list(model.ratings.index)
    mean = [model.home_adv] + [model.ratings.get(t, model.ratings.min()) for t in teams]
    pos = [0] + [1 + model_teams.index(t) if t in model_teams else None for t in teams]
    avg_var = np.mean(np.diag(model.cov)[1:])
    cov = np.zeros((len(pos), len(pos)))
    for i, pi in enumerate(pos):
        for j, pj in enumerate(pos):
            if pi is not None and pj is not None:
                cov[i, j] = model.cov[pi, pj]
            elif i == j:
                cov[i, j] = avg_var
    # Rating uncertainty: each simulation uses its own draw of the ratings
    R = rng.multivariate_normal(mean, cov, size=n)

    # 1. Regular phase
    regular = Table(n, len(teams))
    for g in fixtures.itertuples():
        h, a = idx[g.home], idx[g.away]
        if g.played:
            regular.add(h, a, g.tries_home, g.tries_away, g.pts_home, g.pts_away)
        else:
            play(model, R, regular, h, a, rng)
    order = regular.ranking(range(len(teams)), rng)

    final_pos = np.zeros((n, len(teams)), dtype=int)
    rows = np.arange(n)
    neutral = NEUTRAL_FINAL_PHASE

    # 2. Final phase: two groups of four, single round-robin
    groups = []
    for slots in (GROUP_A, GROUP_B):
        g_teams = order[:, slots]
        table = Table(n, len(teams))
        for i, j in [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)]:
            play(model, R, table, g_teams[:, i], g_teams[:, j], rng, neutral)
        groups.append(table.ranking(g_teams, rng))
    A, B = groups

    # 3. Semi-finals, final and 3rd place
    w1, l1 = knockout(model, R, A[:, 0], B[:, 1], rng, neutral)
    w2, l2 = knockout(model, R, B[:, 0], A[:, 1], rng, neutral)
    champ, runner = knockout(model, R, w1, w2, rng, neutral)
    third, fourth = knockout(model, R, l1, l2, rng, neutral)

    # 4. Plate (5th–8th)
    pw1, pl1 = knockout(model, R, A[:, 2], B[:, 3], rng, neutral)
    pw2, pl2 = knockout(model, R, B[:, 2], A[:, 3], rng, neutral)
    fifth, sixth = knockout(model, R, pw1, pw2, rng, neutral)
    seventh, eighth = knockout(model, R, pl1, pl2, rng, neutral)

    for place, team in enumerate([champ, runner, third, fourth,
                                  fifth, sixth, seventh, eighth], start=1):
        final_pos[rows, team] = place

    # 5. Relegation play-off (9th–12th): double round-robin, home and away
    bottom = order[:, 8:12]
    table = Table(n, len(teams))
    for i in range(4):
        for j in range(4):
            if i != j:
                play(model, R, table, bottom[:, i], bottom[:, j], rng)
    rel_order = table.ranking(bottom, rng)
    for k in range(4):
        final_pos[rows, rel_order[:, k]] = 9 + k

    # Summary per team
    reg_pos = np.zeros((n, len(teams)), dtype=int)
    reg_pos[rows[:, None], order] = np.arange(1, len(teams) + 1)
    in_semis = np.zeros((n, len(teams)), dtype=bool)
    for t in (A[:, 0], A[:, 1], B[:, 0], B[:, 1]):
        in_semis[rows, t] = True

    summary = pd.DataFrame({
        "team": teams,
        "exp_points": regular.points.mean(axis=0),
        "exp_position": reg_pos.mean(axis=0),
        "top8": (reg_pos <= 8).mean(axis=0),
        "semis": in_semis.mean(axis=0),
        "final": (final_pos <= 2).mean(axis=0),
        "champion": (final_pos == 1).mean(axis=0),
        "relegated": (final_pos == 12).mean(axis=0),
    })
    positions = pd.DataFrame((final_pos[:, :, None] == np.arange(1, 13)).mean(axis=0),
                             index=teams, columns=range(1, 13))
    return summary.sort_values("exp_position").reset_index(drop=True), positions
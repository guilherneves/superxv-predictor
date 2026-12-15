from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]

COLS = ["season", "phase", "round", "date", "home", "away",
        "pts_home", "pts_away", "tries_home", "tries_away", "played"]


def add_derived(df):
    """Add bonus points, table points and winner (RGC 2026/27, art. 31)."""
    df = df.copy()
    for col in ["pts_home", "pts_away", "tries_home", "tries_away"]:
        df[col] = pd.to_numeric(df[col]).astype("Int64")

    margin = df["pts_home"] - df["pts_away"]
    tries_diff = df["tries_home"] - df["tries_away"]

    # Offensive: >= 4 tries and >= 3 more than the opponent
    off_home = (df["tries_home"] >= 4) & (tries_diff >= 3)
    off_away = (df["tries_away"] >= 4) & (tries_diff <= -3)
    # Defensive: lose by 7 or less
    def_home = (margin < 0) & (margin >= -7)
    def_away = (margin > 0) & (margin <= 7)

    df["bonus_home"] = off_home.astype("Int64") + def_home.astype("Int64")
    df["bonus_away"] = off_away.astype("Int64") + def_away.astype("Int64")

    # Win 4, draw 2, loss 0
    win_home = 4 * (margin > 0).astype("Int64") + 2 * (margin == 0).astype("Int64")
    win_away = 4 * (margin < 0).astype("Int64") + 2 * (margin == 0).astype("Int64")
    df["table_pts_home"] = win_home + df["bonus_home"]
    df["table_pts_away"] = win_away + df["bonus_away"]

    m = margin.astype(float)
    df["winner"] = np.select([m > 0, m < 0, m == 0],
                             [df["home"], df["away"], "draw"], default=None)
    return df


def load_all():
    """Both seasons in the same format, with derived columns."""
    prev = pd.read_csv(ROOT / "data/manual/matches_2025_26.csv")
    prev["season"] = "2025/26"
    prev["played"] = True

    cur = pd.read_csv(ROOT / "data/processed/matches.csv")

    df = pd.concat([prev[COLS], cur[COLS]], ignore_index=True)
    return add_derived(df)
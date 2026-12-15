import re
from pathlib import Path

import pandas as pd

from superxv.data.matches import COLS, add_derived

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")

MATCH_COLS = {
    1: "game", 2: "home", 3: "pts_home", 4: "pts_away", 5: "away",
    6: "tries_home", 7: "tries_away", 8: "bonus_home", 9: "bonus_away",
    10: "table_pts_home", 11: "table_pts_away", 12: "winner",
}
NUMERIC = ["pts_home", "pts_away", "tries_home", "tries_away",
           "bonus_home", "bonus_away", "table_pts_home", "table_pts_away"]


def latest_raw() -> Path:
    return sorted(RAW_DIR.glob("superxv_*.csv"))[-1]


def parse(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(path, header=None, dtype=str).fillna("")
    matches, standings, round_no = [], [], None

    for _, row in raw.iterrows():
        label = row[1].strip()
        if m := re.match(r"(\d+)ª JORNADA", label):
            round_no = int(m.group(1))
        elif label.startswith("JOGO"):
            rec = {name: row[i].strip() for i, name in MATCH_COLS.items()}
            rec["round"] = round_no
            matches.append(rec)
        elif re.match(r"\d+º$", label):
            standings.append({
                "position": int(label[:-1]), "club": row[2].strip(),
                "points": row[3], "played": row[4], "bonus": row[8],
                "pts_for": row[9], "pts_against": row[10],
                "tries_for": row[12], "tries_against": row[13],
                "conversions": row[15], "penalties": row[16],
            })

    matches = pd.DataFrame(matches)
    for col in NUMERIC:
        matches[col] = pd.to_numeric(matches[col], errors="coerce").astype("Int64")
    matches["played"] = matches["pts_home"].notna() & matches["pts_away"].notna()
    matches["game"] = matches["game"].str.extract(r"(\d+)").astype(int)

    standings = pd.DataFrame(standings)
    num = standings.columns.drop(["position", "club"])
    standings[num] = standings[num].apply(pd.to_numeric)
    return matches, standings


def check_bonus_rules(matches: pd.DataFrame) -> None:
    """Check our bonus rules against the official bonus points."""
    p = matches[matches["played"]]
    for side, other in [("home", "away"), ("away", "home")]:
        tries_diff = p[f"tries_{side}"] - p[f"tries_{other}"]
        margin = p[f"pts_{side}"] - p[f"pts_{other}"]
        offensive = (p[f"tries_{side}"] >= 4) & (tries_diff >= 3)
        defensive = (margin < 0) & (margin >= -7)
        expected = offensive.astype(int) + defensive.astype(int)
        wrong = p[expected != p[f"bonus_{side}"]]
        if len(wrong):
            print(f"Unexpected bonus ({side}):\n", wrong[["game", "home", "away"]])
    print("Bonus check done.")


def to_common_format(matches: pd.DataFrame) -> pd.DataFrame:
    """Same columns as the 2025/26 file, with derived columns recomputed."""
    matches = matches.copy()
    matches["season"] = "2026/27"
    matches["phase"] = "regular"
    matches["date"] = pd.NA
    return add_derived(matches[COLS])


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    matches, standings = parse(latest_raw())
    check_bonus_rules(matches)

    matches = to_common_format(matches)
    matches.to_csv(OUT_DIR / "matches.csv", index=False)
    standings.to_csv(OUT_DIR / "standings.csv", index=False)
    print(f"{matches['played'].sum()} played, {(~matches['played']).sum()} to play")
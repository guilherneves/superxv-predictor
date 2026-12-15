from datetime import date
from pathlib import Path

import requests

# Public Google Sheet of the FPR, tab "Super XV Portugal"
SHEET_ID = "2PACX-1vRFCp7e2J-sz9z7jOcG5meanT6X9hJCzK6cvrHatwq2S9WEI7T4VA5SZs71X4EOR_jQ_LvUMvcAJLq-"
GID = "368935836"
URL = f"https://docs.google.com/spreadsheets/d/e/{SHEET_ID}/pub?output=csv&single=true&gid={GID}"

RAW_DIR = Path("data/raw")


def fetch() -> Path:
    """Download today's version of the sheet to data/raw/superxv_<date>.csv."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    response = requests.get(URL, timeout=30)
    response.raise_for_status()
    out = RAW_DIR / f"superxv_{date.today().isoformat()}.csv"
    out.write_bytes(response.content)
    print(f"Saved: {out}")
    return out


if __name__ == "__main__":
    fetch()
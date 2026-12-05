"""Download Premier League results (and upcoming fixtures) from football-data.co.uk.

Each season is one CSV (E0 = English Premier League). Season codes look like
"2324" for 2023-24.
"""
from pathlib import Path

import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
BASE_URL = "https://www.football-data.co.uk/mmz4281/{code}/E0.csv"
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"

FIRST_SEASON = 2015  # 2015-16
LAST_SEASON = 2026   # 2026-27 (in progress)


def season_codes(first=FIRST_SEASON, last=LAST_SEASON):
    """2015 -> '1516', 2016 -> '1617', ..."""
    return [f"{y % 100:02d}{(y + 1) % 100:02d}" for y in range(first, last + 1)]


def fetch(url, dest):
    resp = requests.get(url, timeout=30, headers={"User-Agent": "match-outcome-predictor"})
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return len(resp.content)


def main(data_dir=DATA_DIR, last_season=LAST_SEASON):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for code in season_codes(last=last_season):
        dest = data_dir / f"E0_{code}.csv"
        try:
            size = fetch(BASE_URL.format(code=code), dest)
            print(f"season {code}: {size / 1024:.0f} KB")
        except requests.HTTPError as exc:
            print(f"season {code}: not available ({exc})")

    try:
        size = fetch(FIXTURES_URL, data_dir / "fixtures.csv")
        print(f"upcoming fixtures: {size / 1024:.0f} KB")
    except requests.HTTPError as exc:
        print(f"upcoming fixtures: not available ({exc})")


if __name__ == "__main__":
    main()

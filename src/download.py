"""Download Premier League results (and upcoming fixtures) from football-data.co.uk.

Each season is one CSV (E0 = English Premier League). Season codes look like
"2324" for 2023-24.
"""
import io
import os
from pathlib import Path

import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
BASE_URL = "https://www.football-data.co.uk/mmz4281/{code}/E0.csv"
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"

FIRST_SEASON = 2015  # 2015-16
LAST_SEASON = 2026   # 2026-27 (in progress)
MAX_BYTES = 20 * 1024 * 1024
SEASON_COLUMNS = {"Date", "HomeTeam", "AwayTeam", "FTR"}
FIXTURE_COLUMNS = {"Div", "Date", "HomeTeam", "AwayTeam"}


class BadDownload(Exception):
    """The server answered, but not with the data we expected (e.g. an HTML error page)."""


def season_codes(first=FIRST_SEASON, last=LAST_SEASON):
    """2015 -> '1516', 2016 -> '1617', ..."""
    return [f"{y % 100:02d}{(y + 1) % 100:02d}" for y in range(first, last + 1)]


def check_csv(content, required):
    """Raise BadDownload unless `content` is a CSV with the required columns."""
    if not content or len(content) > MAX_BYTES:
        raise BadDownload("empty or oversized file")
    try:
        try:
            head = pd.read_csv(io.BytesIO(content), encoding="utf-8-sig", nrows=5)
        except UnicodeDecodeError:
            head = pd.read_csv(io.BytesIO(content), encoding="latin-1", nrows=5)
    except Exception as exc:
        raise BadDownload(f"not a readable CSV ({exc})") from exc
    columns = {str(c).replace("ï»¿", "").strip() for c in head.columns}
    missing = required - columns
    if missing:
        raise BadDownload(f"missing columns {sorted(missing)}")


def replace_file(dest, content):
    """Write via a temporary file, so a failure never leaves a half-written file."""
    dest = Path(dest)
    tmp = dest.with_name(dest.name + ".tmp")
    tmp.write_bytes(content)
    os.replace(tmp, dest)


def fetch(url, dest):
    """Download a CSV and replace `dest` only if it really is the data we expect."""
    resp = requests.get(url, timeout=30, headers={"User-Agent": "match-outcome-predictor"})
    resp.raise_for_status()
    required = FIXTURE_COLUMNS if url == FIXTURES_URL else SEASON_COLUMNS
    check_csv(resp.content, required)
    replace_file(dest, resp.content)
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

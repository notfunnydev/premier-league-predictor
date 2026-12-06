"""Fast results and fixtures from the football-data.org API (free key needed).

football-data.co.uk (the main source) updates a day or two after each round but
has shots and corners. football-data.org has results within minutes of full time
but only the score. So the API fills the gap: its results are used until the
main source catches up, then the main source's fuller row replaces them.

Writes two files into the data folder:
  api_results.csv   finished matches (score only)
  api_fixtures.csv  upcoming and in-play matches (with live score if playing)
"""
import difflib
import os
import re
from pathlib import Path

import pandas as pd
import requests

API_URL = "https://api.football-data.org/v4/competitions/PL/matches"
SIGNUP_URL = "https://www.football-data.org/client/register"

# football-data.org name (without "FC"/"AFC") -> name used in football-data.co.uk files
NAME_MAP = {
    "Manchester City": "Man City", "Manchester United": "Man United",
    "Nottingham Forest": "Nott'm Forest", "Wolverhampton Wanderers": "Wolves",
    "Brighton & Hove Albion": "Brighton", "Tottenham Hotspur": "Tottenham",
    "West Ham United": "West Ham", "Newcastle United": "Newcastle",
    "Leeds United": "Leeds", "Leicester City": "Leicester", "Norwich City": "Norwich",
    "Coventry City": "Coventry", "Ipswich Town": "Ipswich", "Hull City": "Hull",
    "Luton Town": "Luton", "Cardiff City": "Cardiff", "Swansea City": "Swansea",
    "Stoke City": "Stoke", "West Bromwich Albion": "West Brom",
    "Huddersfield Town": "Huddersfield", "Sheffield Wednesday": "Sheffield Weds",
    "Birmingham City": "Birmingham", "Blackburn Rovers": "Blackburn",
    "Derby County": "Derby", "Preston North End": "Preston", "Queens Park Rangers": "QPR",
}
LIVE_STATUSES = {"IN_PLAY", "PAUSED"}
UPCOMING_STATUSES = {"SCHEDULED", "TIMED"} | LIVE_STATUSES


class ApiError(Exception):
    pass


def to_local_name(api_name, known_teams):
    name = re.sub(r"^(AFC|FC)\s+|\s+(AFC|FC)$", "", api_name.strip())
    if name in NAME_MAP:
        return NAME_MAP[name]
    if name in known_teams:
        return name
    close = difflib.get_close_matches(name, known_teams, n=1, cutoff=0.75)
    return close[0] if close else name


def season_code(start_year):
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def fetch_matches(api_key):
    resp = requests.get(API_URL, headers={"X-Auth-Token": api_key}, timeout=20)
    if resp.status_code in (401, 403):
        raise ApiError("football-data.org rejected the API key. Check it in Settings.")
    if resp.status_code == 429:
        raise ApiError("football-data.org rate limit reached. Try again in a minute.")
    resp.raise_for_status()
    return resp.json()


def parse_matches(payload, known_teams):
    """Turn the API response into (results, fixtures) DataFrames using local team names."""
    rows = []
    for m in payload.get("matches", []):
        start = int(m["season"]["startDate"][:4])
        kickoff = pd.Timestamp(m["utcDate"]).tz_convert("Europe/London")
        ft = (m.get("score") or {}).get("fullTime") or {}
        rows.append({
            "Date": kickoff.tz_localize(None).normalize(),
            "Time": f"{kickoff:%H:%M}",
            "HomeTeam": to_local_name(m["homeTeam"]["name"], known_teams),
            "AwayTeam": to_local_name(m["awayTeam"]["name"], known_teams),
            "Season": season_code(start),
            "Status": m["status"],
            "FTHG": ft.get("home"),
            "FTAG": ft.get("away"),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df, df
    finished = df[df["Status"] == "FINISHED"].dropna(subset=["FTHG", "FTAG"]).copy()
    finished[["FTHG", "FTAG"]] = finished[["FTHG", "FTAG"]].astype(int)
    finished["FTR"] = [("H" if h > a else "A" if a > h else "D")
                       for h, a in zip(finished["FTHG"], finished["FTAG"])]
    upcoming = df[df["Status"].isin(UPCOMING_STATUSES)].copy()
    return finished.drop(columns=["Status", "Time"]), upcoming


def update(data_dir, api_key, known_teams):
    """Download and save. Returns (number of results, number of upcoming fixtures)."""
    payload = fetch_matches(api_key)
    if not isinstance(payload, dict) or not payload.get("matches"):
        raise ApiError("football-data.org sent no matches. Keeping the previous data.")
    results, fixtures = parse_matches(payload, known_teams)
    data_dir = Path(data_dir)
    # Write via temp files, so a failure never leaves a half-written file behind.
    for df, name in ((results, "api_results.csv"), (fixtures, "api_fixtures.csv")):
        if df.empty:
            df = pd.DataFrame(columns=["Date", "HomeTeam", "AwayTeam", "Season"])
        tmp = data_dir / f"{name}.tmp"
        df.to_csv(tmp, index=False)
        os.replace(tmp, data_dir / name)
    return len(results), len(fixtures)

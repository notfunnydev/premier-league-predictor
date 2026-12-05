"""Load match data and turn it into pre-match features.

The golden rule: every feature for a match is built ONLY from matches played
before it. Rolling stats are shifted by one game and Elo ratings are recorded
before being updated, so the result of a match never leaks into its own row.

Upcoming fixtures (no result yet) go through exactly the same code, which keeps
training and prediction consistent.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

WINDOW = 5              # recent-form window (matches)
ELO_START = 1500
ELO_PROMOTED = 1400     # newly promoted sides start below average
ELO_K = 20
ELO_HOME_ADV = 60
ELO_SEASON_REGRESS = 0.2  # pull ratings 20% back toward the mean each summer

RESULT_TO_LABEL = {"H": 0, "D": 1, "A": 2}
LABEL_NAMES = ["Home win", "Draw", "Away win"]

RAW_COLS = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR",
            "HS", "AS", "HST", "AST", "HC", "AC", "B365H", "B365D", "B365A"]

# Per-team stats we track; each becomes a rolling average over the last WINDOW games.
TEAM_STATS = ["goals_for", "goals_against", "shots_for", "shots_against",
              "sot_for", "sot_against", "corners_for", "points"]


def read_csv(path):
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(path, encoding="latin-1")
    df.columns = [c.replace("ï»¿", "").strip() for c in df.columns]
    return df


def load_matches(data_dir=DATA_DIR):
    """All downloaded seasons in one table, oldest first."""
    frames = []
    for path in sorted(Path(data_dir).glob("E0_*.csv")):
        df = read_csv(path)
        df = df.dropna(subset=["HomeTeam", "AwayTeam"])
        df = df[[c for c in RAW_COLS if c in df.columns]].copy()
        df["Season"] = path.stem.split("_")[1]  # e.g. "2324"
        frames.append(df)
    matches = pd.concat(frames, ignore_index=True)
    matches["Date"] = pd.to_datetime(matches["Date"], dayfirst=True, format="mixed")

    # Fast results from football-data.org (score only), for games the main
    # source hasn't published yet. Once it has, its fuller row wins.
    api_path = Path(data_dir) / "api_results.csv"
    if api_path.exists():
        api = pd.read_csv(api_path, parse_dates=["Date"], dtype={"Season": str})
        have = set(zip(matches["Season"], matches["HomeTeam"], matches["AwayTeam"]))
        api = api[[k not in have for k in zip(api["Season"], api["HomeTeam"], api["AwayTeam"])]]
        if not api.empty:
            matches = pd.concat([matches, api.assign(Source="live feed")], ignore_index=True)
    return matches.sort_values("Date", kind="stable").reset_index(drop=True)


def load_upcoming(played, data_dir=DATA_DIR):
    """Premier League fixtures that haven't been played yet, from fixtures.csv and
    (if present) the football-data.org feed, which also carries live scores."""
    frames = []
    season = played["Season"].iloc[-1]
    path = Path(data_dir) / "fixtures.csv"
    if path.exists():
        fx = read_csv(path)
        fx = fx[fx["Div"] == "E0"].copy()
        fx["Date"] = pd.to_datetime(fx["Date"], dayfirst=True, format="mixed")
        fx = fx[[c for c in RAW_COLS + ["Time"] if c in fx.columns]].copy()
        fx["Season"] = season
        frames.append(fx)
    api_path = Path(data_dir) / "api_fixtures.csv"
    if api_path.exists():
        api = pd.read_csv(api_path, parse_dates=["Date"], dtype={"Season": str})
        # A live score must never be read as a result: keep it in its own columns.
        api = api.rename(columns={"FTHG": "LiveHome", "FTAG": "LiveAway"})
        frames.insert(0, api)  # first, so it wins the de-duplication below
    if not frames:
        return pd.DataFrame(columns=["Date", "HomeTeam", "AwayTeam", "Season"])
    fx = pd.concat(frames, ignore_index=True)
    fx = fx.drop_duplicates(subset=["HomeTeam", "AwayTeam"], keep="first")
    already = set(zip(played["Season"], played["HomeTeam"], played["AwayTeam"]))
    fx = fx[[(s, h, a) not in already for s, h, a in zip(fx["Season"], fx["HomeTeam"], fx["AwayTeam"])]]
    order = ["Date", "Time"] if "Time" in fx.columns else ["Date"]
    return fx.sort_values(order, kind="stable", na_position="last").reset_index(drop=True)


def _team_view(matches):
    """One row per team per match (two rows per match), from that team's point of view."""
    m = matches
    points_home = m["FTR"].map({"H": 3, "D": 1, "A": 0})
    points_away = m["FTR"].map({"H": 0, "D": 1, "A": 3})
    home = pd.DataFrame({
        "match_id": m.index, "Date": m["Date"], "team": m["HomeTeam"], "is_home": 1,
        "goals_for": m["FTHG"], "goals_against": m["FTAG"],
        "shots_for": m["HS"], "shots_against": m["AS"],
        "sot_for": m["HST"], "sot_against": m["AST"],
        "corners_for": m["HC"], "points": points_home,
    })
    away = pd.DataFrame({
        "match_id": m.index, "Date": m["Date"], "team": m["AwayTeam"], "is_home": 0,
        "goals_for": m["FTAG"], "goals_against": m["FTHG"],
        "shots_for": m["AS"], "shots_against": m["HS"],
        "sot_for": m["AST"], "sot_against": m["HST"],
        "corners_for": m["AC"], "points": points_away,
    })
    return pd.concat([home, away]).sort_values(["Date", "match_id"], kind="stable")


def _rolling_form(team_rows):
    """Average of each stat over the team's previous WINDOW matches (not including this one)."""
    g = team_rows.groupby("team", sort=False)
    out = team_rows[["match_id", "team", "is_home"]].copy()
    for stat in TEAM_STATS:
        out[f"{stat}_avg"] = g[stat].transform(
            lambda s: s.shift(1).rolling(WINDOW, min_periods=1).mean())
    # Longer-term strength: points per game over the last 19 matches (half a season).
    out["ppg_long"] = g["points"].transform(lambda s: s.shift(1).rolling(19, min_periods=1).mean())
    prev_date = g["Date"].shift(1)
    out["rest_days"] = (team_rows["Date"] - prev_date).dt.days.clip(upper=14)
    return out


def _elo_ratings(matches):
    """Pre-match Elo rating for home and away team. Unplayed matches don't update ratings."""
    ratings = {}
    seen_seasons = {}
    home_elo, away_elo = np.empty(len(matches)), np.empty(len(matches))
    last_season = None
    for i, row in enumerate(matches.itertuples(index=False)):
        if row.Season != last_season:
            # New season: regress existing ratings toward the mean.
            for t in ratings:
                ratings[t] = ratings[t] + ELO_SEASON_REGRESS * (ELO_START - ratings[t])
            last_season = row.Season
        for team in (row.HomeTeam, row.AwayTeam):
            if team not in ratings:
                # Teams in the very first season are established; later arrivals are promoted.
                first = matches["Season"].iloc[0]
                ratings[team] = ELO_START if row.Season == first else ELO_PROMOTED
            seen_seasons.setdefault(team, row.Season)
        rh, ra = ratings[row.HomeTeam], ratings[row.AwayTeam]
        home_elo[i], away_elo[i] = rh, ra
        if row.FTR not in RESULT_TO_LABEL:
            continue  # fixture not played yet
        expected_home = 1 / (1 + 10 ** ((ra - rh - ELO_HOME_ADV) / 400))
        actual_home = {"H": 1.0, "D": 0.5, "A": 0.0}[row.FTR]
        # Scale the update by goal margin so a 4-0 counts more than a 1-0.
        margin = abs(row.FTHG - row.FTAG)
        mult = np.log1p(margin) + 1 if margin > 0 else 1
        delta = ELO_K * mult * (actual_home - expected_home)
        ratings[row.HomeTeam] = rh + delta
        ratings[row.AwayTeam] = ra - delta
    return home_elo, away_elo


def build_features(matches):
    """Return one row per match with pre-match features, the target and odds."""
    matches = matches.reset_index(drop=True)
    form = _rolling_form(_team_view(matches))
    stat_cols = [c for c in form.columns if c not in ("match_id", "team", "is_home")]

    home = form[form["is_home"] == 1].set_index("match_id")[stat_cols].add_prefix("home_")
    away = form[form["is_home"] == 0].set_index("match_id")[stat_cols].add_prefix("away_")
    df = matches.join(home).join(away)

    df["home_elo"], df["away_elo"] = _elo_ratings(matches)
    df["elo_diff"] = df["home_elo"] - df["away_elo"]
    for col in stat_cols:
        df[f"diff_{col}"] = df[f"home_{col}"] - df[f"away_{col}"]

    df["target"] = df["FTR"].map(RESULT_TO_LABEL)
    return df


def feature_columns(df):
    prefixes = ("home_", "away_", "diff_")
    return [c for c in df.columns if c.startswith(prefixes)] + ["elo_diff"]


if __name__ == "__main__":
    m = load_matches()
    f = build_features(m)
    cols = feature_columns(f)
    print(f"{len(f)} matches, {len(cols)} features")
    print(f[["Date", "HomeTeam", "AwayTeam", "FTR", "home_points_avg", "away_points_avg", "elo_diff"]].tail(5).to_string())

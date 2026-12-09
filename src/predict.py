"""Predict upcoming Premier League matches with the saved model.

Usage:
    python src/predict.py                        # fixtures from data/fixtures.csv
    python src/predict.py "Arsenal v Chelsea" "Leeds v Fulham"   # your own fixtures

Run src/download.py first to pick up the latest results and fixtures.
"""
import sys
from pathlib import Path

import pandas as pd

from features import LABEL_NAMES, load_matches, load_upcoming
from engine import Engine

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "model_trees.json"


def parse_fixtures(args, played):
    teams = set(played["HomeTeam"]) | set(played["AwayTeam"])
    rows = []
    for arg in args:
        try:
            home, away = [t.strip() for t in arg.split(" v ")]
        except ValueError:
            sys.exit(f'Write fixtures as "Home v Away", got: {arg}')
        for t in (home, away):
            if t not in teams:
                sys.exit(f"Unknown team '{t}'. Names as in the data, e.g. {sorted(teams)[:6]}")
        rows.append({"Date": pd.Timestamp.today().normalize(), "HomeTeam": home, "AwayTeam": away})
    fx = pd.DataFrame(rows)
    fx["Season"] = played["Season"].iloc[-1]
    return fx


def main():
    played = load_matches()
    played = played[played["FTR"].notna()].reset_index(drop=True)
    upcoming = parse_fixtures(sys.argv[1:], played) if len(sys.argv) > 1 else load_upcoming(played)
    if upcoming.empty:
        sys.exit("No upcoming fixtures found. Pass some, e.g. \"Arsenal v Chelsea\".")

    engine = Engine(MODEL_PATH)
    engine.refresh(played, list(upcoming["HomeTeam"]) + list(upcoming["AwayTeam"]))
    preds = engine.predict_fixtures(upcoming)
    print(f"{'Date':<12}{'Match':<34}{'Home':>7}{'Draw':>7}{'Away':>7}   Pick")
    for row in preds.itertuples():
        p = [row.p_home, row.p_draw, row.p_away]
        match = f"{row.HomeTeam} v {row.AwayTeam}"
        print(f"{row.Date:%Y-%m-%d}  {match:<34}{p[0]:>7.0%}{p[1]:>7.0%}{p[2]:>7.0%}   "
              f"{LABEL_NAMES[max(range(3), key=p.__getitem__)]}")


if __name__ == "__main__":
    main()

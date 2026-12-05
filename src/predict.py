"""Predict upcoming Premier League matches with the saved model.

Usage:
    python src/predict.py                        # fixtures from data/fixtures.csv
    python src/predict.py "Arsenal v Chelsea" "Leeds v Fulham"   # your own fixtures

Run src/download.py first to pick up the latest results and fixtures.
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

from features import LABEL_NAMES, build_features, load_matches, load_upcoming

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "xgb_final.joblib"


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
    bundle = joblib.load(MODEL_PATH)
    model, cols = bundle["model"], bundle["features"]

    played = load_matches()
    played = played[played["FTR"].notna()]
    upcoming = parse_fixtures(sys.argv[1:], played) if len(sys.argv) > 1 else load_upcoming(played)
    if upcoming.empty:
        sys.exit("No upcoming fixtures found. Pass some, e.g. \"Arsenal v Chelsea\".")

    # Upcoming games go through the same feature pipeline, after all played matches.
    feats = build_features(pd.concat([played, upcoming], ignore_index=True))
    feats = feats.tail(len(upcoming))
    probs = model.predict_proba(feats[cols])

    print(f"{'Date':<12}{'Match':<34}{'Home':>7}{'Draw':>7}{'Away':>7}   Pick")
    for (_, row), p in zip(feats.iterrows(), probs):
        match = f"{row.HomeTeam} v {row.AwayTeam}"
        print(f"{row.Date:%Y-%m-%d}  {match:<34}{p[0]:>7.0%}{p[1]:>7.0%}{p[2]:>7.0%}   "
              f"{LABEL_NAMES[p.argmax()]}")


if __name__ == "__main__":
    main()

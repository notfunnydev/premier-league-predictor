"""Prediction log: save predictions before games, then mark them right or wrong.

A prediction is only logged while the game's result is NOT in the data the
model used, so it can never be informed by the result it's judged against.
"""
import os
from datetime import datetime
from pathlib import Path

import pandas as pd

from features import LABEL_NAMES

KEY = ["Season", "HomeTeam", "AwayTeam"]
COLUMNS = KEY + ["Date", "p_home", "p_draw", "p_away", "pick", "logged_at"]


def load(path):
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    try:
        log = pd.read_csv(path, parse_dates=["Date"], dtype={"Season": str})
        if not set(COLUMNS) <= set(log.columns):
            raise ValueError("missing columns")
        return log
    except Exception:
        # Damaged log: keep it for inspection and start a fresh one rather than crash.
        os.replace(path, path.with_name("predictions.bad.csv"))
        return pd.DataFrame(columns=COLUMNS)


def record(path, preds, played, horizon=None):
    """Save or refresh predictions for fixtures that haven't been played yet.

    `preds` has one row per fixture with p_home / p_draw / p_away. A fixture's
    entry keeps being refreshed (newer data, same game) until its result arrives;
    after that it's frozen.
    """
    log = load(path)
    played_keys = set(zip(played["Season"], played["HomeTeam"], played["AwayTeam"]))
    if horizon is not None and not log.empty:
        # Drop still-unplayed entries beyond the horizon (re-logged when they come into range).
        unplayed = [k not in played_keys for k in zip(log["Season"], log["HomeTeam"], log["AwayTeam"])]
        stale = pd.Series(unplayed, index=log.index) & (log["Date"] >= horizon)
        if stale.any():
            log = log[~stale]
            log.to_csv(path, index=False)
    if preds.empty:
        return
    latest_result = played["Date"].max()
    rows = []
    for r in preds.itertuples():
        if (r.Season, r.HomeTeam, r.AwayTeam) in played_keys or r.Date < latest_result:
            continue
        if getattr(r, "Status", None) in ("IN_PLAY", "PAUSED", "FINISHED"):
            continue  # already kicked off: keep whatever was logged before kickoff
        probs = [r.p_home, r.p_draw, r.p_away]
        rows.append({"Season": r.Season, "HomeTeam": r.HomeTeam, "AwayTeam": r.AwayTeam,
                     "Date": r.Date, "p_home": round(r.p_home, 4), "p_draw": round(r.p_draw, 4),
                     "p_away": round(r.p_away, 4), "pick": "HDA"[max(range(3), key=probs.__getitem__)],
                     "logged_at": datetime.now().isoformat(timespec="minutes")})
    if not rows:
        return
    new = pd.DataFrame(rows)
    keep = log[~log.set_index(KEY).index.isin(new.set_index(KEY).index)] if not log.empty else log
    pd.concat([keep, new], ignore_index=True).sort_values("Date").to_csv(path, index=False)


def settle(path, played):
    """The log joined with real results: adds `result` and `correct` (NaN while waiting)."""
    log = load(path)
    if log.empty:
        return log.assign(result=[], correct=[])
    res = played[KEY + ["FTR", "FTHG", "FTAG"]].drop_duplicates(subset=KEY, keep="last")
    out = log.merge(res, on=KEY, how="left")
    out["result"] = out["FTR"]
    out["correct"] = (out["pick"] == out["FTR"]).where(out["FTR"].notna())
    out["week"] = out["Date"] - pd.to_timedelta(out["Date"].dt.weekday, unit="D")
    return out


def pick_label(code, home, away):
    return {"H": f"{home} win", "D": "Draw", "A": f"{away} win"}.get(code, "")


__all__ = ["load", "record", "settle", "pick_label", "LABEL_NAMES"]

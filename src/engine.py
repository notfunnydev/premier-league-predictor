"""Fast prediction engine for the desktop app.

Two speed-ups over predicting with the full pipeline each time:

1. TreeModel evaluates the trained XGBoost trees with plain NumPy, so the app
   doesn't need xgboost (or scipy) at all. `export_trees` writes the trees from
   the trained model; `train.py` calls it.
2. TeamStates computes every team's pre-match feature values once per data load,
   using the same `build_features` code as training. A prediction is then just
   assembling one row from two teams' states, which takes well under a millisecond.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import build_features

PHANTOM = "__placeholder__"   # stands in for "any opponent" when building team states


# --- model ------------------------------------------------------------------------
class TreeModel:
    def __init__(self, path):
        spec = json.loads(Path(path).read_text())
        self.features = spec["features"]
        self.base_margin = np.asarray(spec["base_margin"], dtype=np.float64)
        self.trees = _pack(spec["trees"])

    def margins(self, X):
        """Raw per-class scores (base margin + tree sums), as XGBoost's output_margin."""
        return self.base_margin + _raw_sums(self.trees, X)

    def predict(self, X):
        """Probabilities [home win, draw, away win] for each row of X (columns = self.features)."""
        m = self.margins(X)
        m -= m.max(axis=1, keepdims=True)
        p = np.exp(m)
        return p / p.sum(axis=1, keepdims=True)


def export_trees(xgb_json_path, out_path, sample_X):
    """Convert a saved XGBoost multi-class model into the TreeModel format.

    The base margin is taken from XGBoost itself (output_margin minus the tree
    sums on a sample row), so it's right whatever XGBoost's base_score format.
    """
    import xgboost as xgb

    raw = json.loads(Path(xgb_json_path).read_text())
    model = raw["learner"]["gradient_booster"]["model"]
    trees = []
    for t, cls in zip(model["trees"], model["tree_info"]):
        trees.append({
            "cls": int(cls),
            "feat": t["split_indices"],
            "thr": t["split_conditions"],
            "left": t["left_children"],
            "right": t["right_children"],
            "default_left": t["default_left"],
            "leaf": t["split_conditions"],   # leaves store their value in split_conditions
        })
    booster = xgb.Booster()
    booster.load_model(str(xgb_json_path))
    features = booster.feature_names
    spec = {"features": features, "base_margin": [0.0, 0.0, 0.0], "trees": trees}
    Path(out_path).write_text(json.dumps(spec))

    sample = pd.DataFrame(sample_X, columns=features).head(200)
    xgb_margin = booster.predict(xgb.DMatrix(sample), output_margin=True)
    tree_sums = _raw_sums(TreeModel(out_path).trees, sample.to_numpy())
    spec["base_margin"] = (xgb_margin - tree_sums).mean(axis=0).tolist()
    Path(out_path).write_text(json.dumps(spec))
    return spec["base_margin"]


def _pack(trees):
    """All trees in flat arrays (children re-indexed globally), so every tree can be
    walked at the same time instead of one Python loop per tree."""
    feat, thr, left, right, dleft, leaf, roots, cls = [], [], [], [], [], [], [], []
    offset = 0
    for t in trees:
        n = len(t["left"])
        roots.append(offset)
        cls.append(int(t["cls"]))
        feat += list(t["feat"])
        thr += list(t["thr"])
        left += [c + offset if c != -1 else -1 for c in t["left"]]
        right += [c + offset if c != -1 else -1 for c in t["right"]]
        dleft += list(t["default_left"])
        leaf += list(t["leaf"])
        offset += n
    return {"feat": np.array(feat, dtype=np.int64), "thr": np.array(thr, dtype=np.float32),
            "left": np.array(left, dtype=np.int64), "right": np.array(right, dtype=np.int64),
            "default_left": np.array(dleft, dtype=bool), "leaf": np.array(leaf, dtype=np.float64),
            "roots": np.array(roots, dtype=np.int64), "cls": np.array(cls, dtype=np.int64)}


def _raw_sums(packed, X):
    """Sum of leaf values per class for each row. XGBoost compares features in
    float32: go left if x < threshold, missing values follow default_left."""
    X = np.asarray(X, dtype=np.float32)
    n, T = len(X), len(packed["roots"])
    node = np.broadcast_to(packed["roots"], (n, T)).copy()      # one walker per (row, tree)
    rows = np.repeat(np.arange(n)[:, None], T, axis=1)
    while True:
        left = packed["left"][node]
        active = left != -1
        if not active.any():
            break
        nd = node[active]
        x = X[rows[active], packed["feat"][nd]]
        go_left = np.where(np.isnan(x), packed["default_left"][nd], x < packed["thr"][nd])
        node[active] = np.where(go_left, left[active], packed["right"][nd])
    out = np.zeros((n, 3))
    leaf_values = packed["leaf"][node]                         # (n, T)
    for c in range(3):
        out[:, c] = leaf_values[:, packed["cls"] == c].sum(axis=1)
    return out


# --- team states -------------------------------------------------------------------
class TeamStates:
    """Each team's pre-match feature values as of its next game."""

    def __init__(self, played, teams, features):
        self.features = features
        self.season = played["Season"].iloc[-1]
        date = played["Date"].max() + pd.Timedelta(days=1)
        teams = sorted(set(teams))
        self.home, self.away = {}, {}
        for side, prefix in (("home", "home_"), ("away", "away_")):
            rows = pd.DataFrame({
                "Date": date,
                "HomeTeam": teams if side == "home" else PHANTOM,
                "AwayTeam": PHANTOM if side == "home" else teams,
                "Season": self.season,
            })
            feats = build_features(pd.concat([played, rows], ignore_index=True)).tail(len(teams))
            cols = [c for c in feats.columns if c.startswith(prefix)]
            store = self.home if side == "home" else self.away
            for team, (_, r) in zip(teams, feats[cols].iterrows()):
                store[team] = {c[len(prefix):]: r[c] for c in cols}
        last = pd.concat([played[["Date", "HomeTeam"]].rename(columns={"HomeTeam": "team"}),
                          played[["Date", "AwayTeam"]].rename(columns={"AwayTeam": "team"})])
        self.last_date = last.groupby("team")["Date"].max().to_dict()

    def row(self, home, away, date):
        """One feature row (dict) for home v away on `date`."""
        h = dict(self.home[home])
        a = dict(self.away[away])
        for side, team in ((h, home), (a, away)):
            last = self.last_date.get(team)
            side["rest_days"] = min((date - last).days, 14) if last is not None else np.nan
        values = {}
        for c in self.features:
            if c == "elo_diff":
                values[c] = h["elo"] - a["elo"]
            elif c.startswith("home_"):
                values[c] = h[c[5:]]
            elif c.startswith("away_"):
                values[c] = a[c[5:]]
            elif c.startswith("diff_"):
                values[c] = h[c[5:]] - a[c[5:]]
        return values


class Engine:
    """Model + team states: predict any matchup or list of fixtures quickly."""

    def __init__(self, model_path):
        self.model = TreeModel(model_path)
        self.states = None

    def refresh(self, played, teams):
        self.states = TeamStates(played, teams, self.model.features)

    def predict_rows(self, matchups):
        """matchups: iterable of (home, away, date). Returns an (n, 3) array."""
        X = [[self.states.row(h, a, d)[c] for c in self.model.features] for h, a, d in matchups]
        if not X:
            return np.zeros((0, 3))
        return self.model.predict(np.array(X, dtype=np.float64))

    def predict_one(self, home, away, date=None):
        date = date or pd.Timestamp.today().normalize()
        p = self.predict_rows([(home, away, date)])[0]
        st = self.states
        return {"home": float(p[0]), "draw": float(p[1]), "away": float(p[2]),
                "home_elo": float(st.home[home]["elo"]), "away_elo": float(st.away[away]["elo"])}

    def predict_fixtures(self, fixtures):
        """Add p_home / p_draw / p_away columns to a fixtures DataFrame."""
        out = fixtures.copy()
        known = set(self.states.home) & set(self.states.away)
        ok = out["HomeTeam"].isin(known) & out["AwayTeam"].isin(known)
        out = out[ok].reset_index(drop=True)
        p = self.predict_rows(zip(out["HomeTeam"], out["AwayTeam"], out["Date"]))
        out["p_home"], out["p_draw"], out["p_away"] = (p[:, 0], p[:, 1], p[:, 2]) if len(out) else ([], [], [])
        return out

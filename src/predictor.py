"""Team summaries (form, league table) shared by the CLI and the app, plus the
original full-pipeline XGBoost predictor, kept as the reference the fast engine
(engine.py) is tested against. xgboost is only imported if that class is used.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from features import build_features


class Predictor:
    def __init__(self, model_path):
        import xgboost as xgb
        self._xgb = xgb
        self.booster = xgb.Booster()
        self.booster.load_model(str(model_path))
        self.features = self.booster.feature_names

    def predict(self, played, fixtures):
        """Probabilities [home, draw, away] for each fixture (a DataFrame with
        Date, HomeTeam, AwayTeam, Season), built from all played matches."""
        if fixtures.empty:
            return fixtures.assign(p_home=[], p_draw=[], p_away=[])
        feats = build_features(pd.concat([played, fixtures], ignore_index=True))
        feats = feats.tail(len(fixtures)).reset_index(drop=True)
        probs = self.booster.predict(self._xgb.DMatrix(feats[self.features]))
        out = feats.copy()
        out["p_home"], out["p_draw"], out["p_away"] = probs[:, 0], probs[:, 1], probs[:, 2]
        return out


@dataclass
class TeamSnapshot:
    """Recent numbers for one team, for display next to a prediction."""
    name: str
    form: list = field(default_factory=list)   # last 5 results, oldest first: "W"/"D"/"L"
    goals_for: float = np.nan
    goals_against: float = np.nan
    position: int | None = None


def team_snapshot(played, team, window=5):
    games = played[(played["HomeTeam"] == team) | (played["AwayTeam"] == team)].tail(window)
    form, gf, ga = [], [], []
    for row in games.itertuples():
        home = row.HomeTeam == team
        scored, conceded = (row.FTHG, row.FTAG) if home else (row.FTAG, row.FTHG)
        gf.append(scored)
        ga.append(conceded)
        form.append("W" if scored > conceded else "D" if scored == conceded else "L")
    snap = TeamSnapshot(team, form, np.mean(gf) if gf else np.nan, np.mean(ga) if ga else np.nan)
    table = league_table(played)
    if team in table.index:
        snap.position = int(table.index.get_loc(team)) + 1
    return snap


def league_table(played):
    """Current-season table: points, then goal difference, then goals scored."""
    season = played[played["Season"] == played["Season"].iloc[-1]]
    rows = {}
    for r in season.itertuples():
        for team, gf, ga in ((r.HomeTeam, r.FTHG, r.FTAG), (r.AwayTeam, r.FTAG, r.FTHG)):
            t = rows.setdefault(team, {"P": 0, "Pts": 0, "GF": 0, "GA": 0})
            t["P"] += 1
            t["GF"] += gf
            t["GA"] += ga
            t["Pts"] += 3 if gf > ga else 1 if gf == ga else 0
    table = pd.DataFrame.from_dict(rows, orient="index")
    table["GD"] = table["GF"] - table["GA"]
    return table.sort_values(["Pts", "GD", "GF"], ascending=False)


def current_teams(played):
    season = played[played["Season"] == played["Season"].iloc[-1]]
    return sorted(set(season["HomeTeam"]) | set(season["AwayTeam"]))

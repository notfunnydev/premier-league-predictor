"""Train Random Forest and XGBoost match-outcome models and evaluate them.

Evaluation is strictly chronological:
  * Backtest:  train on 2016-17 .. 2024-25, test on the full 2025-26 season.
  * Live test: retrain through 2025-26, test on the 2026-27 games played so far
               (these were "upcoming games" relative to the training data).
The final model (trained on every played match) is saved for predict.py.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss
from sklearn.model_selection import TimeSeriesSplit
from xgboost import XGBClassifier

import plots
from engine import export_trees
from features import build_features, feature_columns, load_matches

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"

WARMUP_SEASON = "1516"   # used only to seed rolling stats / Elo, never trained on
TEST_SEASON = "2526"
LIVE_SEASON = "2627"

XGB_GRID = [
    {"max_depth": d, "learning_rate": lr, "n_estimators": n}
    for d in (1, 2, 3) for lr in (0.01, 0.02, 0.05) for n in (100, 200, 400)
]


def make_rf():
    return RandomForestClassifier(n_estimators=500, max_depth=8, min_samples_leaf=20,
                                  max_features="sqrt", n_jobs=-1, random_state=42)


def make_xgb(**params):
    return XGBClassifier(objective="multi:softprob", eval_metric="mlogloss",
                         subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                         random_state=42, n_jobs=-1, **params)


def tune_xgb(X, y):
    """Pick XGBoost settings by time-ordered cross-validation on the training data only."""
    cv = TimeSeriesSplit(n_splits=4)
    best, best_loss = None, np.inf
    for params in XGB_GRID:
        losses = []
        for tr, va in cv.split(X):
            model = make_xgb(**params).fit(X.iloc[tr], y.iloc[tr])
            losses.append(log_loss(y.iloc[va], model.predict_proba(X.iloc[va]), labels=[0, 1, 2]))
        if np.mean(losses) < best_loss:
            best, best_loss = params, np.mean(losses)
    print(f"  best XGBoost params {best} (CV log loss {best_loss:.4f})")
    return best


def bookmaker_probs(df):
    """Bet365 odds -> probabilities (normalised to remove the bookmaker's margin)."""
    inv = 1 / df[["B365H", "B365D", "B365A"]].to_numpy(dtype=float)
    return inv / inv.sum(axis=1, keepdims=True)


def evaluate(train, test, cols, xgb_params=None):
    X_tr, y_tr = train[cols], train["target"].astype(int)
    X_te, y_te = test[cols], test["target"].astype(int)
    if xgb_params is None:
        xgb_params = tune_xgb(X_tr, y_tr)

    rf = make_rf().fit(X_tr, y_tr)
    xgb = make_xgb(**xgb_params).fit(X_tr, y_tr)

    probs = {
        "XGBoost": xgb.predict_proba(X_te),
        "Random Forest": rf.predict_proba(X_te),
        "Bookmaker odds": bookmaker_probs(test),
        # Always "home win", with probabilities = training-set result frequencies.
        "Always home win": np.tile(np.bincount(y_tr, minlength=3) / len(y_tr), (len(test), 1)),
    }
    results = {}
    for name, p in probs.items():
        pred = p.argmax(axis=1)
        results[name] = {
            "accuracy": accuracy_score(y_te, pred),
            "log_loss": log_loss(y_te, p, labels=[0, 1, 2]),
            "draws_predicted": int((pred == 1).sum()),
            "correct": (pred == y_te.to_numpy()).astype(int).tolist(),
        }
    return results, rf, xgb, xgb_params


def print_table(title, results, n):
    print(f"\n{title} ({n} matches)")
    print(f"  {'approach':<18}{'accuracy':>10}{'log loss':>10}{'draws called':>14}")
    for name, r in results.items():
        print(f"  {name:<18}{r['accuracy']:>10.1%}{r['log_loss']:>10.3f}{r['draws_predicted']:>14}")


def main():
    OUT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    df = build_features(load_matches())
    cols = feature_columns(df)
    played = df[df["target"].notna() & (df["Season"] != WARMUP_SEASON)]
    played = played.dropna(subset=["B365H", "B365D", "B365A"])

    # 1) Backtest on a full held-out season.
    train = played[played["Season"] < TEST_SEASON]
    test = played[played["Season"] == TEST_SEASON]
    print(f"Backtest: training on {len(train)} matches, testing on {TEST_SEASON}")
    backtest, rf, xgb, xgb_params = evaluate(train, test, cols)
    print_table(f"Season 20{TEST_SEASON[:2]}-{TEST_SEASON[2:]}", backtest, len(test))

    # 2) "Live" test on this season's matches so far.
    train_live = played[played["Season"] <= TEST_SEASON]
    live = played[played["Season"] == LIVE_SEASON]
    live_results = None
    if len(live):
        live_results, *_ = evaluate(train_live, live, cols, xgb_params)
        print_table(f"Season 20{LIVE_SEASON[:2]}-{LIVE_SEASON[2:]} so far", live_results, len(live))

    # Charts (from the backtest season).
    y_te = test["target"].astype(int)
    xgb_pred = xgb.predict(test[cols])
    imp = permutation_importance(xgb, test[cols], y_te, scoring="neg_log_loss",
                                 n_repeats=10, random_state=42)
    importance = pd.Series(imp.importances_mean, index=cols).sort_values(ascending=False)

    plots.accuracy_bars(backtest, live_results, OUT_DIR / "accuracy_comparison.png")
    plots.confusion(confusion_matrix(y_te, xgb_pred, labels=[0, 1, 2]),
                    OUT_DIR / "confusion_matrix.png")
    plots.feature_importance(importance.head(10), OUT_DIR / "feature_importance.png")
    plots.rolling_accuracy(test["Date"], backtest, OUT_DIR / "rolling_accuracy.png")

    # Final model on everything played, for predicting upcoming fixtures.
    final = make_xgb(**xgb_params).fit(played[cols], played["target"].astype(int))
    # Plain XGBoost JSON (keeps feature names); loadable without scikit-learn.
    final.get_booster().save_model(MODEL_DIR / "xgb_final.json")
    # Same trees in a plain format the desktop app evaluates with NumPy (no xgboost needed).
    export_trees(MODEL_DIR / "xgb_final.json", MODEL_DIR / "model_trees.json", played[cols])

    summary = {
        "test_season": TEST_SEASON,
        "xgb_params": xgb_params,
        "backtest": {k: {m: v for m, v in r.items() if m != "correct"} for k, r in backtest.items()},
        "live": None if live_results is None else
                {k: {m: v for m, v in r.items() if m != "correct"} for k, r in live_results.items()},
        "live_matches": int(len(live)),
        "top_features": importance.head(10).round(4).to_dict(),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"\nCharts and metrics saved to {OUT_DIR}, model saved to {MODEL_DIR}")


if __name__ == "__main__":
    main()

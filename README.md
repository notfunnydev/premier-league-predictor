# Premier League Match Outcome Predictor

Predicts whether a Premier League match ends in a **home win, draw or away win**, using
only information available before kickoff. Built with pandas, scikit-learn, XGBoost and matplotlib.

## Results

Trained on 2016-17 to 2024-25, tested on the full **2025-26** season (380 matches), then
retrained and tested on the **2026-27** matches played so far (129 matches at time of writing).

| Approach | 2025-26 accuracy | 2026-27 so far | Log loss (2025-26) |
|---|---|---|---|
| **XGBoost** | **48.7%** | **47.3%** | 1.038 |
| Random Forest | 48.4% | 43.4% | 1.038 |
| Bookmaker odds (Bet365 favourite) | 48.9% | 48.8% | 1.019 |
| Always predict home win | 42.6% | 43.4% | 1.085 |

![Accuracy comparison](outputs/accuracy_comparison.png)

**What this shows**
- The model clearly beats the naive "home team wins" baseline (+6 points on 2025-26).
- It roughly matches the bookmakers on accuracy, though their probabilities are still
  better calibrated (lower log loss). Bookmakers use far more information (injuries,
  line-ups, transfers), so matching them is the realistic ceiling for public match stats.
- **Draws are never predicted.** A draw is rarely the single most likely outcome, so
  every model (bookmakers included) picks a winner. This is the main reason football
  prediction tops out around 50–55%.

![Accuracy through the season](outputs/rolling_accuracy.png)

![Confusion matrix](outputs/confusion_matrix.png)

## Features

Every feature is calculated from the team's **previous** matches only (rolling stats are
shifted by one game, and Elo is recorded before it updates), so no match result leaks
into its own prediction.

| Feature | Description |
|---|---|
| Goals scored / conceded | average over the last 5 league games |
| Shots, shots on target (for and against) | average over the last 5 games |
| Corners | average over the last 5 games |
| Recent form | points per game, last 5 games |
| Longer-term form | points per game, last 19 games |
| Elo rating | margin-weighted Elo with home advantage, regressed 20% toward the mean each summer; promoted teams start at 1400 |
| Rest days | days since the previous league match (capped at 14) |
| Home advantage | built into the home/away split of every feature |
| Differences | home minus away for each stat |

![Feature importance](outputs/feature_importance.png)

The Elo difference carries almost all the signal (permutation importance on the test
season). Tuning picked very shallow trees (depth 1), which suggests the outcome is mostly
"how much stronger is one team", with little extra in feature interactions.

**Possession** was suggested in the original idea but isn't in the free dataset;
shots and shots on target capture similar "who dominated" information.

## How to run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\download.py    # results 2015-16 onward + upcoming fixtures
.\.venv\Scripts\python.exe src\train.py       # evaluate, save charts to outputs/, save model
.\.venv\Scripts\python.exe src\predict.py     # predict upcoming fixtures
.\.venv\Scripts\python.exe src\predict.py "Arsenal v Man City" "Coventry v Liverpool"
```

Example output:

```
Date        Match                                Home   Draw   Away   Pick
2026-12-03  Arsenal v Man City                    49%    24%    27%   Home win
2026-12-03  Coventry v Liverpool                  20%    21%    58%   Away win
```

## Project layout

```
src/download.py   fetch season CSVs and fixtures from football-data.co.uk
src/features.py   load matches, rolling form, Elo, feature table (no leakage)
src/train.py      time-ordered train/test, XGBoost tuning (TimeSeriesSplit), evaluation
src/plots.py      matplotlib charts
src/predict.py    predict upcoming fixtures with the saved model
outputs/          charts and metrics.json
```

## Method notes

- **Chronological split.** Train on past seasons, test on later ones; never a random split,
  which would let the model learn from the future.
- **Tuning** uses `TimeSeriesSplit` on the training seasons only, optimising log loss.
- 2015-16 is a warm-up season: it seeds the rolling stats and Elo but isn't trained on.

## Ideas to extend

- Add expected goals (xG); the 2026-27 data includes it, but earlier seasons don't.
- Predict draws explicitly (class weights or a probability threshold) and measure the trade-off.
- Compare against bookmaker odds in a simple betting backtest.

Data: [football-data.co.uk](https://www.football-data.co.uk/).

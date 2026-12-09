# Premier League Match Outcome Predictor

Predicts whether a Premier League match ends in a **home win, draw or away win**, using
only information available before kickoff. Built with pandas, scikit-learn, XGBoost and matplotlib, with a glass-style desktop app (pywebview, HTML/CSS).

## Download the app

**[Download PremierLeaguePredictor.exe](https://github.com/notfunnydev/premier-league-predictor/releases/latest)** (Windows, about 33 MB, no Python needed).

Pick any two teams to get win/draw/loss probabilities, see predictions for the next fixtures,
check the league table, and press **Update data** to pull in the latest results.

![App: predict a match](assets/app_predict.png)

![App: upcoming fixtures](assets/app_fixtures.png)

![App: track record](assets/app_track_record.png)

> Windows may say "Windows protected your PC" the first time, because the app isn't code-signed.
> Click **More info → Run anyway**. The app uses Microsoft Edge WebView2, which comes with Windows 10 and 11.

### Where the data comes from

| Source | What it gives | How fresh |
|---|---|---|
| [football-data.co.uk](https://www.football-data.co.uk/) | results with shots, corners and odds; fixture list | a day or two after each round |
| [football-data.org](https://www.football-data.org/) (optional, free API key) | scores and fixtures, live scores | minutes after full time |

The app always uses football-data.co.uk. Add a free football-data.org key in **Settings** and
it also pulls results as soon as games finish (score only, until the fuller row arrives) and
shows live scores, refreshing every minute while games are in play. Data refreshes
automatically when the app opens if it's more than 3 hours old.

**Track record:** every time the app updates, it saves its prediction for each upcoming game
(only while that game's result isn't in its data), then marks it right or wrong once the result
comes in, week by week. Judge it over many games: at about 50% accuracy, a 10-game round with 4
or fewer right happens around 4 weeks in 10.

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

Run the desktop app from source, or build the `.exe` yourself (output in `dist/`):

```powershell
.\.venv\Scripts\python.exe src\app.py
.\build_exe.ps1
```

Example command-line output:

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
src/engine.py     fast predictions: model trees evaluated with NumPy + cached team form
src/predictor.py  league table and team summaries (+ the reference XGBoost predictor)
src/predict.py    predict upcoming fixtures from the command line
src/app.py        desktop app backend (pywebview window)
web/              the app's glass UI (HTML, CSS, JavaScript; no frameworks)
src/livefeed.py   football-data.org results, fixtures and live scores
src/tracker.py    prediction log and track record
build_exe.ps1     package the app into one .exe with PyInstaller
assets/           app icon and screenshots
outputs/          charts and metrics.json
```

## Method notes

- **Chronological split.** Train on past seasons, test on later ones; never a random split,
  which would let the model learn from the future.
- **Tuning** uses `TimeSeriesSplit` on the training seasons only, optimising log loss.
- 2015-16 is a warm-up season: it seeds the rolling stats and Elo but isn't trained on.
- **Fast app predictions.** The trained trees are exported to `models/model_trees.json` and
  evaluated with NumPy (matches XGBoost to within 2e-7). Each team's current form and Elo are
  computed once per data load, so a prediction takes about 1 ms instead of rebuilding all
  4,300 matches' features (130 ms), and the app doesn't need to ship XGBoost or SciPy.

## Ideas to extend

- Add expected goals (xG); the 2026-27 data includes it, but earlier seasons don't.
- Predict draws explicitly (class weights or a probability threshold) and measure the trade-off.
- Compare against bookmaker odds in a simple betting backtest.

Data: [football-data.co.uk](https://www.football-data.co.uk/).

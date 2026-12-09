# Builds dist\PremierLeaguePredictor.exe (one file, no Python needed to run it).
# Run train.py first so models\model_trees.json and outputs\metrics.json exist.
# The app evaluates the model's trees with NumPy, so xgboost, scipy and
# scikit-learn are left out of the build; the UI is web\ shown by pywebview.
Set-Location $PSScriptRoot

.\.venv\Scripts\pyinstaller.exe src\app.py `
    --name PremierLeaguePredictor `
    --onefile --windowed --noconfirm --clean `
    --icon assets\icon.ico `
    --paths src `
    --add-data "models\model_trees.json;models" `
    --add-data "outputs\metrics.json;outputs" `
    --add-data "assets\icon.ico;assets" `
    --add-data "web;web" `
    --add-data "data\*.csv;data" `
    --exclude-module xgboost `
    --exclude-module scipy `
    --exclude-module sklearn `
    --exclude-module matplotlib `
    --exclude-module PIL `
    --exclude-module tkinter `
    --exclude-module customtkinter `
    --exclude-module IPython `
    --exclude-module pytest

Get-Item dist\PremierLeaguePredictor.exe | Select-Object Name, @{n = "MB"; e = { [math]::Round($_.Length / 1MB, 1) } }

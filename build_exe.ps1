# Builds dist\PremierLeaguePredictor.exe (one file, no Python needed to run it).
# Run train.py first so models\xgb_final.json and outputs\metrics.json exist.
Set-Location $PSScriptRoot

.\.venv\Scripts\pyinstaller.exe src\app.py `
    --name PremierLeaguePredictor `
    --onefile --windowed --noconfirm --clean `
    --icon assets\icon.ico `
    --paths src `
    --add-data "models\xgb_final.json;models" `
    --add-data "outputs\metrics.json;outputs" `
    --add-data "assets\icon.ico;assets" `
    --add-data "data\*.csv;data" `
    --collect-data customtkinter `
    --collect-all xgboost `
    --exclude-module sklearn `
    --exclude-module matplotlib `
    --exclude-module IPython `
    --exclude-module pytest

Get-Item dist\PremierLeaguePredictor.exe | Select-Object Name, @{n = "MB"; e = { [math]::Round($_.Length / 1MB, 1) } }

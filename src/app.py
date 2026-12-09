"""Premier League Predictor: desktop app.

A native window (pywebview, using the Edge WebView2 engine built into Windows)
shows the glass UI in web/. This file is the backend the page talks to: it loads
data, runs the prediction engine, updates from the internet and keeps the
prediction log.

Run from source:  python src/app.py
Packaged with PyInstaller into a single .exe (see build_exe.ps1).
"""
import ctypes
import json
import math
import os
import shutil
import sys
import threading
import traceback
import webbrowser
from datetime import date, datetime, timedelta
from pathlib import Path

APP_NAME = "Premier League Predictor"
APP_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "PremierLeaguePredictor"


def message_box(text, title=APP_NAME, icon=0x10):
    try:
        ctypes.windll.user32.MessageBoxW(None, text, title, icon)
    except Exception:
        pass


def _report_crash(exc_type, exc, tb):
    """A windowed .exe has no console, so write the error to a log and show it."""
    log = APP_DIR / "error.log"
    try:
        APP_DIR.mkdir(parents=True, exist_ok=True)
        log.write_text("".join(traceback.format_exception(exc_type, exc, tb)), encoding="utf-8")
    except OSError:
        pass
    message_box(f"Something went wrong:\n\n{exc}\n\nDetails were saved to:\n{log}")


sys.excepthook = _report_crash

import pandas as pd  # noqa: E402

import download  # noqa: E402
import livefeed  # noqa: E402
import tracker  # noqa: E402
from engine import Engine  # noqa: E402
from features import load_matches, load_upcoming  # noqa: E402
from predictor import current_teams, league_table, team_snapshot  # noqa: E402

# --- where things live ---------------------------------------------------------------
if getattr(sys, "frozen", False):          # running as the packaged .exe
    RESOURCES = Path(sys._MEIPASS)
else:                                      # running from source
    RESOURCES = Path(__file__).resolve().parent.parent
MODEL_PATH = RESOURCES / "models" / "model_trees.json"
METRICS_PATH = RESOURCES / "outputs" / "metrics.json"
BUNDLED_DATA = RESOURCES / "data"
WEB_DIR = RESOURCES / "web"
USER_DATA = APP_DIR / "data"
SETTINGS_PATH = APP_DIR / "settings.json"
PREDICTION_LOG = APP_DIR / "predictions.csv"
AUTO_UPDATE_AFTER = timedelta(hours=3)   # refresh on startup if data is older than this
LIVE_REFRESH_S = 60                      # live-score refresh while games are in play
UPCOMING_DAYS = pd.Timedelta(days=10)    # how far ahead to list and log fixtures
WEBVIEW2_URL = "https://developer.microsoft.com/microsoft-edge/webview2/"


def load_settings():
    try:
        return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_settings(settings):
    APP_DIR.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.write_text(json.dumps(settings, indent=2), encoding="utf-8")


def ensure_user_data(force=False):
    """Copy the data that shipped with the app into the user's folder: on first run,
    or (force=True) to recover from damaged files."""
    USER_DATA.mkdir(parents=True, exist_ok=True)
    if force:
        for f in list(USER_DATA.glob("api_*.csv")) + list(USER_DATA.glob("*.tmp")):
            f.unlink(missing_ok=True)
    if force or not any(USER_DATA.glob("E0_*.csv")):
        for f in BUNDLED_DATA.glob("*.csv"):
            shutil.copy2(f, USER_DATA / f.name)


def current_season_start(today=None):
    today = today or date.today()
    return today.year if today.month >= 7 else today.year - 1


def clean(value):
    """Make a value safe for JSON (no NaN, no numpy types)."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if hasattr(value, "item"):            # numpy scalar
        value = value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def pick_label(probs, home, away):
    best = max(range(3), key=probs.__getitem__)
    return [f"{home} win", "Draw", f"{away} win"][best], best


# --- backend -------------------------------------------------------------------------------
class Backend:
    """Data, predictions and updates. Thread-safe: the page calls in from pywebview's
    threads while updates run in the background."""

    def __init__(self):
        self.lock = threading.RLock()
        ensure_user_data()
        self.settings = load_settings()
        self.engine = Engine(MODEL_PATH)
        self.note = ""
        self.load_data()

    # -- data --------------------------------------------------------------------------
    def load_data(self):
        """If the saved data is damaged, restore the copy bundled with the app and carry on."""
        with self.lock:
            try:
                self._load_data()
            except Exception:
                ensure_user_data(force=True)
                self.note = "Saved data was damaged and has been restored. Update data to refresh it."
                self._load_data()

    def _load_data(self):
        played = load_matches(USER_DATA)
        played = played[played["FTR"].notna()].reset_index(drop=True)
        today = pd.Timestamp.today().normalize()
        horizon = today + UPCOMING_DAYS
        upcoming = load_upcoming(played, USER_DATA)
        # The live feed lists the whole season; only the next couple of rounds are useful.
        upcoming = upcoming[(upcoming["Date"] >= today) & (upcoming["Date"] < horizon)]
        teams = current_teams(played) + list(upcoming["HomeTeam"]) + list(upcoming["AwayTeam"])
        self.engine.refresh(played, teams)
        preds = self.engine.predict_fixtures(upcoming) if not upcoming.empty else upcoming
        tracker.record(PREDICTION_LOG, preds, played, horizon)
        self.played, self.upcoming = played, preds
        self.table = league_table(played)
        self.teams = current_teams(played)

    def data_is_stale(self):
        try:
            last = datetime.fromisoformat(self.settings["last_update"])
        except (KeyError, ValueError):
            return True
        return datetime.now() - last > AUTO_UPDATE_AFTER

    def live_games(self):
        u = self.upcoming
        return bool("Status" in u and u["Status"].isin(livefeed.LIVE_STATUSES).any())

    def update(self, live_only=False):
        """Download new data (blocking; call from a worker thread). Returns problems found."""
        problems = []
        api_key = self.settings.get("api_key", "")
        with self.lock:
            known = sorted(set(self.played["HomeTeam"]) | set(self.played["AwayTeam"]))
        if not live_only:
            start = current_season_start()
            try:
                # Last season and this one (the new season's file may not exist yet in July).
                for year in (start - 1, start):
                    code = livefeed.season_code(year)
                    try:
                        download.fetch(download.BASE_URL.format(code=code), USER_DATA / f"E0_{code}.csv")
                    except Exception:
                        if year == start - 1:
                            raise
                download.fetch(download.FIXTURES_URL, USER_DATA / "fixtures.csv")
            except download.BadDownload:
                problems.append("football-data.co.uk sent unexpected data, so the previous data was kept.")
            except Exception:
                problems.append("Couldn't reach football-data.co.uk.")
        if api_key:
            try:
                livefeed.update(USER_DATA, api_key, known)
            except livefeed.ApiError as exc:
                problems.append(str(exc))
            except Exception:
                problems.append("Couldn't reach football-data.org.")
        with self.lock:
            self.note = " ".join(problems)
            if not problems and not live_only:
                self.settings["last_update"] = datetime.now().isoformat(timespec="seconds")
                save_settings(self.settings)
            self.load_data()
        return problems

    def save_api_key(self, key):
        with self.lock:
            self.settings["api_key"] = key.strip()
            save_settings(self.settings)

    # -- payloads for the page ------------------------------------------------------------
    def status(self):
        with self.lock:
            return {"results_to": f"{self.played['Date'].max():%d %b %Y}",
                    "live_feed": bool(self.settings.get("api_key")),
                    "note": self.note}

    def bootstrap(self):
        with self.lock:
            top = list(self.table.index[:2])
            return clean({"teams": self.teams, "default": top, "status": self.status(),
                          "has_key": bool(self.settings.get("api_key"))})

    def predict(self, home, away):
        with self.lock:
            if home not in self.teams or away not in self.teams or home == away:
                return None
            p = self.engine.predict_one(home, away)
            probs = [p["home"], p["draw"], p["away"]]
            label, best = pick_label(probs, home, away)
            sides = {}
            for side, team, elo in (("home", home, p["home_elo"]), ("away", away, p["away_elo"])):
                snap = team_snapshot(self.played, team)
                sides[side] = {"name": team, "position": snap.position, "form": snap.form,
                               "gf": snap.goals_for, "ga": snap.goals_against, "elo": elo}
            return clean({"probs": probs, "pick": label, "best": best, **sides})

    def fixtures(self):
        with self.lock:
            out = []
            for r in self.upcoming.itertuples():
                probs = [r.p_home, r.p_draw, r.p_away]
                status = getattr(r, "Status", None)
                live = status in livefeed.LIVE_STATUSES
                score = None
                if live and pd.notna(getattr(r, "LiveHome", None)):
                    score = f"{int(r.LiveHome)}–{int(r.LiveAway)}"
                time_text = getattr(r, "Time", None)
                out.append({"day": f"{r.Date:%A %d %B}", "time": time_text if isinstance(time_text, str) else None,
                            "home": r.HomeTeam, "away": r.AwayTeam, "probs": probs,
                            "pick": pick_label(probs, r.HomeTeam, r.AwayTeam)[0], "live": live, "score": score})
            return clean(out)

    def track_record(self):
        with self.lock:
            log = tracker.settle(PREDICTION_LOG, self.played)
        if log.empty:
            return {"overall": {"right": 0, "total": 0}, "week": None, "waiting": 0, "weeks": []}
        done = log[log["correct"].notna()]
        week = None
        if not done.empty:
            w = done[done["week"] == done["week"].max()]
            week = {"right": int(w["correct"].sum()), "total": len(w), "label": f"{w['week'].iloc[0]:%d %b}"}
        this_monday = pd.Timestamp.today().normalize() - pd.Timedelta(days=pd.Timestamp.today().weekday())
        weeks = []
        for wk, games in sorted(log.groupby("week"), key=lambda g: g[0]):
            settled = games[games["correct"].notna()]
            rows = []
            for g in games.sort_values("Date").itertuples():
                probs = {"H": g.p_home, "D": g.p_draw, "A": g.p_away}
                rows.append({
                    "day": f"{g.Date:%a %d %b}", "home": g.HomeTeam, "away": g.AwayTeam,
                    "score": f"{int(g.FTHG)}–{int(g.FTAG)}" if pd.notna(g.result) else None,
                    "pick": tracker.pick_label(g.pick, g.HomeTeam, g.AwayTeam), "p": probs[g.pick],
                    "status": "waiting" if pd.isna(g.correct) else ("right" if g.correct else "wrong"),
                })
            weeks.append({"label": f"Week of {wk:%d %b %Y}", "future": bool(wk > this_monday),
                          "right": int(settled["correct"].sum()), "total": len(settled), "games": rows})
        past = [w for w in weeks if not w["future"]][::-1]
        future = [w for w in weeks if w["future"]]
        return clean({"overall": {"right": int(done["correct"].sum()), "total": len(done)},
                      "week": week, "waiting": int(log["correct"].isna().sum()), "weeks": past + future})

    def table_rows(self):
        with self.lock:
            return clean([{"pos": i, "team": t, "played": r.P, "gd": r.GD, "pts": r.Pts,
                           "gf": r.GF, "ga": r.GA}
                          for i, (t, r) in enumerate(self.table.iterrows(), start=1)])

    def accuracy(self):
        try:
            m = json.loads(METRICS_PATH.read_text())
        except (OSError, ValueError):
            return None
        names = (("XGBoost", "This model"), ("Bookmaker odds", "Bookmakers' favourite"),
                 ("Always home win", "Always pick the home team"))
        sections = [{"title": "2025-26 season", "games": 380, "res": m["backtest"]}]
        if m.get("live"):
            sections.append({"title": "2026-27 so far", "games": m["live_matches"], "res": m["live"]})
        return clean([{"title": s["title"], "games": s["games"],
                       "tiles": [{"label": label, "value": s["res"][key]["accuracy"], "ours": key == "XGBoost"}
                                 for key, label in names]} for s in sections])


# --- API exposed to the page --------------------------------------------------------------
class Api:
    """Methods the page calls as window.pywebview.api.<name>(). Private attributes
    (leading underscore) are not exposed to JavaScript."""

    def __init__(self):
        self._backend = None
        self._ready = threading.Event()
        self._error = None
        self._window = None
        self._updating = False
        self._live_timer = None
        self._maximized = False

    # startup
    def _start_backend(self):
        try:
            self._backend = Backend()
        except Exception as exc:          # shown by the page and logged
            self._error = str(exc)
            _report_crash(type(exc), exc, exc.__traceback__)
        self._ready.set()
        if self._backend and self._backend.data_is_stale():
            self.update_data()

    def _b(self):
        self._ready.wait()
        if self._backend is None:
            raise RuntimeError(self._error or "The app couldn't start.")
        return self._backend

    def bootstrap(self):
        return self._b().bootstrap()

    def predict(self, home, away):
        return self._b().predict(home, away)

    def fixtures(self):
        return self._b().fixtures()

    def track_record(self):
        return self._b().track_record()

    def table(self):
        return self._b().table_rows()

    def accuracy(self):
        return self._b().accuracy()

    def status(self):
        s = self._b().status()
        s["updating"] = self._updating
        return s

    # updates
    def update_data(self, live_only=False):
        if self._updating:
            return False
        self._updating = True
        self._push("app.onUpdating", {"live_only": live_only})

        def work():
            try:
                problems = self._b().update(live_only)
            except Exception as exc:
                problems = [f"Update failed: {exc}"]
            finally:
                self._updating = False
            self._push("app.onUpdated", {"problems": problems, "status": self.status(), "live_only": live_only})
            self._schedule_live_refresh()

        threading.Thread(target=work, daemon=True).start()
        return True

    def _schedule_live_refresh(self):
        if self._live_timer:
            self._live_timer.cancel()
            self._live_timer = None
        b = self._backend
        if b and b.settings.get("api_key") and b.live_games():
            self._live_timer = threading.Timer(LIVE_REFRESH_S, lambda: self.update_data(live_only=True))
            self._live_timer.daemon = True
            self._live_timer.start()

    def save_api_key(self, key):
        self._b().save_api_key(key or "")
        self.update_data()
        return True

    def has_api_key(self):
        return bool(self._b().settings.get("api_key"))

    def open_signup(self):
        webbrowser.open(livefeed.SIGNUP_URL)

    # window controls (frameless window)
    def window_minimize(self):
        self._window.minimize()

    def window_toggle_maximize(self):
        if self._maximized:
            self._window.restore()
        else:
            self._window.maximize()
        self._maximized = not self._maximized
        return self._maximized

    def window_close(self):
        self._window.destroy()

    def _push(self, fn, payload):
        if self._window:
            try:
                self._window.evaluate_js(f"{fn}({json.dumps(clean(payload))})")
            except Exception:
                pass


def main():
    import webview

    api = Api()
    threading.Thread(target=api._start_backend, daemon=True).start()
    window = webview.create_window(
        APP_NAME, url=str(WEB_DIR / "index.html"), js_api=api,
        width=1180, height=760, min_size=(1000, 660),
        frameless=True, easy_drag=False, shadow=True, background_color="#0b0d12",
    )
    api._window = window
    try:
        webview.start(gui="edgechromium", icon=str(RESOURCES / "assets" / "icon.ico"))
    except Exception as exc:
        message_box("This app needs Microsoft Edge WebView2, which is part of Windows 10 and 11 "
                    f"but seems to be missing.\n\nInstall it from:\n{WEBVIEW2_URL}\n\n({exc})")


if __name__ == "__main__":
    main()

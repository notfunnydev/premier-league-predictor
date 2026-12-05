"""Premier League Predictor: desktop app.

Run from source:  python src/app.py
Packaged with PyInstaller into a single .exe (see build_exe.ps1).
"""
import json
import os
import queue
import shutil
import sys
import threading
import tkinter as tk
import traceback
from datetime import date
from pathlib import Path

APP_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "PremierLeaguePredictor"


def _report_crash(exc_type, exc, tb):
    """A windowed .exe has no console, so write the error to a log and show it."""
    text = "".join(traceback.format_exception(exc_type, exc, tb))
    log = APP_DIR / "error.log"
    try:
        APP_DIR.mkdir(parents=True, exist_ok=True)
        log.write_text(text, encoding="utf-8")
    except OSError:
        pass
    try:
        from tkinter import messagebox
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Premier League Predictor",
                             f"Something went wrong:\n\n{exc}\n\nDetails were saved to:\n{log}")
        root.destroy()
    except Exception:
        pass


sys.excepthook = _report_crash

import customtkinter as ctk  # noqa: E402
import pandas as pd  # noqa: E402

import download
from features import load_matches, load_upcoming
from predictor import Predictor, current_teams, league_table, team_snapshot

APP_NAME = "Premier League Predictor"

# --- where things live -------------------------------------------------------
if getattr(sys, "frozen", False):          # running as the packaged .exe
    RESOURCES = Path(sys._MEIPASS)
else:                                      # running from source
    RESOURCES = Path(__file__).resolve().parent.parent
MODEL_PATH = RESOURCES / "models" / "xgb_final.json"
METRICS_PATH = RESOURCES / "outputs" / "metrics.json"
BUNDLED_DATA = RESOURCES / "data"
USER_DATA = APP_DIR / "data"

# --- look --------------------------------------------------------------------
BG = "#121417"
SIDEBAR = "#181b20"
CARD = "#1f2329"
CARD_2 = "#272c33"
INK = "#efefef"
INK_2 = "#9c9c9c"
LINE = "#30353d"
HOME = "#338ced"    # blue
AWAY = "#e76624"    # orange
DRAW = "#6b7280"    # neutral grey
WIN, LOSS = "#0aac23", "#dc3c3d"
FONT = "Segoe UI"


def font(size=13, weight="normal"):
    return ctk.CTkFont(family=FONT, size=size, weight=weight)


def ordinal(n):
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def ensure_user_data():
    """First run: copy the data that shipped with the app into the user's folder."""
    USER_DATA.mkdir(parents=True, exist_ok=True)
    if not any(USER_DATA.glob("E0_*.csv")):
        for f in BUNDLED_DATA.glob("*.csv"):
            shutil.copy2(f, USER_DATA / f.name)


def current_season_start(today=None):
    today = today or date.today()
    return today.year if today.month >= 7 else today.year - 1


# --- reusable widgets ----------------------------------------------------------
class ProbabilityBar(tk.Canvas):
    """Home / draw / away split as one horizontal bar with small gaps between parts."""

    def __init__(self, master, height=18, bg=CARD):
        super().__init__(master, height=height, bg=bg, highlightthickness=0, bd=0)
        self.probs = (1 / 3, 1 / 3, 1 / 3)
        self.bind("<Configure>", lambda e: self._draw())

    def set(self, p_home, p_draw, p_away):
        self.probs = (p_home, p_draw, p_away)
        self._draw()

    def _draw(self):
        self.delete("all")
        w, h, gap = self.winfo_width(), int(self["height"]), 3
        if w < 10:
            return
        x = 0
        usable = w - 2 * gap
        for p, color in zip(self.probs, (HOME, DRAW, AWAY)):
            seg = max(usable * p, 2)
            self.create_rectangle(x, 0, x + seg, h, fill=color, width=0)
            x += seg + gap


class FormChips(ctk.CTkFrame):
    """Last five results as lettered chips (letter + colour, never colour alone)."""

    def __init__(self, master, results):
        super().__init__(master, fg_color="transparent")
        colors = {"W": WIN, "D": DRAW, "L": LOSS}
        for r in results:
            ctk.CTkLabel(self, text=r, width=26, height=26, corner_radius=6,
                         fg_color=colors[r], text_color="#ffffff",
                         font=font(12, "bold")).pack(side="left", padx=(0, 4))
        if not results:
            ctk.CTkLabel(self, text="No games yet", text_color=INK_2, font=font(12)).pack()


def card(master, **kw):
    return ctk.CTkFrame(master, fg_color=CARD, corner_radius=12, **kw)


def page_header(master, title, subtitle):
    ctk.CTkLabel(master, text=title, font=font(24, "bold"), text_color=INK,
                 anchor="w").pack(fill="x", padx=28, pady=(26, 0))
    ctk.CTkLabel(master, text=subtitle, font=font(13), text_color=INK_2,
                 anchor="w").pack(fill="x", padx=28, pady=(2, 16))


# --- pages ---------------------------------------------------------------------
class PredictPage(ctk.CTkFrame):
    def __init__(self, master, app):
        super().__init__(master, fg_color=BG)
        self.app = app
        page_header(self, "Predict a match", "Pick two teams to see the model's prediction.")

        picker = card(self)
        picker.pack(fill="x", padx=28)
        inner = ctk.CTkFrame(picker, fg_color="transparent")
        inner.pack(padx=20, pady=16, fill="x")
        self.home_var, self.away_var = tk.StringVar(), tk.StringVar()
        self.home_menu = self._menu(inner, self.home_var, "Home team")
        ctk.CTkLabel(inner, text="v", font=font(16, "bold"), text_color=INK_2).pack(side="left", padx=14, pady=(18, 0))
        self.away_menu = self._menu(inner, self.away_var, "Away team")
        ctk.CTkButton(inner, text="Swap", width=70, height=34, fg_color=CARD_2,
                      hover_color=LINE, font=font(13), command=self.swap).pack(side="left", padx=(16, 0), pady=(18, 0))

        self.result = card(self)
        self.result.pack(fill="x", padx=28, pady=14)
        self.headline = ctk.CTkLabel(self.result, text="", font=font(22, "bold"), text_color=INK, anchor="w")
        self.headline.pack(fill="x", padx=20, pady=(18, 0))
        self.subline = ctk.CTkLabel(self.result, text="", font=font(13), text_color=INK_2, anchor="w")
        self.subline.pack(fill="x", padx=20)
        self.bar = ProbabilityBar(self.result, height=20)
        self.bar.pack(fill="x", padx=20, pady=(14, 8))
        legend = ctk.CTkFrame(self.result, fg_color="transparent")
        legend.pack(fill="x", padx=20, pady=(0, 18))
        legend.grid_columnconfigure((0, 1, 2), weight=1)
        self.legend_labels = []
        for i, (color, anchor) in enumerate(((HOME, "w"), (DRAW, ""), (AWAY, "e"))):
            cell = ctk.CTkFrame(legend, fg_color="transparent")
            cell.grid(row=0, column=i, sticky=anchor)
            ctk.CTkLabel(cell, text="", width=10, height=10, corner_radius=3,
                         fg_color=color).pack(side="left", padx=(0, 6))
            lbl = ctk.CTkLabel(cell, text="", font=font(13), text_color=INK)
            lbl.pack(side="left")
            self.legend_labels.append(lbl)

        self.teams_row = ctk.CTkFrame(self, fg_color="transparent")
        self.teams_row.pack(fill="x", padx=28)
        self.teams_row.grid_columnconfigure((0, 1), weight=1, uniform="t")

        ctk.CTkLabel(self, text="The model picks the single most likely result. Draws are rarely the most "
                                "likely outcome, so it almost never predicts one.",
                     font=font(12), text_color=INK_2, anchor="w", justify="left",
                     wraplength=640).pack(fill="x", padx=28, pady=(14, 0))

    def _menu(self, parent, var, label):
        col = ctk.CTkFrame(parent, fg_color="transparent")
        col.pack(side="left")
        ctk.CTkLabel(col, text=label, font=font(12), text_color=INK_2, anchor="w").pack(fill="x")
        menu = ctk.CTkOptionMenu(col, variable=var, width=210, height=34, font=font(14),
                                 dropdown_font=font(13), fg_color=CARD_2, button_color=CARD_2,
                                 button_hover_color=LINE, dynamic_resizing=False,
                                 command=lambda _: self.update_prediction())
        menu.pack()
        return menu

    def swap(self):
        h, a = self.home_var.get(), self.away_var.get()
        self.home_var.set(a)
        self.away_var.set(h)
        self.update_prediction()

    def refresh(self):
        teams = current_teams(self.app.played)
        self.home_menu.configure(values=teams)
        self.away_menu.configure(values=teams)
        if self.home_var.get() not in teams:
            table = league_table(self.app.played).index
            self.home_var.set(table[0])
            self.away_var.set(table[1])
        self.update_prediction()

    def update_prediction(self):
        home, away = self.home_var.get(), self.away_var.get()
        if home == away:
            self.headline.configure(text="Pick two different teams")
            self.subline.configure(text="")
            return
        fixture = pd.DataFrame([{"Date": pd.Timestamp.today().normalize(), "HomeTeam": home,
                                 "AwayTeam": away, "Season": self.app.played["Season"].iloc[-1]}])
        row = self.app.predictor.predict(self.app.played, fixture).iloc[0]
        probs = [row.p_home, row.p_draw, row.p_away]
        best = max(range(3), key=probs.__getitem__)
        self.headline.configure(text=[f"{home} win", "Draw", f"{away} win"][best])
        self.subline.configure(text=f"{probs[best]:.0%} chance, the most likely of the three results")
        self.bar.set(*probs)
        for lbl, name, p in zip(self.legend_labels, (home, "Draw", away), probs):
            lbl.configure(text=f"{name}  {p:.0%}")

        for w in self.teams_row.winfo_children():
            w.destroy()
        for col, (team, elo, color, side) in enumerate(((home, row.home_elo, HOME, "Home"),
                                                         (away, row.away_elo, AWAY, "Away"))):
            self._team_card(col, team_snapshot(self.app.played, team), elo, color, side)

    def _team_card(self, col, snap, elo, color, side):
        c = card(self.teams_row)
        c.grid(row=0, column=col, sticky="nsew", padx=(0, 7) if col == 0 else (7, 0))
        top = ctk.CTkFrame(c, fg_color="transparent")
        top.pack(fill="x", padx=18, pady=(16, 0))
        ctk.CTkLabel(top, text="", width=10, height=10, corner_radius=3, fg_color=color).pack(side="left", padx=(0, 8))
        ctk.CTkLabel(top, text=snap.name, font=font(17, "bold"), text_color=INK).pack(side="left")
        ctk.CTkLabel(top, text=side, font=font(12), text_color=INK_2).pack(side="right")
        pos = f"{ordinal(snap.position)} in the table" if snap.position else "Not ranked yet"
        ctk.CTkLabel(c, text=pos, font=font(13), text_color=INK_2, anchor="w").pack(fill="x", padx=18)
        ctk.CTkLabel(c, text="Last 5 games", font=font(12), text_color=INK_2, anchor="w").pack(fill="x", padx=18, pady=(12, 4))
        FormChips(c, snap.form).pack(anchor="w", padx=18)
        stats = ctk.CTkFrame(c, fg_color="transparent")
        stats.pack(fill="x", padx=18, pady=(14, 16))
        for label, value in (("Scored per game", f"{snap.goals_for:.1f}"),
                             ("Conceded per game", f"{snap.goals_against:.1f}"),
                             ("Elo rating", f"{elo:.0f}")):
            cell = ctk.CTkFrame(stats, fg_color="transparent")
            cell.pack(side="left", expand=True, anchor="w")
            ctk.CTkLabel(cell, text=value, font=font(18, "bold"), text_color=INK, anchor="w").pack(fill="x")
            ctk.CTkLabel(cell, text=label, font=font(11), text_color=INK_2, anchor="w").pack(fill="x")


class FixturesPage(ctk.CTkFrame):
    def __init__(self, master, app):
        super().__init__(master, fg_color=BG)
        self.app = app
        page_header(self, "Upcoming fixtures",
                    "Predictions for the next scheduled games. Press Update data for the latest list.")
        self.list = ctk.CTkScrollableFrame(self, fg_color=BG)
        self.list.pack(fill="both", expand=True, padx=18, pady=(0, 18))

    def refresh(self):
        for w in self.list.winfo_children():
            w.destroy()
        upcoming = load_upcoming(self.app.played, USER_DATA)
        upcoming = upcoming[upcoming["Date"] >= pd.Timestamp.today().normalize()]
        if upcoming.empty:
            ctk.CTkLabel(self.list, text="No upcoming fixtures are listed yet.\n"
                                         "Fixtures appear a few days before each round. Press Update data to check.",
                         font=font(14), text_color=INK_2, justify="left").pack(anchor="w", padx=10, pady=20)
            return
        preds = self.app.predictor.predict(self.app.played, upcoming)
        for row in preds.itertuples():
            self._row(row)

    def _row(self, row):
        c = card(self.list)
        c.pack(fill="x", padx=10, pady=5)
        c.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(c, text=f"{row.Date:%a %d %b}", font=font(12), text_color=INK_2,
                     width=90, anchor="w").grid(row=0, column=0, rowspan=2, padx=(16, 8), pady=14)
        ctk.CTkLabel(c, text=f"{row.HomeTeam}  v  {row.AwayTeam}", font=font(15, "bold"),
                     text_color=INK, anchor="w").grid(row=0, column=1, sticky="w", pady=(12, 0))
        probs = [row.p_home, row.p_draw, row.p_away]
        nums = f"{row.HomeTeam} {probs[0]:.0%}   ·   Draw {probs[1]:.0%}   ·   {row.AwayTeam} {probs[2]:.0%}"
        ctk.CTkLabel(c, text=nums, font=font(12), text_color=INK_2, anchor="w").grid(row=1, column=1, sticky="w", pady=(0, 12))
        bar = ProbabilityBar(c, height=10)
        bar.grid(row=0, column=2, rowspan=2, sticky="ew", padx=12)
        bar.configure(width=180)
        bar.set(*probs)
        best = max(range(3), key=probs.__getitem__)
        pick = [f"{row.HomeTeam} win", "Draw", f"{row.AwayTeam} win"][best]
        ctk.CTkLabel(c, text=pick, font=font(13, "bold"), text_color=INK, width=150,
                     anchor="e").grid(row=0, column=3, rowspan=2, padx=(0, 18))


class TablePage(ctk.CTkFrame):
    COLS = (("#", 36, "w"), ("Team", 220, "w"), ("Played", 70, "e"), ("Goal diff", 90, "e"), ("Points", 70, "e"))

    def __init__(self, master, app):
        super().__init__(master, fg_color=BG)
        self.app = app
        page_header(self, "League table", "This season so far, from the downloaded results.")
        self.body = ctk.CTkScrollableFrame(self, fg_color=CARD, corner_radius=12)
        self.body.pack(fill="both", expand=True, padx=28, pady=(0, 24))

    def refresh(self):
        for w in self.body.winfo_children():
            w.destroy()
        for j, (name, width, anchor) in enumerate(self.COLS):
            ctk.CTkLabel(self.body, text=name, width=width, anchor=anchor, font=font(12),
                         text_color=INK_2).grid(row=0, column=j, padx=8, pady=(8, 6))
        table = league_table(self.app.played)
        for i, (team, r) in enumerate(table.iterrows(), start=1):
            gd = f"+{r.GD}" if r.GD > 0 else str(r.GD)
            for j, (value, (_, width, anchor)) in enumerate(zip((i, team, r.P, gd, r.Pts), self.COLS)):
                ctk.CTkLabel(self.body, text=str(value), width=width, anchor=anchor,
                             font=font(14, "bold" if j == 4 else "normal"),
                             text_color=INK).grid(row=i, column=j, padx=8, pady=3)


class AccuracyPage(ctk.CTkFrame):
    def __init__(self, master, app):
        super().__init__(master, fg_color=BG)
        page_header(self, "How accurate is it?",
                    "Tested on games the model never saw during training.")
        try:
            metrics = json.loads(METRICS_PATH.read_text())
        except (OSError, ValueError):
            ctk.CTkLabel(self, text="Accuracy results not found.", text_color=INK_2).pack(padx=28, anchor="w")
            return
        sections = [("2025-26 season (380 games)", metrics["backtest"])]
        if metrics.get("live"):
            sections.append((f"2026-27 so far ({metrics['live_matches']} games)", metrics["live"]))
        for title, res in sections:
            ctk.CTkLabel(self, text=title, font=font(15, "bold"), text_color=INK,
                         anchor="w").pack(fill="x", padx=28, pady=(8, 6))
            row = ctk.CTkFrame(self, fg_color="transparent")
            row.pack(fill="x", padx=28, pady=(0, 10))
            row.grid_columnconfigure((0, 1, 2), weight=1, uniform="s")
            for j, (name, label) in enumerate((("XGBoost", "This model"),
                                               ("Bookmaker odds", "Bookmakers' favourite"),
                                               ("Always home win", "Always pick the home team"))):
                tile = card(row)
                tile.grid(row=0, column=j, sticky="nsew", padx=(0 if j == 0 else 6, 0 if j == 2 else 6))
                ctk.CTkLabel(tile, text=f"{res[name]['accuracy']:.1%}", font=font(30, "bold"),
                             text_color=HOME if j == 0 else INK, anchor="w").pack(fill="x", padx=18, pady=(16, 0))
                ctk.CTkLabel(tile, text=label, font=font(13), text_color=INK_2,
                             anchor="w").pack(fill="x", padx=18, pady=(0, 16))
        ctk.CTkLabel(self, text=(
            "Percent of matches where the predicted result was right. Football is hard to predict: "
            "bookmakers, who know about injuries and line-ups, get about half right. The model gets close "
            "to them using only past results, shots and an Elo strength rating."),
            font=font(13), text_color=INK_2, anchor="w", justify="left",
            wraplength=640).pack(fill="x", padx=28, pady=(6, 0))


# --- main window -----------------------------------------------------------------
class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        ctk.set_appearance_mode("dark")
        self.title(APP_NAME)
        self.geometry("1060x700")
        self.minsize(960, 640)
        self.configure(fg_color=BG)
        icon = RESOURCES / "assets" / "icon.ico"
        if icon.exists():
            self.iconbitmap(str(icon))

        ensure_user_data()
        self.predictor = Predictor(MODEL_PATH)
        self.jobs = queue.Queue()
        self.load_data()

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._build_sidebar()
        self.container = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        self.container.grid(row=0, column=1, sticky="nsew")
        self.pages = {
            "Predict a match": PredictPage(self.container, self),
            "Upcoming fixtures": FixturesPage(self.container, self),
            "League table": TablePage(self.container, self),
            "Model accuracy": AccuracyPage(self.container, self),
        }
        self.show("Predict a match")
        self.after(150, self._poll_jobs)

    def load_data(self):
        played = load_matches(USER_DATA)
        self.played = played[played["FTR"].notna()].reset_index(drop=True)

    def _build_sidebar(self):
        side = ctk.CTkFrame(self, fg_color=SIDEBAR, corner_radius=0, width=230)
        side.grid(row=0, column=0, sticky="nsw")
        side.grid_propagate(False)
        ctk.CTkLabel(side, text="Match Predictor", font=font(19, "bold"), text_color=INK,
                     anchor="w").pack(fill="x", padx=22, pady=(26, 0))
        ctk.CTkLabel(side, text="Premier League · XGBoost", font=font(12), text_color=INK_2,
                     anchor="w").pack(fill="x", padx=22, pady=(0, 22))
        self.nav = {}
        for name in ("Predict a match", "Upcoming fixtures", "League table", "Model accuracy"):
            b = ctk.CTkButton(side, text=name, anchor="w", height=38, corner_radius=8,
                              font=font(14), fg_color="transparent", text_color=INK,
                              hover_color=CARD_2, command=lambda n=name: self.show(n))
            b.pack(fill="x", padx=12, pady=2)
            self.nav[name] = b

        bottom = ctk.CTkFrame(side, fg_color="transparent")
        bottom.pack(side="bottom", fill="x", padx=16, pady=20)
        self.status = ctk.CTkLabel(bottom, text="", font=font(12), text_color=INK_2,
                                   anchor="w", justify="left", wraplength=190)
        self.status.pack(fill="x", pady=(0, 8))
        self.update_btn = ctk.CTkButton(bottom, text="Update data", height=36, corner_radius=8,
                                        font=font(14, "bold"), fg_color=HOME,
                                        hover_color="#2370cd", command=self.update_data)
        self.update_btn.pack(fill="x")
        self._set_status()

    def _set_status(self, text=None):
        last = self.played["Date"].max()
        self.status.configure(text=text or f"Results up to {last:%d %b %Y}")

    def show(self, name):
        for n, page in self.pages.items():
            page.pack_forget()
            self.nav[n].configure(fg_color=CARD_2 if n == name else "transparent")
        page = self.pages[name]
        if hasattr(page, "refresh"):
            page.refresh()
        page.pack(in_=self.container, fill="both", expand=True)
        self.current = name

    def update_data(self):
        self.update_btn.configure(state="disabled", text="Updating…")
        self._set_status("Downloading the latest results…")

        def work():
            try:
                # Refresh last season and this one (the new season's file may not exist yet in July).
                start = current_season_start()
                for year in (start - 1, start):
                    code = f"{year % 100:02d}{(year + 1) % 100:02d}"
                    try:
                        download.fetch(download.BASE_URL.format(code=code), USER_DATA / f"E0_{code}.csv")
                    except Exception:
                        if year == start - 1:
                            raise
                download.fetch(download.FIXTURES_URL, USER_DATA / "fixtures.csv")
                self.jobs.put(("ok", None))
            except Exception as exc:
                self.jobs.put(("error", exc))

        threading.Thread(target=work, daemon=True).start()

    def _poll_jobs(self):
        try:
            status, err = self.jobs.get_nowait()
        except queue.Empty:
            pass
        else:
            self.update_btn.configure(state="normal", text="Update data")
            if status == "ok":
                self.load_data()
                self._set_status()
                self.show(self.current)
            else:
                self._set_status("Couldn't download. Check your internet connection and try again.")
        self.after(150, self._poll_jobs)


if __name__ == "__main__":
    App().mainloop()

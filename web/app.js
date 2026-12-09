// Premier League Predictor: page logic. Talks to the Python backend through
// window.pywebview.api (every call returns a promise).
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (p) => `${Math.round(p * 100)}%`;
let api = null;

// ---- team badges: short code + a colour in the club's palette -------------------------
const CLUBS = {
  "Arsenal": ["ARS", "#e2242b"], "Aston Villa": ["AVL", "#8a2d4f"], "Bournemouth": ["BOU", "#d71f26"],
  "Brentford": ["BRE", "#e3262f"], "Brighton": ["BHA", "#1e5bc6"], "Burnley": ["BUR", "#7c2a49"],
  "Chelsea": ["CHE", "#1f4bb6"], "Coventry": ["COV", "#38a8e0"], "Crystal Palace": ["CRY", "#2457b5"],
  "Everton": ["EVE", "#2346a4"], "Fulham": ["FUL", "#5d6470"], "Hull": ["HUL", "#f19a1c"],
  "Ipswich": ["IPS", "#2a5fc0"], "Leeds": ["LEE", "#d8b21e"], "Leicester": ["LEI", "#2353b8"],
  "Liverpool": ["LIV", "#cf1f2e"], "Luton": ["LUT", "#f07a1c"], "Man City": ["MCI", "#58a6e3"],
  "Man United": ["MUN", "#d4202a"], "Newcastle": ["NEW", "#4a4f58"], "Norwich": ["NOR", "#2a9a45"],
  "Nott'm Forest": ["NFO", "#d0202c"], "Sheffield United": ["SHU", "#d9252d"], "Southampton": ["SOU", "#d71f2b"],
  "Sunderland": ["SUN", "#d8232f"], "Tottenham": ["TOT", "#2c3e75"], "Watford": ["WAT", "#e0b81e"],
  "West Brom": ["WBA", "#233f80"], "West Ham": ["WHU", "#7c2c45"], "Wolves": ["WOL", "#e39b1b"],
};
function crest(team) {
  const [code, colour] = CLUBS[team] || [team.slice(0, 3).toUpperCase(), "#5b6475"];
  return `<span class="crest" style="--c:${colour}">${esc(code)}</span>`;
}

// ---- pages ----------------------------------------------------------------------------
const loaded = {};          // page -> true once rendered for the current data
function show(page) {
  $$(".nav").forEach((b) => b.classList.toggle("active", b.dataset.page === page));
  $$(".page").forEach((p) => p.classList.toggle("active", p.id === `page-${page}`));
  if (!loaded[page]) { loaded[page] = true; RENDER[page]?.(); }
}
function invalidate() {
  for (const k of Object.keys(loaded)) delete loaded[k];
  const active = $(".nav.active").dataset.page;
  loaded[active] = true;
  RENDER[active]?.();
}

// ---- predict --------------------------------------------------------------------------
const state = { teams: [], home: null, away: null, seq: 0 };

function renderPicker(side) {
  const el = $(`#pick-${side}`);
  const team = state[side];
  el.innerHTML = `<button class="pick-btn glass" aria-haspopup="listbox">${crest(team)}
      <div><div class="side">${side === "home" ? "Home" : "Away"}</div><div class="name">${esc(team)}</div></div>
      <svg class="chev" viewBox="0 0 24 24"><path d="M7 10l5 5 5-5"/></svg></button>`;
  $(".pick-btn", el).onclick = (e) => { e.stopPropagation(); openPop(side); };
}

function openPop(side) {
  closePop();
  const el = $(`#pick-${side}`);
  const other = state[side === "home" ? "away" : "home"];
  const pop = document.createElement("div");
  pop.className = "pop";
  pop.innerHTML = `<input placeholder="Find a team" aria-label="Find a team"><div class="list" role="listbox"></div>`;
  el.appendChild(pop);
  const input = $("input", pop), list = $(".list", pop);
  let hl = 0;
  const draw = () => {
    const q = input.value.trim().toLowerCase();
    const teams = state.teams.filter((t) => t.toLowerCase().includes(q));
    hl = Math.min(hl, Math.max(teams.length - 1, 0));
    list.innerHTML = teams.map((t, i) =>
      `<button class="opt${t === state[side] ? " cur" : ""}${i === hl ? " hl" : ""}" data-t="${esc(t)}" ${t === other ? "disabled" : ""}>${crest(t)}${esc(t)}</button>`
    ).join("") || `<div class="empty">No team matches “${esc(input.value)}”</div>`;
  };
  const choose = (t) => { if (t && t !== other) { state[side] = t; renderPicker(side); predict(); } closePop(); };
  list.onclick = (e) => { const b = e.target.closest(".opt"); if (b && !b.disabled) choose(b.dataset.t); };
  input.oninput = () => { hl = 0; draw(); };
  input.onkeydown = (e) => {
    const opts = $$(".opt", list);
    if (e.key === "ArrowDown") { hl = Math.min(hl + 1, opts.length - 1); draw(); e.preventDefault(); }
    else if (e.key === "ArrowUp") { hl = Math.max(hl - 1, 0); draw(); e.preventDefault(); }
    else if (e.key === "Enter") choose(opts[hl]?.dataset.t);
    else if (e.key === "Escape") closePop();
  };
  pop.onclick = (e) => e.stopPropagation();
  draw();
  input.focus();
  $(".opt.cur", list)?.scrollIntoView({ block: "center" });
}
function closePop() { $$(".pop").forEach((p) => p.remove()); }
document.addEventListener("click", closePop);

async function predict() {
  const seq = ++state.seq;
  const r = await api.predict(state.home, state.away);
  if (seq !== state.seq || !r) return;            // a newer request already went out
  const [ph, pd, pa] = r.probs;
  const verdictName = ["home", "draw", "away"][r.best];
  $("#verdict").textContent = r.best === 1 ? "A draw" : `${r.pick}`;
  const margin = r.probs[r.best] - [...r.probs].sort((a, b) => b - a)[1];
  const confidence = margin > 0.25 ? "Clear favourite" : margin > 0.1 ? "Favourite" : "Close call";
  $("#verdict-sub").textContent = `${confidence}, ${pct(r.probs[r.best])} likely`;
  const segs = { home: ph, draw: pd, away: pa };
  for (const [k, p] of Object.entries(segs)) {
    const seg = $(`#seg-${k}`);
    seg.style.flexGrow = Math.max(p, 0.001);
    seg.classList.toggle("dim", k !== verdictName);
    $("span", seg).textContent = pct(p);
    $(`#pc-${k}`).textContent = pct(p);
  }
  $("#lg-home").textContent = `${r.home.name} win`;
  $("#lg-away").textContent = `${r.away.name} win`;
  teamCard("home", r.home);
  teamCard("away", r.away);
}

function teamCard(side, t) {
  const fmt = (v) => (v == null ? "–" : v.toFixed(1));
  const ord = (n) => {
    if (n == null) return "–";
    const teen = n % 100 >= 11 && n % 100 <= 13;
    return `${n}<small>${teen ? "th" : { 1: "st", 2: "nd", 3: "rd" }[n % 10] || "th"}</small>`;
  };
  $(`#card-${side}`).innerHTML = `
    <div class="team-head">${crest(t.name)}<div><b>${esc(t.name)}</b><span>${side === "home" ? "At home" : "Away"}</span></div>
      <div class="pos" title="League position">${ord(t.position)}</div></div>
    <div class="stats">
      <div class="stat" title="Average over the last 5 games"><span>Scored</span><b>${fmt(t.gf)}</b><small>a game</small></div>
      <div class="stat" title="Average over the last 5 games"><span>Conceded</span><b>${fmt(t.ga)}</b><small>a game</small></div>
      <div class="stat" title="Team strength rating, 1500 is average"><span>Elo rating</span><b>${Math.round(t.elo)}</b></div>
    </div>
    <div class="form"><span>Last 5</span>${t.form.map((f) => `<i class="res ${f}" title="${{ W: "Win", D: "Draw", L: "Loss" }[f]}">${f}</i>`).join("") || "–"}</div>`;
}

$("#swap").onclick = () => { [state.home, state.away] = [state.away, state.home]; renderPicker("home"); renderPicker("away"); predict(); };

// ---- fixtures -------------------------------------------------------------------------
async function renderFixtures() {
  const fx = await api.fixtures();
  const el = $("#fixtures");
  if (!fx.length) { el.innerHTML = `<p class="empty">No Premier League games in the next 10 days.</p>`; return; }
  const days = {};
  fx.forEach((f) => (days[f.day] ||= []).push(f));
  el.innerHTML = Object.entries(days).map(([day, games]) => `
    <div class="day">${esc(day)}</div>
    <div class="rows glass">${games.map((f) => `
      <div class="row">
        <div class="when">${f.live ? `<span class="live">LIVE</span>` : esc(f.time || "")}</div>
        <div class="match">${crest(f.home)}<span class="trunc">${esc(f.home)}</span>
          ${f.score ? `<span class="score">${esc(f.score)}</span>` : `<span class="v">v</span>`}
          <span class="trunc">${esc(f.away)}</span>${crest(f.away)}</div>
        <div>${mini(f.probs)}</div>
        <div class="pick">${esc(f.pick)}</div>
      </div>`).join("")}</div>`).join("");
}
function mini(p) {
  return `<div class="mini"><i class="home" style="flex:${p[0]}"></i><i class="draw" style="flex:${p[1]}"></i><i class="away" style="flex:${p[2]}"></i></div>
    <div class="mini-lbl"><span>${pct(p[0])}</span><span>${pct(p[1])}</span><span>${pct(p[2])}</span></div>`;
}

// ---- track record ---------------------------------------------------------------------
let record = null, recordFilter = "all";
async function renderRecord() {
  record = await api.track_record();
  const o = record.overall, w = record.week;
  const tile = (label, big, small, ours) => `<div class="tile glass${ours ? " ours" : ""}"><span>${label}</span><b>${big}</b><small>${small}</small></div>`;
  $("#record-tiles").innerHTML =
    tile("Overall", o.total ? pct(o.right / o.total) : "–", o.total ? `${o.right} of ${o.total} right` : "No results yet", true) +
    tile(w ? `Week of ${esc(w.label)}` : "Latest week", w ? `${w.right} of ${w.total}` : "–", w ? "right" : "No results yet") +
    tile("Waiting", record.waiting, record.waiting === 1 ? "game still to play" : "games still to play");
  drawRecord();
}
function drawRecord() {
  const el = $("#record");
  let weeks = record.weeks;
  if (recordFilter === "latest") weeks = weeks.filter((w) => !w.future).slice(0, 1);
  if (!weeks.length) { el.innerHTML = `<p class="empty">Predictions show up here once the app has logged some upcoming games.</p>`; return; }
  el.innerHTML = weeks.map((w) => `
    <div class="week-head"><b>${w.future ? "Coming up" : esc(w.label)}</b>
      <span>${w.future ? esc(w.label) : w.total ? `${w.right} of ${w.total} right` : "Waiting for results"}</span></div>
    <div class="rows glass">${w.games.map((g) => `
      <div class="row rec">
        <div class="when">${esc(g.day)}</div>
        <div class="match">${crest(g.home)}<span class="trunc">${esc(g.home)}</span>
          ${g.score ? `<span class="score">${esc(g.score)}</span>` : `<span class="v">v</span>`}
          <span class="trunc">${esc(g.away)}</span>${crest(g.away)}</div>
        <div class="pick">Picked <b>${esc(g.pick)}</b> (${pct(g.p)})</div>
        <span class="tag ${g.status}">${{ right: "Right", wrong: "Wrong", waiting: "Waiting" }[g.status]}</span>
      </div>`).join("")}</div>`).join("");
}
$("#record-filter").onclick = (e) => {
  const b = e.target.closest("button"); if (!b) return;
  recordFilter = b.dataset.f;
  $$("#record-filter button").forEach((x) => x.classList.toggle("on", x === b));
  drawRecord();
};

// ---- table ----------------------------------------------------------------------------
async function renderTable() {
  const rows = await api.table();
  const n = rows.length;
  $("#league tbody").innerHTML = rows.map((r) => `
    <tr class="${r.pos <= 4 ? "top" : r.pos > n - 3 ? "drop" : ""}">
      <td class="num">${r.pos}</td><td class="team-cell">${crest(r.team)}${esc(r.team)}</td>
      <td class="num">${r.played}</td><td class="num">${r.gf}</td><td class="num">${r.ga}</td>
      <td class="num">${r.gd > 0 ? "+" : ""}${r.gd}</td><td class="num pts">${r.pts}</td></tr>`).join("");
  if (!$("#page-table .key")) {
    $(".table-wrap").insertAdjacentHTML("afterend",
      `<div class="key"><span><i style="background:var(--home)"></i>Champions League places</span><span><i style="background:var(--red)"></i>Relegation</span></div>`);
  }
}

// ---- accuracy -------------------------------------------------------------------------
async function renderAccuracy() {
  const secs = await api.accuracy();
  if (!secs) { $("#accuracy").innerHTML = `<p class="empty">No accuracy figures were found. Run src/train.py to create them.</p>`; return; }
  $("#accuracy").innerHTML = secs.map((s) => `
    <div class="acc-section"><h2>${esc(s.title)}<span>${s.games} games</span></h2>
      <div class="tiles">${s.tiles.map((t) => `
        <div class="tile glass${t.ours ? " ours" : ""}"><span>${esc(t.label)}</span><b>${(t.value * 100).toFixed(1)}%</b>
          <div class="acc-bar"><i style="width:${t.value * 100}%"></i></div></div>`).join("")}</div></div>`).join("") +
    `<p class="fine">Picking at random would be right about 33% of the time. Bookmakers set the bar most models fail to clear.</p>`;
}

const RENDER = { fixtures: renderFixtures, record: renderRecord, table: renderTable, accuracy: renderAccuracy };

// ---- status, updates, toasts ----------------------------------------------------------
function setStatus(s) {
  $("#status-results").textContent = `Results up to ${s.results_to}`;
  $("#status-feed").textContent = s.live_feed ? "Live scores on" : "Live scores off";
  $("#status").classList.toggle("on", !!s.live_feed);
  setBusy(!!s.updating);
}
function setBusy(on) {
  const b = $("#update-btn");
  b.classList.toggle("busy", on);
  b.disabled = on;
  $(".lbl", b).textContent = on ? "Updating…" : "Update data";
}
let toastTimer;
function toast(text, warn = false) {
  const t = $("#toast");
  t.textContent = text;
  t.classList.toggle("warn", warn);
  t.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("show"), warn ? 7000 : 3200);
}

window.app = {
  onUpdating({ live_only }) { if (!live_only) setBusy(true); },
  async onUpdated({ problems, status, live_only }) {
    setStatus(status);
    if (problems.length) toast(problems.join(" "), true);
    else if (!live_only) toast(`Up to date. Results up to ${status.results_to}.`);
    const b = await api.bootstrap();
    state.teams = b.teams;
    if (!b.teams.includes(state.home) || !b.teams.includes(state.away)) {
      [state.home, state.away] = b.default; renderPicker("home"); renderPicker("away");
    }
    predict();
    invalidate();
  },
};

$("#update-btn").onclick = () => api.update_data(false);

// ---- settings -------------------------------------------------------------------------
async function openSettings() {
  $("#api-key").value = "";
  $("#api-key").placeholder = (await api.has_api_key()) ? "Key saved. Paste a new one to replace it" : "Paste your key";
  $("#scrim").hidden = false;
  $("#api-key").focus();
}
function closeSettings() { $("#scrim").hidden = true; }
$("#settings-btn").onclick = openSettings;
$("#cancel").onclick = closeSettings;
$("#scrim").onclick = (e) => { if (e.target.id === "scrim") closeSettings(); };
$("#signup").onclick = () => api.open_signup();
$("#reveal").onclick = () => {
  const i = $("#api-key"); const show = i.type === "password";
  i.type = show ? "text" : "password"; $("#reveal").textContent = show ? "Hide" : "Show";
};
$("#save").onclick = async () => {
  const key = $("#api-key").value.trim();
  if (!key) { closeSettings(); return; }
  closeSettings();
  await api.save_api_key(key);
  toast("Key saved. Updating with live scores…");
};
document.addEventListener("keydown", (e) => { if (e.key === "Escape") { closeSettings(); closePop(); } });

// ---- window controls ------------------------------------------------------------------
$$(".light").forEach((b) => (b.onclick = () => ({
  close: () => api.window_close(), min: () => api.window_minimize(), max: () => api.window_toggle_maximize(),
})[b.dataset.win]()));
$(".titlebar").ondblclick = (e) => { if (!e.target.closest(".light")) api.window_toggle_maximize(); };

$$(".nav").forEach((b) => (b.onclick = () => show(b.dataset.page)));

// ---- start ----------------------------------------------------------------------------
async function start() {
  api = window.pywebview.api;
  try {
    const b = await api.bootstrap();
    state.teams = b.teams;
    [state.home, state.away] = b.default;
    renderPicker("home");
    renderPicker("away");
    setStatus(b.status);
    if (b.status.note) toast(b.status.note, true);
    await predict();
    setStatus(await api.status());
  } catch (err) {
    $("#verdict").textContent = "The app couldn't load its data";
    $("#verdict-sub").textContent = String(err?.message || err);
  }
}
if (window.pywebview?.api) start();
else window.addEventListener("pywebviewready", start, { once: true });

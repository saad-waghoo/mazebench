/* MazeBench web app. Everything shown here comes from the JSON API in server.py, or, in the static build,
   from the same Python running in this browser (local.js). This file computes nothing but layout
   (colours, positions, text). */
"use strict";

const $ = id => document.getElementById(id);
const css = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const NS = "http://www.w3.org/2000/svg";
const el = (tag, attrs = {}, parent) => { const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; };
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const fmtInt = v => Math.round(v).toLocaleString("en-US");
const fmtSteps = v => v >= 10000 ? `${Math.round(v / 1000)}k` : v >= 1000 ? `${(v / 1000).toFixed(1).replace(/\.0$/, "")}k` : `${Math.round(v)}`;
const pct = v => v == null ? "—" : v >= 0.9995 ? "100%" : v >= 0.9 ? `${(v * 100).toFixed(1)}%` : `${Math.round(v * 100)}%`;
const fx = (v, d) => v == null ? "—" : Number(v).toFixed(d);
const COLORS = ["--a1", "--a2", "--a3", "--a4", "--a5", "--a6", "--a7", "--a8", "--a9"];

const LOCAL = window.MB_LOCAL;   // set by local.js in the static build: no server, Python runs in this tab
const NO_SERVER = LOCAL ? "Python stopped working in this tab. Reload the page to start it again."
  : "Couldn't reach the MazeBench server.";

async function api(path, body) {
  if (LOCAL) return LOCAL.api(path, body);
  const r = await fetch(path, body === undefined ? {} : {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  const data = await r.json().catch(() => ({}));
  if (!r.ok) { const d = data.detail; const errs = d && d.errors ? d.errors : [typeof d === "string" ? d : `Request failed (${r.status})`]; throw Object.assign(new Error(errs[0]), {errors: errs}); }
  return data;
}

// --------------------------------------------------------------------------- state
const S = {
  cfg: null, text: "", name: "maze", title: "", example: null, filename: null,
  parsed: null, maze: null, preview: null, slip: 0,
  mode: "pick", brush: "#", layer: "routes", detailed: false,
  on: new Set(["q_learning", "sarsa", "expected_sarsa", "dyna_q"]), showAll: false,
  seeds: 3, envSteps: 30000, tuned: true,
  job: null, result: null, resultKey: null, inspect: {algo: "optimal", seed: 0}, hidden: new Set(),
  replay: {timer: null, i: 0},
};
const colorOf = key => { const i = (S.cfg ? S.cfg.agents.findIndex(a => a.key === key) : -1); return COLORS[(i < 0 ? 0 : i) % COLORS.length]; };
const nameOf = key => (S.cfg && (S.cfg.agents.find(a => a.key === key) || {}).name) || key;

// --------------------------------------------------------------------------- the board
const ARROW = {0: [0, -1], 1: [0, 1], 2: [-1, 0], 3: [1, 0]};
const CELL = 60;

// a game counter marked R
function robot(svg, x, y, cell, color) {
  const ink = color || css("--ink"), paper = css("--paper");
  el("circle", {cx: x, cy: y, r: cell * .32, fill: ink}, svg);
  el("circle", {cx: x, cy: y, r: cell * .24, fill: "none", stroke: paper, "stroke-width": Math.max(1, cell / 34)}, svg);
  const t = el("text", {x, y: y + cell * .1, "text-anchor": "middle", "font-size": cell * .28, "font-weight": 700, fill: paper}, svg); t.textContent = "R";
}

let hatchN = 0;
/* grid: row strings. o.cells/o.terminal: state -> cell; o.values/o.policy: per-state arrays.
   o.routes: [{cells, color, width, dash, offset}]; o.robotAt: cell; o.indices: "letters" | "numbers"; o.scale */
function drawMaze(svg, grid, o = {}) {
  const R = grid.length, C = Math.max(...grid.map(r => r.length)), cell = o.cell || CELL;
  const pad = o.indices ? cell * .45 : 1, W = pad + C * cell + 1, H = pad + R * cell + 1 + (o.scale && o.values ? 46 : 0);
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.innerHTML = ""; svg.dataset.pad = pad; svg.dataset.cell = cell;
  const X = c => pad + c * cell, Y = r => pad + r * cell, cx = c => X(c) + cell / 2, cy = r => Y(r) + cell / 2;
  const ink = css("--ink"), red = css("--red"), green = css("--green"), paper = css("--paper"), sw = Math.max(.6, cell / 40);
  const vmap = {}, pmap = {};
  if (o.values && o.cells) {
    let lo = 0, hi = 1;
    const live = o.values.filter((v, s) => !o.terminal[s] && v != null);
    if (live.length) { lo = Math.min(...live); hi = Math.max(...live); }
    o.values.forEach((v, s) => { if (!o.terminal[s] && v != null) vmap[o.cells[s].join(",")] = (v - lo) / ((hi - lo) || 1); });
  }
  if (o.policy && o.cells) o.policy.forEach((a, s) => { if (!o.terminal[s]) pmap[o.cells[s].join(",")] = a; });
  const id = `hatch${++hatchN}`;
  const pat = el("pattern", {id, width: cell / 7, height: cell / 7, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)"}, el("defs", {}, svg));
  el("line", {x1: 0, y1: 0, x2: 0, y2: cell / 7, stroke: red, "stroke-width": cell / 22}, pat);
  // newsprint with a light graph-paper grid
  el("rect", {x: pad, y: pad, width: C * cell, height: R * cell, fill: paper}, svg);
  let gp = ""; for (let r = 0; r <= R; r++) gp += `M${pad} ${Y(r)}H${X(C)}`; for (let c = 0; c <= C; c++) gp += `M${X(c)} ${pad}V${Y(R)}`;
  el("path", {d: gp, stroke: css("--grid"), "stroke-width": sw, fill: "none"}, svg);
  const label = (txt, x, y, size, fill) => { const t = el("text", {x, y, "text-anchor": "middle", "font-size": size, "font-weight": 700, fill, "letter-spacing": ".04em"}, svg); t.textContent = txt; };
  for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) {
    const ch = grid[r][c] || ".", x = X(c), y = Y(r), k = `${r},${c}`;
    if (ch === "#") { el("rect", {x, y, width: cell, height: cell, fill: css("--wall")}, svg); continue; }
    if (ch === "T") {
      el("rect", {x, y, width: cell, height: cell, fill: `url(#${id})`}, svg);
      el("rect", {x: x + sw, y: y + sw, width: cell - 2 * sw, height: cell - 2 * sw, fill: "none", stroke: red, "stroke-width": sw * 1.5}, svg);
    } else if (ch === "G") {
      el("rect", {x: x + cell * .1, y: y + cell * .1, width: cell * .8, height: cell * .8, fill: "none", stroke: green, "stroke-width": sw * 2}, svg);
      if (cell >= 30) label("GOAL", cx(c), cy(r) + cell * .08, cell * .21, green);
    } else if (ch === "S") {
      if (!(o.robotAt && o.robotAt[0] === r && o.robotAt[1] === c)) {
        el("circle", {cx: cx(c), cy: cy(r), r: cell * .32, fill: "none", stroke: ink, "stroke-width": sw * 2}, svg);
        if (cell >= 30) label("START", cx(c), cy(r) + cell * .055, cell * .145, ink);
      }
    } else if (vmap[k] !== undefined) {   // halftone: a bigger dot is closer to the goal
      el("circle", {cx: cx(c), cy: cy(r), r: cell * (.05 + .36 * Math.sqrt(vmap[k])), fill: ink}, svg);
    }
  }
  el("rect", {x: pad, y: pad, width: C * cell, height: R * cell, fill: "none", stroke: ink, "stroke-width": sw * 2}, svg);
  if (o.indices) {
    const letters = o.indices === "letters" && R <= 26, fs = cell * .24, mut = css("--ink-3");
    for (let c = 0; c < C; c++) { const t = el("text", {x: cx(c), y: pad * .7, "text-anchor": "middle", "font-size": fs, fill: mut}, svg); t.textContent = letters ? c + 1 : c; }
    for (let r = 0; r < R; r++) { const t = el("text", {x: pad * .5, y: cy(r) + cell * .08, "text-anchor": "middle", "font-size": fs, fill: mut}, svg); t.textContent = letters ? String.fromCharCode(65 + r) : r; }
  }
  if (!o.values) for (const k in pmap) {
    const [r, c] = k.split(",").map(Number); if ((grid[r] || "")[c] !== ".") continue;
    const [dx, dy] = ARROW[pmap[k]], x = cx(c), y = cy(r), L = cell * .22, h = cell * .1;
    el("path", {d: `M${x - dx * L} ${y - dy * L}L${x + dx * L} ${y + dy * L}M${x + dx * L - dx * h - dy * h} ${y + dy * L - dy * h + dx * h}L${x + dx * L} ${y + dy * L}L${x + dx * L - dx * h + dy * h} ${y + dy * L - dy * h - dx * h}`,
      stroke: ink, "stroke-width": sw * 1.6, fill: "none", "stroke-linecap": "round", "stroke-linejoin": "round"}, svg);
  }
  for (const rt of o.routes || []) {
    if (!rt.cells || rt.cells.length < 2) continue;
    const off = (rt.offset || 0) * cell;
    el("polyline", {points: rt.cells.map(([r, c]) => `${cx(c) + off},${cy(r) + off}`).join(" "), fill: "none", stroke: rt.color,
      "stroke-width": cell * (rt.width || .075), "stroke-linecap": "round", "stroke-linejoin": "round",
      ...(rt.dash ? {"stroke-dasharray": `0 ${cell * .16}`} : {})}, svg);
  }
  if (o.robotAt) robot(svg, cx(o.robotAt[1]), cy(o.robotAt[0]), cell, o.robotColor);
  if (o.scale && o.values) {
    const y0 = pad + R * cell + 20, mut = css("--ink-2");
    [0, .25, .5, .75, 1].forEach((t, i) => el("circle", {cx: pad + 10 + i * 22, cy: y0, r: 16 * (.05 + .36 * Math.sqrt(t)) * 1.4, fill: ink}, svg));
    const a = el("text", {x: pad, y: y0 + 26, "font-size": 12, fill: mut, class: "serif"}, svg); a.textContent = "far from the goal → close to the goal";
  }
}

function cellAt(svg, evt) {
  const p = svg.createSVGPoint(); p.x = evt.clientX; p.y = evt.clientY;
  const q = p.matrixTransform(svg.getScreenCTM().inverse()), pad = +svg.dataset.pad, cell = +svg.dataset.cell;
  return [Math.floor((q.y - pad) / cell), Math.floor((q.x - pad) / cell)];
}

// --------------------------------------------------------------------------- board view
function boardGrid() { return S.maze ? S.maze.grid : (S.preview || localGrid(S.text) || ["S.", ".G"]); }
function resultFresh() { return !!(S.result && S.maze && S.resultKey === mazeKey(S.maze)); }
function mazeKey(m) { return m.grid.join("\n") + "|" + m.slip; }
function inspectedRun() {
  if (!resultFresh() || S.inspect.algo === "optimal") return null;
  return S.result.runs.find(r => r.algo === S.inspect.algo && r.seed === S.inspect.seed) || null;
}

const HINTS = {
  routes: () => (resultFresh() ? "Dotted line: the shortest safe route, worked out with the full map. Coloured lines: the route each robot learned on its own."
                               : "Dotted line: the shortest safe route, worked out with the full map. Train some robots to compare their routes.") +
                 (S.detailed ? "" : " Rows are lettered and columns numbered, like a crossword."),
  moves: run => run ? `The move ${nameOf(run.algo)} picks in every square after training.` : "The move the perfect player makes from every square.",
  value: run => run ? `What ${nameOf(run.algo)} learned: the bigger the dot, the sooner it expects to reach the goal from that square.`
                    : "For a perfect player: the bigger the dot, the closer that square is to the goal.",
  replay: run => (run ? `${nameOf(run.algo)} walking from the start with what it learned.` : "The perfect player walking from the start.") +
                 (S.maze && S.maze.slip > 0 ? " The floor is slippery, so this is one random walk." : ""),
};

function renderBoard() {
  stopReplay();
  const svg = $("maze"), grid = boardGrid(), run = inspectedRun(), m = S.maze;
  const o = {indices: S.detailed ? "numbers" : "letters"};
  let hint = "";
  if (!m) hint = S.mode === "draw" ? "Keep painting: the maze needs a start, a goal and a way between them." : "Fix the maze to see routes and moves.";
  else if (S.layer === "routes") {
    o.routes = [];
    if (resultFresh()) {
      const runs = S.result.runs.filter(r => r.seed === S.inspect.seed && !S.hidden.has(r.algo));
      runs.forEach((r, i) => o.routes.push({cells: r.path, color: css(colorOf(r.algo)), offset: (i - (runs.length - 1) / 2) * .085}));
    }
    o.routes.push({cells: m.optimal.path, color: css("--ink"), width: .055, dash: true});
    hint = HINTS.routes();
  } else if (S.layer === "moves") {
    Object.assign(o, {cells: m.cells, terminal: m.terminal, policy: run ? run.policy : m.optimal.policy}); hint = HINTS.moves(run);
  } else if (S.layer === "value") {
    const vals = run ? run.values : m.optimal.V;
    Object.assign(o, {cells: m.cells, terminal: m.terminal, policy: run ? run.policy : m.optimal.policy, values: vals});
    hint = vals ? HINTS.value(run) : `${nameOf(run.algo)} keeps no value table to show.`;
  } else if (S.layer === "replay") {
    hint = HINTS.replay(run);
    drawMaze(svg, grid, o);
    startReplay(run ? run.episode : m.optimal.episode, run ? css(colorOf(run.algo)) : css("--ink"), o);
  }
  if (S.layer !== "replay" || !m) drawMaze(svg, grid, o);
  $("hint").textContent = hint;
  renderKey();
}

const SW = {
  start: () => `<svg width="14" height="14" aria-hidden="true"><circle cx="7" cy="7" r="5.5" fill="none" stroke="${css("--ink")}" stroke-width="1.6"/></svg>`,
  goal: () => `<svg width="14" height="14" aria-hidden="true"><rect x="1" y="1" width="12" height="12" fill="none" stroke="${css("--green")}" stroke-width="2"/></svg>`,
  trap: () => `<svg width="14" height="14" aria-hidden="true"><rect x="1" y="1" width="12" height="12" fill="none" stroke="${css("--red")}" stroke-width="1.6"/><path d="M1 9L9 1M5 13L13 5" stroke="${css("--red")}"/></svg>`,
  wall: () => `<svg width="14" height="14" aria-hidden="true"><rect width="14" height="14" fill="${css("--wall")}"/></svg>`,
  line: (col, dotted) => `<svg width="22" height="6" aria-hidden="true"><path d="M2 3H20" stroke="${col}" stroke-width="${dotted ? 2.6 : 3}" ${dotted ? `stroke-dasharray="0 5" stroke-linecap="round"` : ""}/></svg>`,
};
function renderKey() {
  const k = $("key"), m = S.maze;
  const base = `<span>${SW.start()}Start</span><span>${SW.goal()}Goal</span><span>${SW.trap()}Trap</span><span>${SW.wall()}Wall</span>`;
  if (S.layer !== "routes" || !m) { k.innerHTML = base; return; }
  let h = `<span>${SW.line(css("--ink"), true)}Shortest route, ${m.optimal.steps}</span>`;
  if (resultFresh()) {
    h += S.result.runs.filter(r => r.seed === S.inspect.seed).map(r => `<label><input type="checkbox" data-a="${r.algo}" ${S.hidden.has(r.algo) ? "" : "checked"}
      style="accent-color:var(${colorOf(r.algo)})">${SW.line(css(colorOf(r.algo)))}${esc(nameOf(r.algo))}, ${r.reached ? r.path.length - 1 : "no route"}</label>`).join("");
  }
  k.innerHTML = h;
  k.querySelectorAll("input").forEach(i => i.onchange = () => { i.checked ? S.hidden.delete(i.dataset.a) : S.hidden.add(i.dataset.a); renderBoard(); });
}

function startReplay(cells, color, o) {
  if (!cells || !cells.length) return;
  S.replay.i = 0;
  const tick = () => {
    const i = Math.min(S.replay.i, cells.length - 1);
    drawMaze($("maze"), boardGrid(), {...o, robotAt: cells[i], robotColor: color, routes: [{cells: cells.slice(0, i + 1), color, width: .07}]});
    S.replay.i = (S.replay.i + 1) % (cells.length + 8);
  };
  tick(); S.replay.timer = setInterval(tick, 180);
}
function stopReplay() { clearInterval(S.replay.timer); S.replay.timer = null; }

// --------------------------------------------------------------------------- maze source
function localGrid(text) {
  if (!text || text.trimStart().startsWith("{")) return null;
  const rows = text.split("\n").map(r => r.trimEnd()).filter(r => r.trim() && !r.trimStart().startsWith(";"));
  if (!rows.length) return null;
  const w = Math.min(60, Math.max(...rows.map(r => r.length)));
  return rows.slice(0, 60).map(r => [...r.slice(0, w).padEnd(w, ".")].map(ch => "SGT#.".includes(ch) ? ch : ".").join(""));
}

let parseSeq = 0, parseTimer = null;
function setText(text, {name, title, example = null, filename = null} = {}) {
  S.text = text; S.example = example; S.filename = filename;
  if (name) S.name = name;
  if (title) S.title = title;
  $("editor").value = text;
  document.querySelectorAll(".thumb").forEach(t => t.setAttribute("aria-pressed", t.dataset.file === example));
  parseNow();
}
function parseSoon() { clearTimeout(parseTimer); parseTimer = setTimeout(parseNow, 250); }
async function parseNow() {
  clearTimeout(parseTimer);
  const seq = ++parseSeq;
  try {
    const r = await api("/api/maze", {text: S.text, slip: S.slip, filename: S.filename});
    if (seq !== parseSeq) return;
    if (r.text !== S.text) { S.text = r.text; $("editor").value = r.text; }
    S.filename = null;
    S.parsed = r; S.maze = r.ok ? r.maze : null; S.preview = r.preview;
    if (resultFresh()) { /* keep the inspected learner */ } else if (S.inspect.algo !== "optimal") S.inspect.algo = "optimal";
    renderMazeInfo(); renderBoard(); renderInspect(); renderStale(); renderGoNote();
  } catch (e) { if (seq === parseSeq) showStatus(false, [NO_SERVER]); }
}

function showStatus(ok, lines, warnings = []) {
  const st = $("status");
  st.className = "verdict" + (ok ? "" : " bad");
  st.innerHTML = `${lines[0]}` + (lines.length > 1 ? `<ul>${lines.slice(1).map(l => `<li>${esc(l)}</li>`).join("")}</ul>` : "") +
    (warnings.length ? `<ul class="warn">${warnings.map(w => `<li>${esc(w)}</li>`).join("")}</ul>` : "");
}

function renderMazeInfo() {
  const r = S.parsed, m = S.maze, g = boardGrid();
  const title = S.title || "Your maze";
  const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
  const sub = m ? [`${m.rows} × ${m.cols}`, m.n_traps ? plural(m.n_traps, "trap") : "no traps", m.n_goals > 1 ? plural(m.n_goals, "goal") : null,
    m.slip > 0 ? `a slippery floor (${m.slip.toFixed(2)})` : null].filter(Boolean).join(", ") : g ? `${g.length} × ${g[0].length}` : "";
  $("mazeTitle").textContent = title;
  $("mazeSub").textContent = sub ? sub + "." : "";
  $("mazeFacts").textContent = m ? `${m.cells.length} states · γ ${m.gamma} · T ${m.max_steps}` : "";
  if (m) {
    const cost = m.optimal.cost != null && m.optimal.cost !== m.optimal.steps ? ` (cost ${fx(m.optimal.cost, 1)})` : "";
    showStatus(true, [`<b>Ready.</b> There is a safe way to the goal: ${m.optimal.steps} steps${cost}.`], r.warnings || []);
  } else if (r) showStatus(false, ["<b>Not ready yet.</b>", ...r.errors], r.warnings || []);
  // slip: a JSON maze sets its own
  const json = r && r.json, sl = $("slip");
  sl.disabled = !!json;
  if (json && m) { sl.value = m.slip; $("slipVal").textContent = m.slip.toFixed(2); }
  else if (!json) { sl.value = S.slip; $("slipVal").textContent = S.slip.toFixed(2); }
  $("slipNote").textContent = json ? "Set by the JSON maze file." : "On a slippery floor a step can slide sideways, so routes that keep away from traps pay off.";
}

function renderThumbs() {
  const box = $("thumbs"); box.innerHTML = "";
  for (const ex of S.cfg.examples) {
    const li = document.createElement("li"), b = document.createElement("button");
    b.className = "thumb"; b.dataset.file = ex.file; b.setAttribute("aria-pressed", S.example === ex.file);
    b.innerHTML = `<svg aria-hidden="true"></svg><b>${esc(ex.label)}</b><small>${ex.rows} × ${ex.cols}${ex.slip > 0 ? ", slippery" : ""}</small>`;
    li.appendChild(b); box.appendChild(li);
    drawMaze(b.querySelector("svg"), ex.grid, {cell: 10});
    b.onclick = () => setText(ex.text, {name: ex.name, title: ex.label, example: ex.file});
  }
}

function paintAt(r, c) {
  if (S.parsed && S.parsed.json) { showStatus(false, ["Drawing works on text mazes. Start from an empty grid, or open “Edit as text or JSON”."]); return false; }
  const rows = (localGrid(S.text) || []).map(r => [...r]);
  if (!(r >= 0 && r < rows.length && c >= 0 && c < rows[r].length) || rows[r][c] === S.brush) return false;
  if (S.brush === "S") rows.forEach(row => row.forEach((ch, j) => { if (ch === "S") row[j] = "."; }));
  rows[r][c] = S.brush;
  S.text = rows.map(r => r.join("")).join("\n"); $("editor").value = S.text;
  S.example = null; S.maze = null; S.preview = localGrid(S.text);
  if (!S.title || S.name !== "drawn") { S.name = "drawn"; S.title = "Your drawing"; }
  document.querySelectorAll(".thumb").forEach(t => t.setAttribute("aria-pressed", "false"));
  drawMaze($("maze"), S.preview, {indices: S.detailed ? "numbers" : "letters"});
  return true;
}

// --------------------------------------------------------------------------- learners & training
function renderLearners() {
  const box = $("learners");
  box.innerHTML = S.cfg.agents.filter(a => S.showAll || S.on.has(a.key) || ["q_learning", "sarsa", "expected_sarsa", "dyna_q"].includes(a.key))
    .map(a => `<label class="entrant"><input type="checkbox" data-k="${a.key}" ${S.on.has(a.key) ? "checked" : ""}>
      <b>${esc(a.name)}<i style="background:var(${colorOf(a.key)})"></i><span class="mono detail-only">${a.key}</span></b><span>${esc(a.desc)}</span></label>`).join("");
  box.querySelectorAll("input").forEach(t => t.onchange = () => { t.checked ? S.on.add(t.dataset.k) : S.on.delete(t.dataset.k); renderLearners(); renderGoNote(); });
  $("nsel").textContent = `${S.on.size} of ${S.cfg.agents.length} picked`;
  $("moreBtn").textContent = S.showAll ? "Show fewer" : `Show all ${S.cfg.agents.length}`;
  $("presets").innerHTML = " · quick pick: " + Object.keys(S.cfg.presets).map(p => `<button data-p="${esc(p)}">${esc(p.toLowerCase())}</button>`).join(", ");
  $("presets").querySelectorAll("button").forEach(b => b.onclick = () => {
    S.on = new Set(S.cfg.presets[b.dataset.p]); if (S.cfg.presets[b.dataset.p].length > 4) S.showAll = true; renderLearners(); renderGoNote(); });
}

function renderTraining() {
  const L = S.cfg.limits;
  $("seedVal").textContent = S.seeds; $("seedMinus").disabled = S.seeds <= 1; $("seedPlus").disabled = S.seeds >= L.max_seeds;
  const opts = [["short", 10000], ["medium", 30000], ["long", 100000]];
  $("practice").innerHTML = opts.map(([n, v]) => `<button data-steps="${v}" aria-pressed="${S.envSteps === v}" ${v > L.max_env_steps ? "disabled" : ""}>${n}<small>${fmtSteps(v)} steps</small></button>`).join("");
  $("practice").querySelectorAll("button").forEach(b => b.onclick = () => { S.envSteps = +b.dataset.steps; renderTraining(); renderGoNote(); });
  $("envSteps").value = S.envSteps; $("envSteps").max = L.max_env_steps;
  $("tuned").disabled = !S.cfg.tuned_available; $("tuned").checked = S.tuned && S.cfg.tuned_available;
  $("limits").textContent = L.local ? "Local mode: demo limits are lifted." :
    `Demo limits: mazes up to ${L.max_rows}×${L.max_cols}, ${L.max_seeds} tries, ${fmtInt(L.max_env_steps)} steps per try, ` +
    `${fmtInt(L.max_total_env_steps)} per job` + (L.allow_deep ? `; DQN up to ${fmtInt(L.deep_max_env_steps)} steps and ${L.deep_max_seeds} tries.` : ".");
}

function renderGoNote() {
  if (S.job) return;
  const n = S.on.size, runs = n * S.seeds, rates = S.cfg.timing.rates || {}, overhead = S.cfg.timing.overhead;
  let txt = n ? `${n} robot${n === 1 ? "" : "s"}, ${S.seeds} tr${S.seeds === 1 ? "y" : "ies"} each: ${runs} training run${runs === 1 ? "" : "s"}` : "Pick at least one robot.";
  if (n && overhead != null && [...S.on].every(a => rates[a] != null)) {   // only from runs measured on this server
    const work = [...S.on].reduce((t, a) => t + rates[a] * S.envSteps * S.seeds, 0);
    const secs = overhead + work / Math.max(1, Math.min(S.cfg.limits.workers_per_job, runs));
    txt += `, about ${secs < 10 ? Math.max(1, Math.round(secs)) : Math.round(secs / 5) * 5} s judging by earlier runs`;
  }
  $("goNote").textContent = txt;
}

// --------------------------------------------------------------------------- running
async function start() {
  const err = $("runError"); err.hidden = true;
  const algos = S.cfg.agents.map(a => a.key).filter(k => S.on.has(k));
  try {
    const r = await api("/api/run", {text: S.text, slip: S.slip, algos, n_seeds: S.seeds, env_steps: S.envSteps, tuned: S.tuned, name: S.name});
    S.job = {id: r.job_id, algos};
    $("start").disabled = true; $("start").querySelector("span").textContent = "Training…"; $("lanes").innerHTML = "";
    $("log").hidden = false;
    poll();
  } catch (e) { showRunError(e.errors || [e.message]); }
}
function showRunError(errs) {
  const err = $("runError"); err.hidden = false;
  err.innerHTML = errs.length > 1 ? `Can't start yet:<ul>${errs.map(e => `<li>${esc(e)}</li>`).join("")}</ul>` : esc(errs[0]);
}
async function poll() {
  const job = S.job; if (!job) return;
  let st;
  try { st = await api(`/api/jobs/${job.id}`); } catch (e) { setTimeout(poll, 1500); return; }
  $("lanes").innerHTML = job.algos.map(a => { const k = st.per_algo[a] || 0;
    return `<div><b><i style="background:var(${colorOf(a)})"></i>${esc(nameOf(a))}</b><span class="dots"></span>` +
      `<span class="st ${k >= st.n_seeds ? "done" : ""}">${k >= st.n_seeds ? "done" : `${k} of ${st.n_seeds}`}</span></div>`; }).join("");
  $("log").textContent = st.log.map(([t, m]) => `${t.toFixed(1).padStart(6)} s  done  ${m}`).join("\n") || "starting…";
  if (st.status === "queued") $("goNote").textContent = `Waiting in line (position ${st.position})…`;
  else if (st.status === "running") $("goNote").textContent = `Training: ${st.done} of ${st.total} runs done, ${st.elapsed.toFixed(0)} s so far.`;
  if (st.status === "queued" || st.status === "running") { setTimeout(poll, 600); return; }
  S.job = null; $("start").disabled = false; $("start").querySelector("span").textContent = "Start training";
  if (st.status === "failed") { showRunError([`The run failed: ${st.error}`]); renderGoNote(); return; }
  const res = await api(`/api/jobs/${job.id}/result`);
  res.job_id = job.id;
  S.result = res; S.resultKey = mazeKey(res.maze); S.cfg.timing = res.timing; S.hidden = new Set();
  S.inspect = {algo: res.best.algo, seed: res.best.seed};
  $("goNote").textContent = `Done in ${res.seconds.toFixed(1)} s. The results are below the maze.`; $("navResults").hidden = false;
  renderInspect(); renderBoard(); renderResults(); renderStale();
  $("results").scrollIntoView({behavior: "smooth", block: "start"});
}

// --------------------------------------------------------------------------- results
function renderInspect() {
  const box = $("inspect");
  if (!S.result) { box.hidden = true; return; }
  box.hidden = !resultFresh();
  const algos = S.result.summary.map(r => r.algo);
  $("inspectAlgo").innerHTML = `<option value="optimal">Perfect player (full map)</option>` +
    algos.map(a => `<option value="${a}" ${a === S.inspect.algo ? "selected" : ""}>${esc(nameOf(a))}</option>`).join("");
  if (S.inspect.algo === "optimal") $("inspectAlgo").value = "optimal";
  const seeds = [...new Set(S.result.runs.map(r => r.seed))].sort((a, b) => a - b);
  $("inspectSeed").innerHTML = seeds.map(s => `<option value="${s}" ${s === S.inspect.seed ? "selected" : ""}>try ${s + 1}${S.detailed ? ` (seed ${s})` : ""}</option>`).join("");
}
function renderStale() { if (S.result) $("stale").hidden = resultFresh(); }

function renderResults() {
  const R = S.result; if (!R) return;
  $("results").hidden = false;
  const sum = R.summary, best = sum[0], n = R.n_seeds, opt = R.maze.optimal;
  const bestRun = R.runs.find(r => r.algo === R.best.algo && r.seed === R.best.seed);
  // headline: every clause is read off the result
  $("headTitle").textContent = sum.length > 1 ? `${nameOf(best.algo)} came out on top.` : `${nameOf(best.algo)}'s results`;
  const parts = [`It reaches the goal ${pct(best.success_prob_mean)} of the time` + (opt.success_prob < 0.9995 ? ` (a perfect player: ${pct(opt.success_prob)})` : "") + "."];
  if (opt.success_prob < 0.95) parts.push(`On this maze even a perfect player reaches the goal only ${pct(opt.success_prob)} of the time, so nobody can pass the 95% “reliable” mark.`);
  else if (best.seeds_reaching_95 > 0) parts.push(`It became reliable (95%+) after about ${fmtInt(best.steps_to_95_mean)} steps of practice` +
    (best.seeds_reaching_95 < n ? `, in ${best.seeds_reaching_95} of ${n} tries.` : "."));
  else parts.push(`It never became reliable (95%+) within ${fmtInt(R.env_steps)} steps of practice.`);
  $("headText").textContent = parts.join(" ");
  // the write-up: every clause is read off the result
  const ord = i => ["1st", "2nd", "3rd"][i] || `${i + 1}th`;
  const routeLen = bestRun.reached ? bestRun.path.length - 1 : null;
  const routeTxt = r => { const p = r.seeds_optimal_path, g = r.seeds_reaching_goal;
    return p === n ? "found the shortest route on every try" : p > 0 ? `found the shortest route in ${p} of ${n} tries`
      : g > 0 ? `found a route in ${g} of ${n} tries, but not the shortest` : "has not found a way to the goal yet"; };
  const P = [];
  P.push(`${nameOf(best.algo)} ${routeTxt(best)}.` + (routeLen == null ? ` On try ${R.best.seed + 1} it does not reach the goal.`
    : routeLen === opt.steps ? ` Its route on try ${R.best.seed + 1} takes ${routeLen} steps, as short as the shortest safe route worked out with the full map.`
    : ` Its route on try ${R.best.seed + 1} takes ${routeLen} steps; the shortest safe route, worked out with the full map, takes ${opt.steps}.`));
  if (sum.length > 1) P.push(sum.slice(1).map(r => {
    const k = r.seeds_reaching_95;
    return `${nameOf(r.algo)} came ${ord(r.rank - 1)}: it reaches the goal ${pct(r.success_prob_mean)} of the time` +
      (k ? ` and was reliable after about ${fmtInt(r.steps_to_95_mean)} steps${k < n ? ` (${k} of ${n} tries)` : ""}` : opt.success_prob >= 0.95 ? ` and was not reliable within ${fmtInt(R.env_steps)} steps` : "") +
      `, and ${routeTxt(r)}.`; }).join(" "));
  const trapPct = v => v > 0 && v < 0.01 ? "under 1%" : pct(v);
  let last = "";
  if (R.maze.n_traps > 0) {
    const trapped = sum.filter(r => r.trap_prob_mean != null && r.trap_prob_mean >= 0.0005);
    last = trapped.length ? `Chance of ending in a trap after training: ${trapped.map(r => `${nameOf(r.algo)} ${trapPct(r.trap_prob_mean)}`).join(", ")}` +
      (opt.trap_prob > 0.0005 ? ` (a perfect player: ${trapPct(opt.trap_prob)}).` : ".") : "After training, none of the robots ever ends up in a trap. ";
  }
  P.push(last + ` Training took ${R.seconds.toFixed(1)} s: ${R.runs.length} run${R.runs.length === 1 ? "" : "s"} of ${fmtInt(R.env_steps)} steps each.`);
  $("facts").innerHTML = P.map(t => `<p>${esc(t.trim())}</p>`).join("");

  // standings
  const reach = sum.filter(r => r.seeds_reaching_95 > 0).map(r => r.steps_to_95_mean), maxNeed = Math.max(R.env_steps, ...reach);
  $("ranking").innerHTML = `<tr><th></th><th>Robot</th><th>Reaches goal</th><th>Learned in</th></tr>` + sum.map((r, i) => {
    const k = r.seeds_reaching_95;
    return `<tr><td class="pos">${ord(r.rank - 1)}</td><td class="who"><i style="background:var(${colorOf(r.algo)})"></i>${esc(nameOf(r.algo))}<small>${routeTxt(r)}</small></td>
      <td>${pct(r.success_prob_mean)}<span class="ci detail-only"> [${fx(r.success_prob_ci_low, 2)}, ${fx(r.success_prob_ci_high, 2)}]</span></td>
      <td>${k ? `<svg class="spark" width="70" height="8" aria-hidden="true"><rect width="${Math.max(2, 70 * r.steps_to_95_mean / maxNeed)}" height="8" fill="var(${colorOf(r.algo)})"/></svg>${fmtInt(r.steps_to_95_mean)} steps`
        : "not reliable yet"}<span class="ci detail-only"> (${k}/${n})</span></td></tr>`;
  }).join("");
  $("rankNote").innerHTML = `“Learned in” is how many steps of practice it took before a robot reached the goal at least 95% of the time. Switch to Detailed for confidence intervals, regret and trap risk.` +
    (opt.success_prob < 0.95 ? ` On this maze even a perfect player stays below 95%, so “not reliable yet” is expected; compare “Reaches goal” with the perfect player's ${pct(opt.success_prob)} instead.` : "");

  // technical table
  const col = (f, m) => { const v = sum.map(f).filter(x => x != null); return v.length ? m(...v) : null; };
  const bS = col(r => r.success_prob_mean, Math.max), bR = col(r => r.regret_mean, Math.min), bG = col(r => r.path_gap_mean, Math.min),
        bT = col(r => r.trap_prob_mean, Math.min), bN = col(r => r.seeds_reaching_95 ? r.steps_to_95_mean : null, Math.min), bW = col(r => r.wall_time_mean, Math.min);
  const B = (v, b, s) => v != null && b != null && Math.abs(v - b) < 1e-9 ? `<b>${s}</b>` : s;
  const ci = (r, m, d) => r[`${m}_n`] ? ` <span class="ci">[${fx(r[`${m}_ci_low`], d)}, ${fx(r[`${m}_ci_high`], d)}]</span>` : "";
  $("tech").innerHTML = `<tr><th>agent</th><th>success</th><th>regret</th><th>Δpath</th><th>P(trap)</th><th>steps→95</th><th>wall s</th></tr>` + sum.map(r =>
    `<tr><td>${r.algo}</td><td>${B(r.success_prob_mean, bS, fx(r.success_prob_mean, 3))}${ci(r, "success_prob", 3)}</td>
     <td>${B(r.regret_mean, bR, fx(r.regret_mean, 2))}${ci(r, "regret", 2)}</td>
     <td>${r.path_gap_n ? B(r.path_gap_mean, bG, (r.path_gap_mean >= 0 ? "+" : "") + fx(r.path_gap_mean, 1)) + ` <span class="ci">(${r.path_gap_n}/${n})</span>` : "—"}</td>
     <td>${B(r.trap_prob_mean, bT, fx(r.trap_prob_mean, 3))}${ci(r, "trap_prob", 3)}</td>
     <td>${r.seeds_reaching_95 ? B(r.steps_to_95_mean, bN, fmtInt(r.steps_to_95_mean)) : "never"} <span class="ci">${r.seeds_reaching_95}/${n}</span></td>
     <td>${B(r.wall_time_mean, bW, fx(r.wall_time_mean, 1))}</td></tr>`).join("");
  $("techNote").textContent = `Mean over ${n} seeds, 95% bootstrap CI in brackets; best value per column in bold. Success, regret and P(trap) are exact for each greedy policy ` +
    `(computed from the maze model, not sampled). regret = J(π*) − J(π). Δpath = greedy path length − shortest path, over seeds whose greedy path reaches the goal. ` +
    `steps→95 = env steps until success stays ≥ 0.95. Optimum: success ${fx(opt.success_prob, 3)}, return ${fx(opt.return, 2)}.`;
  $("curveNote").textContent = `Each line is the average of ${n} tr${n === 1 ? "y" : "ies"}; the soft band is the 95% range of that average.`;
  renderCharts(); renderMaps();
  if (LOCAL) {   // built on request in this tab
    $("dlZip").href = $("dlPolicy").href = "#";
    $("dlZip").onclick = e => { e.preventDefault(); LOCAL.download("zip", R.job_id); };
    $("dlPolicy").onclick = e => { e.preventDefault(); LOCAL.download("policy", R.job_id); };
  } else { $("dlZip").href = `/api/jobs/${R.job_id}/report.zip`; $("dlPolicy").href = `/api/jobs/${R.job_id}/best_policy.json`; }
}

function chart(svg, {series, ref, refLabel, symlog, pctAxis}) {
  svg.innerHTML = "";
  const W = Math.round(Math.max(320, Math.min(640, svg.clientWidth || 480))), H = Math.round(Math.max(220, W * .52));
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const m = {l: 42, r: 122, t: 22, b: 30}, iw = W - m.l - m.r, ih = H - m.t - m.b;
  const xMax = Math.max(1, ...series.flatMap(s => s.x));
  let yMax = pctAxis ? 1 : Math.max(1, ...series.flatMap(s => s.hi.filter(v => v != null)));
  const ticks = pctAxis ? [0, .5, 1] : symlog ? [0, 1, 10, 100, 1000, 10000].filter(t => t <= yMax * 1.01) : [0, yMax / 2, yMax];
  if (symlog) yMax = Math.max(yMax, ticks[ticks.length - 1]);
  const f = symlog ? v => Math.log10(1 + Math.max(0, v)) : v => v;
  const X = x => m.l + iw * x / xMax, Y = y => m.t + ih * (1 - f(y) / f(yMax));
  const ink = css("--ink"), mut = css("--ink-3");
  for (const y of ticks) {
    if (y) el("line", {x1: m.l, x2: m.l + iw, y1: Y(y), y2: Y(y), stroke: css("--hair")}, svg);
    const t = el("text", {x: m.l - 7, y: Y(y) + 4, "text-anchor": "end", "font-size": 11.5, fill: mut}, svg);
    t.textContent = pctAxis ? `${Math.round(y * 100)}%` : fmtSteps(y);
  }
  el("path", {d: `M${m.l} ${m.t}V${m.t + ih}H${m.l + iw}`, stroke: ink, "stroke-width": 1.2, fill: "none"}, svg);
  for (const x of [0, xMax / 2, xMax]) { const t = el("text", {x: X(x), y: H - 8, "text-anchor": x ? (x === xMax ? "end" : "middle") : "start", "font-size": 11.5, fill: mut}, svg);
    t.textContent = x === xMax && iw > 200 ? `${fmtSteps(x)} steps` : fmtSteps(x); }
  if (ref != null) {
    el("line", {x1: m.l, x2: m.l + iw, y1: Y(ref), y2: Y(ref), stroke: ink, "stroke-width": 1.6, "stroke-dasharray": "1 4", "stroke-linecap": "round"}, svg);
    const t = el("text", {x: m.l + iw, y: Y(ref) - 6, "text-anchor": "end", "font-size": 12.5, fill: css("--ink-2"), class: "serif"}, svg); t.textContent = refLabel;
  }
  const step = pts => pts.map(([x, y], i) => i ? `H${x.toFixed(1)}V${y.toFixed(1)}` : `M${x.toFixed(1)} ${y.toFixed(1)}`).join("");
  const ends = [];
  for (const s of series) {
    const idx = s.x.map((_, i) => i).filter(i => s.mean[i] != null);
    if (!idx.length) continue;
    const col = css(s.color), P = idx.map(i => [X(s.x[i]), Y(s.mean[i])]);
    const up = idx.map(i => [X(s.x[i]), Y(s.hi[i] ?? s.mean[i])]), dn = idx.map(i => [X(s.x[i]), Y(s.lo[i] ?? s.mean[i])]);
    const back = dn.slice().reverse().map(([x, y], i) => i ? `V${y.toFixed(1)}H${x.toFixed(1)}` : `L${x.toFixed(1)} ${y.toFixed(1)}`).join("");
    el("path", {d: step(up) + back + "Z", fill: col, opacity: .12}, svg);
    el("path", {d: step(P), stroke: col, "stroke-width": 2, fill: "none", "stroke-linejoin": "round"}, svg);
    ends.push({y: P[P.length - 1][1], name: s.name, col});
  }
  ends.sort((a, b) => a.y - b.y); for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 16);
  const over = ends.length ? ends[ends.length - 1].y - (m.t + ih) : 0; if (over > 0) ends.forEach(e => e.y -= over);
  for (const e of ends) { const t = el("text", {x: m.l + iw + 8, y: e.y + 5, "font-size": 15, fill: e.col, class: "serif"}, svg); t.textContent = e.name; }
}
function renderCharts() {
  const R = S.result; if (!R || $("results").hidden) return;
  const mk = m => R.summary.map(r => { const c = R.curves[r.algo][m]; return {name: nameOf(r.algo), color: colorOf(r.algo), x: c.env_steps, mean: c.mean, lo: c.lo, hi: c.hi}; });
  chart($("cSuccess"), {series: mk("success_prob"), pctAxis: true, ref: R.maze.optimal.success_prob, refLabel: "perfect player"});
  chart($("cRegret"), {series: mk("regret"), symlog: true, ref: 0, refLabel: "perfect"});
}
function renderMaps() {
  const R = S.result; if (!R) return;
  const algo = S.inspect.algo === "optimal" ? R.best.algo : S.inspect.algo;
  const run = R.runs.find(r => r.algo === algo && r.seed === S.inspect.seed) || R.runs.find(r => r.algo === algo);
  const m = R.maze;
  $("vLearnedTitle").textContent = `${nameOf(algo)}'s map after training, try ${run.seed + 1}.`;
  $("vLearnedEmpty").hidden = run.values != null; $("vLearned").style.display = run.values != null ? "" : "none";
  if (run.values != null) drawMaze($("vLearned"), m.grid, {cell: 40, indices: S.detailed ? "numbers" : "letters", cells: m.cells, terminal: m.terminal, values: run.values, scale: true});
  drawMaze($("vOpt"), m.grid, {cell: 40, indices: S.detailed ? "numbers" : "letters", cells: m.cells, terminal: m.terminal, values: m.optimal.V, scale: true});
}

// --------------------------------------------------------------------------- wiring
function setPressed(sel, pred) { document.querySelectorAll(sel).forEach(b => b.setAttribute("aria-pressed", String(pred(b)))); }

function wire() {
  document.querySelectorAll("[data-layer]").forEach(b => b.onclick = () => { S.layer = b.dataset.layer; setPressed("[data-layer]", x => x === b); renderBoard(); });
  document.querySelectorAll("[data-mode]").forEach(b => b.onclick = () => {
    S.mode = b.dataset.mode; setPressed("[data-mode]", x => x === b);
    document.querySelectorAll("[data-pane]").forEach(p => p.hidden = p.dataset.pane !== S.mode);
    document.body.classList.toggle("drawing", S.mode === "draw");
    if (S.mode === "draw" && S.layer !== "routes") { S.layer = "routes"; setPressed("[data-layer]", x => x.dataset.layer === "routes"); }
    renderBoard();
  });
  document.querySelectorAll("[data-brush]").forEach(b => b.onclick = () => { S.brush = b.dataset.brush; setPressed("[data-brush]", x => x === b); });
  document.querySelectorAll("[data-view]").forEach(b => b.onclick = () => setView(b.dataset.view));
  document.querySelectorAll("[data-theme-btn]").forEach(b => b.onclick = () => setTheme(b.dataset.themeBtn));

  // painting: click or drag in Draw mode
  const svg = $("maze"); let painting = false, changed = false;
  svg.addEventListener("pointerdown", e => { if (S.mode !== "draw") return; painting = true; changed = paintAt(...cellAt(svg, e)) || changed; svg.setPointerCapture(e.pointerId); e.preventDefault(); });
  svg.addEventListener("pointermove", e => {
    if (painting) { changed = paintAt(...cellAt(svg, e)) || changed; return; }
    if (!S.detailed || !S.maze) return;
    const [r, c] = cellAt(svg, e), ch = (boardGrid()[r] || "")[c];
    if (ch === undefined) { $("readout").textContent = ""; return; }
    const s = S.maze.cells.findIndex(([a, b]) => a === r && b === c), run = inspectedRun();
    let t = `(${r}, ${c}) ${{"#": "wall", ".": "floor", S: "start", G: "goal", T: "trap"}[ch]}`;
    if (s >= 0 && !S.maze.terminal[s]) {
      t += `   V* ${fx(S.maze.optimal.V[s], 2)}  π* ${"↑↓←→"[S.maze.optimal.policy[s]]}`;
      if (run) t += `   ${run.algo}: ${run.values ? `V ${fx(run.values[s], 2)}  ` : ""}π ${"↑↓←→"[run.policy[s]]}`;
    }
    $("readout").textContent = t;
  });
  const endPaint = () => { if (painting && changed) parseNow(); painting = false; changed = false; };
  svg.addEventListener("pointerup", endPaint); svg.addEventListener("pointercancel", endPaint);

  $("editor").addEventListener("input", e => { S.text = e.target.value; S.example = null; S.filename = null;
    document.querySelectorAll(".thumb").forEach(t => t.setAttribute("aria-pressed", "false")); parseSoon(); });
  $("slip").addEventListener("input", e => { S.slip = +e.target.value; $("slipVal").textContent = S.slip.toFixed(2); parseSoon(); });

  const gen = async () => {
    try {
      const r = await api("/api/generate", {size: +$("gSize").value, traps: +$("gTraps").value, seed: +$("gSeed").value,
        density: +$("gDensity").value, algorithm: $("gAlg").value});
      setText(r.text, {name: r.name, title: `Maze #${$("gSeed").value} · ${$("gSize").value}×${$("gSize").value}`});
    } catch (e) { showStatus(false, [esc(e.message)]); }
  };
  $("gMake").onclick = gen;
  $("gDice").onclick = () => { $("gSeed").value = Math.floor(Math.random() * 10000); gen(); };
  $("bBlank").onclick = () => {
    const L = S.cfg.limits, R = Math.max(3, Math.min(L.max_rows, +$("bRows").value || 8)), C = Math.max(3, Math.min(L.max_cols, +$("bCols").value || 8));
    const g = Array.from({length: R}, () => Array(C).fill(".")); g[0][0] = "S"; g[R - 1][C - 1] = "G";
    setText(g.map(r => r.join("")).join("\n"), {name: "drawn", title: "Your drawing"});
  };

  const readFile = f => { if (!f) return; f.text().then(t => setText(t.replace(/^﻿/, ""), {name: f.name.replace(/\.[^.]+$/, ""), title: f.name, filename: f.name})); };
  $("upFile").onchange = e => readFile(e.target.files[0]);
  const drop = $("drop");
  ["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", e => readFile(e.dataTransfer.files[0]));

  $("moreBtn").onclick = () => { S.showAll = !S.showAll; renderLearners(); };
  $("seedMinus").onclick = () => { S.seeds = Math.max(1, S.seeds - 1); renderTraining(); renderGoNote(); };
  $("seedPlus").onclick = () => { S.seeds = Math.min(S.cfg.limits.max_seeds, S.seeds + 1); renderTraining(); renderGoNote(); };
  $("envSteps").onchange = e => { S.envSteps = Math.max(1000, Math.min(S.cfg.limits.max_env_steps, Math.round(+e.target.value / 1000) * 1000 || 1000)); renderTraining(); renderGoNote(); };
  $("tuned").onchange = e => { S.tuned = e.target.checked; };
  $("start").onclick = start;
  $("inspectAlgo").onchange = e => { S.inspect.algo = e.target.value; renderBoard(); renderMaps(); };
  $("inspectSeed").onchange = e => { S.inspect.seed = +e.target.value; renderBoard(); renderMaps(); };
  let rt; addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(renderCharts, 150); });
}

function setView(v) {
  S.detailed = v === "detailed"; localStorage.setItem("mb-view", v);
  document.body.classList.toggle("detailed", S.detailed); setPressed("[data-view]", b => b.dataset.view === v);
  renderBoard(); renderInspect(); renderMaps();
}
function setTheme(t) {
  document.documentElement.dataset.theme = t; localStorage.setItem("mb-theme", t);
  setPressed("[data-theme-btn]", b => b.dataset.themeBtn === t);
  if (S.cfg) { renderThumbs(); renderBoard(); renderCharts(); renderMaps(); }
}

async function init() {
  wire();
  // leaving (e.g. the MazeBench title link) while a job runs would drop its results: ask first
  addEventListener("beforeunload", e => { if (S.job) { e.preventDefault(); e.returnValue = ""; } });
  setPressed("[data-theme-btn]", b => b.dataset.themeBtn === document.documentElement.dataset.theme);
  if (LOCAL) { $("mazeTitle").textContent = "Starting Python…";
    showStatus(true, ["Starting Python in your browser. The first visit downloads about 30 MB; after that it is quick."]); }
  try { S.cfg = await api("/api/config"); }
  catch (e) { showStatus(false, [LOCAL ? `Python couldn't start in this browser (${esc(e.message)}). Try reloading, or another browser.`
    : "Couldn't reach the MazeBench server. Is <span class=\"mono\">mazebench app</span> still running?"]); return; }
  const L = S.cfg.limits;
  S.seeds = Math.min(3, L.max_seeds); S.envSteps = Math.min(30000, L.max_env_steps); S.tuned = S.cfg.tuned_available;
  $("gSize").max = L.max_rows; $("bRows").max = L.max_rows; $("bCols").max = L.max_cols;
  setView(localStorage.getItem("mb-view") || "simple");
  renderThumbs(); renderLearners(); renderTraining(); renderGoNote();
  const ex = S.cfg.examples[0];
  setText(ex.text, {name: ex.name, title: ex.label, example: ex.file});
}
init();

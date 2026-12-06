/* MazeBench web app. Everything shown here comes from the JSON API in server.py; nothing is computed
   in the browser except layout (colours, positions, text). */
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
// sand -> mustard -> green; lightness falls steadily, so order reads without colour
const HEAT = ["#FFF3DA", "#FCE6B0", "#F7D486", "#EFC25F", "#D3B648", "#A6AB45", "#77994A", "#4E8549", "#336E42", "#1F5638"];
function heat(t) { t = Math.max(0, Math.min(1, t)) * 9; const i = Math.min(Math.floor(t), 8), f = t - i, h = (s, k) => parseInt(s.slice(1 + 2 * k, 3 + 2 * k), 16);
  return `rgb(${[0, 1, 2].map(k => Math.round(h(HEAT[i], k) + f * (h(HEAT[i + 1], k) - h(HEAT[i], k)))).join(",")})`; }

async function api(path, body) {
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

function robot(svg, x, y, s) {
  const g = el("g", {transform: `translate(${x} ${y}) scale(${s / 40})`}, svg), ink = css("--wall");
  el("line", {x1: 0, y1: -14, x2: 0, y2: -20, stroke: ink, "stroke-width": 2.4, "stroke-linecap": "round"}, g);
  el("circle", {cx: 0, cy: -21, r: 3.2, fill: css("--tomato")}, g);
  el("rect", {x: -13, y: -14, width: 26, height: 22, rx: 7, fill: css("--mustard"), stroke: ink, "stroke-width": 2.4}, g);
  el("circle", {cx: -5, cy: -4, r: 2.6, fill: ink}, g); el("circle", {cx: 5, cy: -4, r: 2.6, fill: ink}, g);
  el("path", {d: "M-4 3 Q0 6 4 3", stroke: ink, "stroke-width": 2, fill: "none", "stroke-linecap": "round"}, g);
  el("rect", {x: -9, y: 9, width: 18, height: 8, rx: 3, fill: ink}, g);
}

/* grid: row strings. o.cells/o.terminal: state -> cell; o.values/o.policy: per-state arrays.
   o.routes: [{cells, color, width, dash, offset}]; o.robotAt: cell; o.indices; o.scale */
function drawMaze(svg, grid, o = {}) {
  const R = grid.length, C = Math.max(...grid.map(r => r.length)), cell = o.cell || CELL, gap = o.gap ?? Math.max(1.5, cell * 0.06);
  const pad = o.indices ? cell * 0.42 : 0, W = pad + C * cell, H = pad + R * cell + (o.scale ? 40 : 0);
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`); svg.innerHTML = ""; svg.dataset.pad = pad; svg.dataset.cell = cell;
  const X = c => pad + c * cell, Y = r => pad + r * cell, cx = c => X(c) + cell / 2, cy = r => Y(r) + cell / 2, rad = cell * 0.16;
  const vmap = {}, pmap = {};
  let lo = 0, hi = 1;
  if (o.values && o.cells) {
    const live = o.values.filter((v, s) => !o.terminal[s] && v != null);
    if (live.length) { lo = Math.min(...live); hi = Math.max(...live); }
    o.values.forEach((v, s) => { if (!o.terminal[s] && v != null) vmap[o.cells[s].join(",")] = (v - lo) / ((hi - lo) || 1); });
  }
  if (o.policy && o.cells) o.policy.forEach((a, s) => { if (!o.terminal[s]) pmap[o.cells[s].join(",")] = a; });
  for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) {
    const ch = grid[r][c] || ".", x = X(c) + gap / 2, y = Y(r) + gap / 2, s = cell - gap, k = `${r},${c}`;
    if (ch === "#") { el("rect", {x, y, width: s, height: s, rx: rad, fill: css("--wall-edge")}, svg);
      el("rect", {x, y, width: s, height: s - cell * 0.1, rx: rad, fill: css("--wall")}, svg); continue; }
    let fill = css("--floor");
    if (ch === "G") fill = css("--leaf"); else if (ch === "T") fill = css("--trap"); else if (ch === "S") fill = css("--sky");
    else if (vmap[k] !== undefined) fill = heat(vmap[k]);
    el("rect", {x, y, width: s, height: s, rx: rad, fill}, svg);
    if (ch === "G") {
      el("line", {x1: cx(c) - cell * .12, y1: cy(r) + cell * .26, x2: cx(c) - cell * .12, y2: cy(r) - cell * .26, stroke: "#fff", "stroke-width": cell * .05, "stroke-linecap": "round"}, svg);
      el("path", {d: `M${cx(c) - cell * .12} ${cy(r) - cell * .26}L${cx(c) + cell * .22} ${cy(r) - cell * .14}L${cx(c) - cell * .12} ${cy(r) - cell * .02}Z`, fill: "#fff"}, svg);
    } else if (ch === "T") {
      const b = cy(r) + cell * .2, w = cell * .14;
      for (const dx of [-1, 0, 1]) el("path", {d: `M${cx(c) + dx * w * 1.6 - w * .7} ${b}L${cx(c) + dx * w * 1.6} ${b - cell * .34}L${cx(c) + dx * w * 1.6 + w * .7} ${b}Z`, fill: "#fff"}, svg);
    } else if (ch === "S" && !(o.robotAt && o.robotAt[0] === r && o.robotAt[1] === c)) {
      el("path", {d: `M${cx(c) - cell * .2} ${cy(r) + cell * .16}V${cy(r) - cell * .02}L${cx(c)} ${cy(r) - cell * .2}L${cx(c) + cell * .2} ${cy(r) - cell * .02}V${cy(r) + cell * .16}Z`, fill: "#fff"}, svg);
    }
  }
  if (o.indices) {
    const fs = cell * .2;
    for (let c = 0; c < C; c++) { const t = el("text", {x: cx(c), y: pad * .68, "text-anchor": "middle", "font-size": fs, fill: css("--ink-3"), class: "m"}, svg); t.textContent = c; }
    for (let r = 0; r < R; r++) { const t = el("text", {x: pad * .6, y: cy(r) + cell * .07, "text-anchor": "middle", "font-size": fs, fill: css("--ink-3"), class: "m"}, svg); t.textContent = r; }
  }
  for (const k in pmap) {
    const [r, c] = k.split(",").map(Number); if ((grid[r] || "")[c] !== ".") continue;
    const [dx, dy] = ARROW[pmap[k]], x = cx(c), y = cy(r), L = cell * .16;
    const col = vmap[k] !== undefined ? (vmap[k] > .6 ? "#FFFFFF" : "#1E2A3A") : css("--ink-3");
    el("path", {d: `M${x - dx * L - dy * L} ${y - dy * L + dx * L}L${x + dx * L} ${y + dy * L}L${x - dx * L + dy * L} ${y - dy * L - dx * L}`,
      stroke: col, "stroke-width": cell * .065, fill: "none", "stroke-linecap": "round", "stroke-linejoin": "round"}, svg);
  }
  for (const rt of o.routes || []) {
    if (!rt.cells || rt.cells.length < 2) continue;
    const off = (rt.offset || 0) * cell;
    el("polyline", {points: rt.cells.map(([r, c]) => `${cx(c) + off},${cy(r) + off}`).join(" "), fill: "none", stroke: rt.color,
      "stroke-width": cell * (rt.width || .085), "stroke-linecap": "round", "stroke-linejoin": "round",
      ...(rt.dash ? {"stroke-dasharray": `${cell * .02} ${cell * .12}`} : {})}, svg);
  }
  if (o.robotAt) robot(svg, cx(o.robotAt[1]), cy(o.robotAt[0]) + cell * .05, cell * .82);
  if (o.scale && o.values) {
    const y0 = pad + R * cell + 14, w = Math.min(C * cell * .6, 260), n = 48;
    for (let i = 0; i < n; i++) el("rect", {x: pad + i * w / n, y: y0, width: w / n + .5, height: 8, fill: heat(i / (n - 1))}, svg);
    [["far from the exit", "start", 0], ["close to the exit", "end", w]].forEach(([s, a, x]) => {
      const t = el("text", {x: pad + x, y: y0 + 24, "text-anchor": a, "font-size": 12, fill: css("--ink-2")}, svg); t.textContent = s; });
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
  routes: () => resultFresh() ? "Dotted line: the shortest safe route, worked out with the full map. Coloured lines: the route each robot learned on its own."
                              : "Dotted line: the shortest safe route, worked out with the full map. Train some robots to compare their routes.",
  moves: run => run ? `The move ${nameOf(run.algo)} picks in every square after training.` : "The move the perfect player makes from every square.",
  value: run => run ? `What ${nameOf(run.algo)} learned: greener squares are ones it expects to escape from quickly.`
                    : "Greener squares are closer to escaping for a perfect player. Arrows show the best move.",
  replay: run => (run ? `${nameOf(run.algo)} walking from the start with what it learned.` : "The perfect player walking from the start.") +
                 (S.maze && S.maze.slip > 0 ? " The floor is slippery, so this is one random walk." : ""),
};

function renderBoard() {
  stopReplay();
  const svg = $("maze"), grid = boardGrid(), run = inspectedRun(), m = S.maze;
  const o = {indices: S.detailed};
  let hint = "";
  if (!m) hint = S.mode === "draw" ? "Keep painting: the maze needs a start, a goal and a way between them." : "Fix the maze to see routes and moves.";
  else if (S.layer === "routes") {
    o.routes = [];
    if (resultFresh()) {
      const runs = S.result.runs.filter(r => r.seed === S.inspect.seed && !S.hidden.has(r.algo));
      runs.forEach((r, i) => o.routes.push({cells: r.path, color: css(colorOf(r.algo)), offset: (i - (runs.length - 1) / 2) * .085}));
    }
    o.routes.push({cells: m.optimal.path, color: css("--wall"), width: .05, dash: true});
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
    startReplay(run ? run.episode : m.optimal.episode, run ? css(colorOf(run.algo)) : css("--tomato"), o);
  }
  if (S.layer !== "replay" || !m) drawMaze(svg, grid, o);
  $("hint").textContent = hint;
  renderKey();
}

function renderKey() {
  const k = $("key"), m = S.maze;
  const base = `<span><i style="background:var(--sky)"></i>Start</span><span><i style="background:var(--leaf)"></i>Goal</span>` +
    `<span><i style="background:var(--trap)"></i>Trap</span><span><i style="background:var(--wall)"></i>Wall</span>`;
  if (S.layer !== "routes" || !m) { k.innerHTML = base; return; }
  let h = `<span><i class="ln" style="background:repeating-linear-gradient(90deg,var(--wall) 0 2px,transparent 2px 6px)"></i>Shortest route · ${m.optimal.steps}</span>`;
  if (resultFresh()) {
    h += S.result.runs.filter(r => r.seed === S.inspect.seed).map(r => `<label><input type="checkbox" data-a="${r.algo}" ${S.hidden.has(r.algo) ? "" : "checked"}
      style="accent-color:var(${colorOf(r.algo)})"><i class="ln" style="background:var(${colorOf(r.algo)})"></i>${esc(nameOf(r.algo))} · ${r.reached ? r.path.length - 1 : "no route"}</label>`).join("");
  }
  k.innerHTML = h;
  k.querySelectorAll("input").forEach(i => i.onchange = () => { i.checked ? S.hidden.delete(i.dataset.a) : S.hidden.add(i.dataset.a); renderBoard(); });
}

function startReplay(cells, color, o) {
  if (!cells || !cells.length) return;
  S.replay.i = 0;
  const tick = () => {
    const i = Math.min(S.replay.i, cells.length - 1);
    drawMaze($("maze"), boardGrid(), {...o, robotAt: cells[i], routes: [{cells: cells.slice(0, i + 1), color, width: .07}]});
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
  } catch (e) { if (seq === parseSeq) showStatus(false, ["Couldn't reach the MazeBench server."]); }
}

function showStatus(ok, lines, warnings = []) {
  const st = $("status");
  st.className = "status" + (ok ? "" : " bad");
  st.innerHTML = `<span class="dot" aria-hidden="true">${ok ? "✓" : "!"}</span><span>${lines[0]}` +
    (lines.length > 1 ? `<ul>${lines.slice(1).map(l => `<li>${esc(l)}</li>`).join("")}</ul>` : "") +
    (warnings.length ? `<ul class="warn">${warnings.map(w => `<li>${esc(w)}</li>`).join("")}</ul>` : "") + `</span>`;
}

function renderMazeInfo() {
  const r = S.parsed, m = S.maze, g = boardGrid();
  const title = S.title || "Your maze";
  const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
  const sub = m ? [`${m.rows} × ${m.cols}`, plural(m.n_traps, "trap"), m.n_goals > 1 ? plural(m.n_goals, "goal") : null,
    m.slip > 0 ? `slippery ${m.slip.toFixed(2)}` : null].filter(Boolean).join(" · ") : g ? `${g.length} × ${g[0].length}` : "";
  $("mazeTitle").innerHTML = `${esc(title)}<small id="mazeSub">${esc(sub)}</small>`;
  $("mazeFacts").textContent = m ? `${m.cells.length} states · γ ${m.gamma} · T ${m.max_steps}` : "";
  if (m) {
    const cost = m.optimal.cost != null && m.optimal.cost !== m.optimal.steps ? ` (cost ${fx(m.optimal.cost, 1)})` : "";
    showStatus(true, [`Looks good. The shortest safe route is <b>${m.optimal.steps} steps</b>${cost}.`], r.warnings || []);
  } else if (r) showStatus(false, ["Not ready yet:", ...r.errors], r.warnings || []);
  // slip: a JSON maze sets its own
  const json = r && r.json, sl = $("slip");
  sl.disabled = !!json;
  if (json && m) { sl.value = m.slip; $("slipVal").textContent = m.slip.toFixed(2); }
  else if (!json) { sl.value = S.slip; $("slipVal").textContent = S.slip.toFixed(2); }
  $("slipNote").textContent = json ? "Set by the JSON maze file." : "On a slippery floor a move can slide sideways, so careful routes away from traps pay off.";
}

function renderThumbs() {
  const box = $("thumbs"); box.innerHTML = "";
  for (const ex of S.cfg.examples) {
    const b = document.createElement("button");
    b.className = "thumb"; b.dataset.file = ex.file; b.setAttribute("aria-pressed", S.example === ex.file);
    b.innerHTML = `<svg aria-hidden="true"></svg><b>${esc(ex.label)}</b><small>${ex.rows}×${ex.cols}${ex.slip > 0 ? " · slippery" : ""}</small>`;
    box.appendChild(b);
    drawMaze(b.querySelector("svg"), ex.grid, {cell: 10, gap: 1.2});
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
  drawMaze($("maze"), S.preview, {indices: S.detailed});
  return true;
}

// --------------------------------------------------------------------------- learners & training
function renderLearners() {
  const box = $("learners");
  box.innerHTML = S.cfg.agents.filter(a => S.showAll || S.on.has(a.key) || ["q_learning", "sarsa", "expected_sarsa", "dyna_q"].includes(a.key))
    .map(a => `<div class="learner"><span class="sw" style="background:var(${colorOf(a.key)})"></span>
      <b>${esc(a.name)}<span class="mono detail-only">${a.key}</span></b>
      <button class="tog" role="switch" aria-checked="${S.on.has(a.key)}" aria-label="${esc(a.name)}" data-k="${a.key}"></button><p>${esc(a.desc)}</p></div>`).join("");
  box.querySelectorAll(".tog").forEach(t => t.onclick = () => { S.on.has(t.dataset.k) ? S.on.delete(t.dataset.k) : S.on.add(t.dataset.k); renderLearners(); renderGoNote(); });
  $("nsel").textContent = `${S.on.size} of ${S.cfg.agents.length}`;
  $("moreBtn").textContent = S.showAll ? "Show fewer" : `Show all ${S.cfg.agents.length} learners`;
  $("presets").innerHTML = "Quick pick: " + Object.keys(S.cfg.presets).map(p => `<button class="linkbtn" data-p="${esc(p)}">${esc(p)}</button>`).join(" · ");
  $("presets").querySelectorAll("button").forEach(b => b.onclick = () => {
    S.on = new Set(S.cfg.presets[b.dataset.p]); if (S.cfg.presets[b.dataset.p].length > 4) S.showAll = true; renderLearners(); renderGoNote(); });
}

function renderTraining() {
  const L = S.cfg.limits;
  $("seedVal").textContent = S.seeds; $("seedMinus").disabled = S.seeds <= 1; $("seedPlus").disabled = S.seeds >= L.max_seeds;
  const opts = [["Short", 10000], ["Medium", 30000], ["Long", 100000]];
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
  let txt = n ? `${n} learner${n === 1 ? "" : "s"} × ${S.seeds} tr${S.seeds === 1 ? "y" : "ies"} = ${runs} training run${runs === 1 ? "" : "s"}` : "Switch on at least one learner.";
  if (n && overhead != null && [...S.on].every(a => rates[a] != null)) {   // only from runs measured on this server
    const work = [...S.on].reduce((t, a) => t + rates[a] * S.envSteps * S.seeds, 0);
    const secs = overhead + work / Math.max(1, Math.min(S.cfg.limits.workers_per_job, runs));
    txt += ` · about ${secs < 10 ? Math.max(1, Math.round(secs)) : Math.round(secs / 5) * 5} s, judging by earlier runs`;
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
    $("start").disabled = true; $("start").querySelector("span").textContent = "Training…";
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
  $("lanes").innerHTML = job.algos.map(a => { const f = (st.per_algo[a] || 0) / st.n_seeds;
    return `<div class="lane"><span>${esc(nameOf(a))}</span><div class="track"><i style="width:${f * 100}%;background:color-mix(in srgb, var(${colorOf(a)}) 35%, transparent)"></i>` +
      `<b style="left:${f * 100}%;background:var(${colorOf(a)})"></b></div><span class="num">${f >= 1 ? "done" : `${st.per_algo[a] || 0}/${st.n_seeds}`}</span></div>`; }).join("");
  $("log").textContent = st.log.map(([t, m]) => `${t.toFixed(1).padStart(6)} s  done  ${m}`).join("\n") || "starting…";
  if (st.status === "queued") $("goNote").textContent = `Waiting in line (position ${st.position})…`;
  else if (st.status === "running") $("goNote").textContent = `Training… ${st.done} of ${st.total} runs done · ${st.elapsed.toFixed(0)} s`;
  if (st.status === "queued" || st.status === "running") { setTimeout(poll, 600); return; }
  S.job = null; $("start").disabled = false; $("start").querySelector("span").textContent = "Start training";
  if (st.status === "failed") { showRunError([`The run failed: ${st.error}`]); renderGoNote(); return; }
  const res = await api(`/api/jobs/${job.id}/result`);
  res.job_id = job.id;
  S.result = res; S.resultKey = mazeKey(res.maze); S.cfg.timing = res.timing; S.hidden = new Set();
  S.inspect = {algo: res.best.algo, seed: res.best.seed};
  $("goNote").textContent = `Done in ${res.seconds.toFixed(1)} s. Results are below the maze.`;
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
  const routeLen = bestRun.reached ? bestRun.path.length - 1 : null;
  $("facts").innerHTML = [
    ["Shortest safe route", `<span class="num">${opt.steps}</span> steps`, "worked out with the full map"],
    [`${esc(nameOf(R.best.algo))}'s route`, routeLen == null ? "no route yet" : `<span class="num">${routeLen}</span> steps`,
      routeLen == null ? `try ${R.best.seed + 1} doesn't reach the goal` : routeLen === opt.steps ? `as short as possible (try ${R.best.seed + 1})` : `${routeLen - opt.steps} longer than the shortest (try ${R.best.seed + 1})`],
    ["Training time", `<span class="num">${R.seconds.toFixed(1)}</span> s`, `${R.runs.length} training runs · ${fmtInt(R.env_steps)} steps each`],
  ].map(([a, b, c]) => `<div class="fact"><span>${a}</span><b>${b}</b><small>${c}</small></div>`).join("");

  // leaderboard
  const reach = sum.filter(r => r.seeds_reaching_95 > 0).map(r => r.steps_to_95_mean), maxNeed = Math.max(R.env_steps, ...reach);
  $("ranking").innerHTML = sum.map(r => {
    const p = r.seeds_optimal_path, g = r.seeds_reaching_goal;
    const route = p === n ? "found the shortest route every try" : p > 0 ? `found the shortest route in ${p} of ${n} tries`
      : g > 0 ? `found a route in ${g} of ${n} tries, but not the shortest` : "hasn't found a way to the goal yet";
    const k = r.seeds_reaching_95;
    return `<div class="rowr"><span class="place ${r.rank === 1 ? "p1" : ""}">${r.rank}</span>
      <div class="who"><b><i style="background:var(${colorOf(r.algo)})"></i>${esc(nameOf(r.algo))}</b><small>${route}</small></div>
      <div class="stat">Reaches goal<br><b>${pct(r.success_prob_mean)}</b> <span class="ci detail-only">[${fx(r.success_prob_ci_low, 2)}, ${fx(r.success_prob_ci_high, 2)}]</span></div>
      <div class="stat">Practice needed <span class="ci detail-only">(${k}/${n} seeds)</span><br>${k ? `<b>${fmtInt(r.steps_to_95_mean)}</b> steps` : `<b>not reliable yet</b>`}
        <div class="pbar"><i style="width:${k ? r.steps_to_95_mean / maxNeed * 100 : 0}%;background:var(${colorOf(r.algo)})"></i></div></div></div>`;
  }).join("") + `<p class="tbl-note simple-only" style="margin:0 0 8px">“Practice needed” is how many steps it took until the robot reached the goal at least 95% of the time. Switch to <b>Detailed</b> for confidence intervals, regret and trap risk.` +
    (opt.success_prob < 0.95 ? ` On this maze even a perfect player stays below 95%, so “not reliable yet” is expected; compare “Reaches goal” with the perfect player's ${pct(opt.success_prob)} instead.` : "") + `</p>`;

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
  $("dlZip").href = `/api/jobs/${R.job_id}/report.zip`; $("dlPolicy").href = `/api/jobs/${R.job_id}/best_policy.json`;
}

function chart(svg, {series, ref, refLabel, symlog, pctAxis}) {
  svg.innerHTML = "";
  const W = Math.round(Math.max(320, Math.min(640, svg.clientWidth || 480))), H = Math.round(Math.max(220, W * .52));
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const m = {l: 44, r: 118, t: 18, b: 30}, iw = W - m.l - m.r, ih = H - m.t - m.b;
  const xMax = Math.max(1, ...series.flatMap(s => s.x));
  let yMax = pctAxis ? 1 : Math.max(1, ...series.flatMap(s => s.hi.filter(v => v != null)));
  const ticks = pctAxis ? [0, .5, 1] : symlog ? [0, 1, 10, 100, 1000, 10000].filter(t => t <= yMax * 1.01) : [0, yMax / 2, yMax];
  if (symlog) yMax = Math.max(yMax, ticks[ticks.length - 1]);
  const f = symlog ? v => Math.log10(1 + Math.max(0, v)) : v => v;
  const X = x => m.l + iw * x / xMax, Y = y => m.t + ih * (1 - f(y) / f(yMax));
  for (const y of ticks) {
    el("line", {x1: m.l, x2: m.l + iw, y1: Y(y), y2: Y(y), stroke: css("--line"), "stroke-dasharray": y ? "3 4" : ""}, svg);
    const t = el("text", {x: m.l - 8, y: Y(y) + 4, "text-anchor": "end", "font-size": 11.5, fill: css("--ink-3"), class: "m"}, svg);
    t.textContent = pctAxis ? `${Math.round(y * 100)}%` : fmtSteps(y);
  }
  for (const x of [0, xMax / 2, xMax]) { const t = el("text", {x: X(x), y: H - 8, "text-anchor": x ? (x === xMax ? "end" : "middle") : "start", "font-size": 11.5, fill: css("--ink-3"), class: "m"}, svg);
    t.textContent = x === xMax ? `${fmtSteps(x)} steps` : fmtSteps(x); }
  if (ref != null) {
    el("line", {x1: m.l, x2: m.l + iw, y1: Y(ref), y2: Y(ref), stroke: css("--ink-2"), "stroke-width": 1.2, "stroke-dasharray": "6 4"}, svg);
    const t = el("text", {x: m.l + iw - 2, y: Y(ref) - 6, "text-anchor": "end", "font-size": 11.5, fill: css("--ink-2")}, svg); t.textContent = refLabel;
  }
  const step = pts => pts.map(([x, y], i) => i ? `H${x.toFixed(1)}V${y.toFixed(1)}` : `M${x.toFixed(1)} ${y.toFixed(1)}`).join("");
  const ends = [];
  for (const s of series) {
    const idx = s.x.map((_, i) => i).filter(i => s.mean[i] != null);
    if (!idx.length) continue;
    const col = css(s.color), P = idx.map(i => [X(s.x[i]), Y(s.mean[i])]);
    const up = idx.map(i => [X(s.x[i]), Y(s.hi[i] ?? s.mean[i])]), dn = idx.map(i => [X(s.x[i]), Y(s.lo[i] ?? s.mean[i])]);
    const back = dn.slice().reverse().map(([x, y], i, a) => i ? `V${y.toFixed(1)}H${x.toFixed(1)}` : `L${x.toFixed(1)} ${y.toFixed(1)}`).join("");
    el("path", {d: step(up) + back + "Z", fill: col, opacity: .14}, svg);
    el("path", {d: step(P), stroke: col, "stroke-width": 2.6, fill: "none", "stroke-linejoin": "round", "stroke-linecap": "round"}, svg);
    const last = P[P.length - 1]; el("circle", {cx: last[0], cy: last[1], r: 3.5, fill: col}, svg);
    ends.push({y: last[1], name: s.name, col});
  }
  ends.sort((a, b) => a.y - b.y); for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 15);
  const over = ends.length ? ends[ends.length - 1].y - (m.t + ih) : 0; if (over > 0) ends.forEach(e => e.y -= over);
  for (const e of ends) { const t = el("text", {x: m.l + iw + 8, y: e.y + 4, "font-size": 12.5, "font-weight": 700, fill: e.col}, svg); t.textContent = e.name; }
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
  $("vLearnedTitle").textContent = `${nameOf(algo)}'s map after training (try ${run.seed + 1})`;
  $("vLearnedEmpty").hidden = run.values != null; $("vLearned").style.display = run.values != null ? "" : "none";
  if (run.values != null) drawMaze($("vLearned"), m.grid, {cell: 40, cells: m.cells, terminal: m.terminal, values: run.values, policy: run.policy, scale: true});
  drawMaze($("vOpt"), m.grid, {cell: 40, cells: m.cells, terminal: m.terminal, values: m.optimal.V, policy: m.optimal.policy, scale: true});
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
  renderBoard(); renderInspect();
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
  try { S.cfg = await api("/api/config"); }
  catch (e) { showStatus(false, ["Couldn't reach the MazeBench server. Is <span class=\"mono\">mazebench app</span> still running?"]); return; }
  const L = S.cfg.limits;
  S.seeds = Math.min(3, L.max_seeds); S.envSteps = Math.min(30000, L.max_env_steps); S.tuned = S.cfg.tuned_available;
  $("gSize").max = L.max_rows; $("bRows").max = L.max_rows; $("bCols").max = L.max_cols;
  setView(localStorage.getItem("mb-view") || "simple");
  renderThumbs(); renderLearners(); renderTraining(); renderGoNote();
  const ex = S.cfg.examples[0];
  setText(ex.text, {name: ex.name, title: ex.label, example: ex.file});
}
init();

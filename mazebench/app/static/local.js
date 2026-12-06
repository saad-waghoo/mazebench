/* MazeBench without a server (the static build made by `mazebench site`). It stands in for the HTTP API
   of server.py: app.js calls MB_LOCAL.api(path, body) and gets the same JSON back, computed by the same
   Python (mazebench/app/core.py via browser.py) running in web workers with Pyodide.

   One main worker answers everything except training. Training runs, one (algorithm, seed) each, are
   shared out to a few training workers, started on the first run and kept for the next. */
"use strict";
(() => {
  const FILES = {bundle: new URL("mazebench.zip", location.href).href,
                 wheels: (window.MB_WHEELS || []).map(w => new URL(w, location.href).href)};
  const cores = navigator.hardwareConcurrency || 2;
  const lowMemory = navigator.deviceMemory && navigator.deviceMemory <= 4;
  const N_TRAIN = Math.max(1, Math.min(lowMemory ? 2 : 4, cores - 1));

  class Py {
    constructor(role) {
      this.w = new Worker("py-worker.js", {type: "module"}); this.seq = 0; this.wait = new Map();
      this.w.onmessage = ({data}) => { const p = this.wait.get(data.id); this.wait.delete(data.id);
        data.ok ? p.resolve(data.value) : p.reject(new Error(data.error)); };
      this.w.onerror = e => { for (const p of this.wait.values()) p.reject(new Error(e.message || "worker failed")); this.wait.clear(); };
      this.ready = this.call("boot", [role, FILES]);
    }
    call(fn, args = [], transfer = []) {
      return new Promise((resolve, reject) => { const id = ++this.seq; this.wait.set(id, {resolve, reject});
        this.w.postMessage({id, fn, args}, transfer); });
    }
  }

  const main = new Py("main");
  const mainReady = main.ready.then(() => main.call("set_workers", [N_TRAIN]));
  let trainers = null;
  const jobs = new Map();
  let nextId = 0;

  const fail = errs => { throw Object.assign(new Error(errs[0]), {errors: errs}); };
  async function ask(fn, args) {
    await mainReady;
    const data = JSON.parse(await main.call(fn, args));
    if (data && data.__errors__) fail(data.__errors__);
    return data;
  }

  async function runJob(job, n) {
    try {
      trainers = trainers || Array.from({length: N_TRAIN}, () => new Py("train"));
      const pool = trainers.slice(0, Math.min(N_TRAIN, n));
      await Promise.all(pool.map(t => t.ready));
      job.started = performance.now();
      const outs = new Array(n); let next = 0;
      await Promise.all(pool.map(async t => {
        while (next < n) {
          const i = next++;
          const task = await main.call("task", [job.id, i]);
          outs[i] = await t.call("train", [task], [task.buffer]);
          job.log.push([(performance.now() - job.started) / 1000, job.runs[i]]);
        }
      }));
      const seconds = (performance.now() - job.started) / 1000;
      const res = JSON.parse(await main.call("finish", [job.id, outs, seconds, pool.length]));
      if (res.__errors__) fail(res.__errors__);
      job.finished = performance.now(); job.result = res; job.status = "done";
    } catch (e) {
      job.finished = performance.now(); job.status = "failed"; job.error = e.message;
      main.call("drop", [job.id]).catch(() => {});
    }
  }

  function status(job) {
    const per_algo = Object.fromEntries(job.algos.map(a => [a, 0]));
    for (const [, m] of job.log) { const a = m.split(" seed ")[0]; per_algo[a] = (per_algo[a] || 0) + 1; }
    const now = job.finished || performance.now();
    return {status: job.status, done: job.log.length, total: job.runs.length, position: 0,
            elapsed: job.started ? (now - job.started) / 1000 : 0, per_algo, n_seeds: job.n_seeds, error: job.error,
            log: job.log.map(([t, m]) => [Math.round(t * 10) / 10, m])};
  }

  async function api(path, body) {
    if (path === "/api/config") return ask("config", []);
    if (path === "/api/maze") return ask("maze", [JSON.stringify(body)]);
    if (path === "/api/generate") return ask("generate", [JSON.stringify(body)]);
    if (path === "/api/run") {
      if ([...jobs.values()].some(j => j.status === "running")) fail(["A run is already training in this tab."]);
      const id = `b${++nextId}`;
      const plan = await ask("plan", [id, JSON.stringify(body)]);
      const job = {id, algos: body.algos, n_seeds: body.n_seeds, runs: plan.runs, log: [], status: "running",
                   started: 0, finished: 0, error: "", result: null};
      jobs.clear(); jobs.set(id, job);   // only the latest job is kept, like its result in Python
      runJob(job, plan.runs.length);
      return {job_id: id, total: plan.runs.length};
    }
    const m = path.match(/^\/api\/jobs\/([^/]+)(\/result)?$/);
    const job = m && jobs.get(m[1]);
    if (!job) fail(["unknown job"]);
    if (!m[2]) return status(job);
    if (job.status !== "done") fail([`job is ${job.status}`]);
    return job.result;
  }

  async function download(kind, jobId) {
    await mainReady;
    const [bytes, name] = await Promise.all([main.call(kind === "zip" ? "report_zip" : "best_policy", [jobId]),
                                             main.call("file_name", [jobId, kind])]);
    const url = URL.createObjectURL(new Blob([bytes], {type: kind === "zip" ? "application/zip" : "application/json"}));
    const a = Object.assign(document.createElement("a"), {href: url, download: name});
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  }

  window.MB_LOCAL = {api, download, workers: N_TRAIN};
})();

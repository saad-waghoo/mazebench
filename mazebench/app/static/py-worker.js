/* One Pyodide (Python in WebAssembly) web worker for the static build. local.js starts one "main" worker
   and a few "train" workers. Messages in: {id, fn, args}. Messages out: {id, ok, value | error}.
   Each call runs a function of mazebench/app/browser.py; strings come back as strings, bytes as Uint8Array. */
import {loadPyodide} from "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.mjs";   // a module worker

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";

let mod = null;

async function boot(role, files) {
  const py = await loadPyodide({indexURL: PYODIDE});
  // matplotlib (report figures) only in the main worker; training needs numpy, pandas and gymnasium
  const pkgs = ["numpy", "pandas", "pyyaml", "cloudpickle", "typing-extensions", "micropip"];
  await py.loadPackage(role === "main" ? [...pkgs, "matplotlib"] : pkgs);
  await py.pyimport("micropip").install(files.wheels, {deps: false});   // gymnasium, shipped with the site
  const zip = await (await fetch(files.bundle)).arrayBuffer();           // the mazebench package, configs, examples
  py.unpackArchive(zip, "zip", {extractDir: "/home/pyodide/mb"});
  py.runPython("import sys; sys.path.insert(0, '/home/pyodide/mb')");
  mod = py.pyimport("mazebench.app.browser");
  return true;
}

function out(v) {
  if (v && typeof v === "object" && typeof v.getBuffer === "function") {   // Python bytes -> Uint8Array copy
    const b = v.getBuffer("u8"); const copy = b.data.slice(); b.release(); v.destroy(); return copy;
  }
  if (v && typeof v === "object" && typeof v.destroy === "function") v.destroy();
  return v === undefined ? null : v;
}

self.onmessage = async ({data: {id, fn, args}}) => {
  try {
    const value = fn === "boot" ? await boot(...args) : out(mod[fn](...args));
    const transfer = value instanceof Uint8Array ? [value.buffer] : [];
    self.postMessage({id, ok: true, value}, transfer);
  } catch (e) {
    self.postMessage({id, ok: false, error: String(e && e.message || e).trim().split("\n").filter(l => l && !l.startsWith("See https:")).slice(-1)[0]});
  }
};

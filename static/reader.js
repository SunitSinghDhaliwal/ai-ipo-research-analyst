/*
 * Reads a prospectus on the visitor's device, in a background worker.
 * Runs the project's own Python (api/ipo_core) with PyMuPDF on Pyodide, so an
 * uploaded filing goes through the same code as the filings shipped with the app.
 */
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.29.0/full/";
let ready;

async function start() {
  importScripts(PYODIDE + "pyodide.js");
  const [py, res] = await Promise.all([loadPyodide({ indexURL: PYODIDE }), fetch("/api/reader")]);
  if (!res.ok) throw new Error("The PDF reader could not be loaded.");
  await py.loadPackage("pymupdf");
  const { files } = await res.json();
  py.FS.mkdirTree("/app/ipo_core");
  for (const [name, source] of Object.entries(files)) py.FS.writeFile("/app/" + name, source);
  py.runPython(`
import sys, json
sys.path.insert(0, "/app")
from ipo_core.reader import read_pdf, UnreadableFiling

def read(data, report):
    try:
        return json.dumps({"filing": read_pdf(data.to_bytes(), report)}, ensure_ascii=False)
    except UnreadableFiling as e:
        return json.dumps({"problem": str(e)})
`);
  return py;
}

onmessage = async ({ data }) => {
  try {
    postMessage({ stage: "start" });
    ready = ready || start();
    const py = await ready;
    const read = py.globals.get("read");
    const out = JSON.parse(read(new Uint8Array(data), (stage, share) => postMessage({ stage, share })));
    postMessage(out.problem ? { stage: "problem", message: out.problem } : { stage: "done", filing: out.filing });
  } catch (err) {
    ready = undefined;
    console.error(err);
    const memory = /memory|allocat/i.test(String(err));
    postMessage({ stage: "problem", message: memory
      ? "This device ran out of memory while reading the PDF. Try a computer with other tabs closed."
      : "The PDF reader couldn't start or finish. Check your connection, reload the page and try again." });
  }
};

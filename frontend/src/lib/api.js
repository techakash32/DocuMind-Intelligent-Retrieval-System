import { useEffect, useState, useCallback } from "react";

const SETTINGS_KEY = "documind.settings";
const STATS_KEY = "documind.stats";

const DEFAULTS = {
  apiUrl: import.meta.env.VITE_API_URL || "/api",
  apiKey: "",
  k: 5,
  workspace: "Beyond Tech",
  userName: "Beyond Tech",
};

function read(key, fallback) {
  try {
    const raw = localStorage.getItem(key);
    return raw ? { ...fallback, ...JSON.parse(raw) } : { ...fallback };
  } catch {
    return { ...fallback };
  }
}

function write(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    /* storage unavailable: settings simply won't persist */
  }
}

export const getSettings = () => read(SETTINGS_KEY, DEFAULTS);
export const saveSettings = (s) => write(SETTINGS_KEY, s);
export const resetSettings = () => {
  try {
    localStorage.removeItem(SETTINGS_KEY);
    localStorage.removeItem(STATS_KEY);
  } catch {
    /* ignore */
  }
};

export const getStats = () => read(STATS_KEY, { questions: 0, totalSeconds: 0 });
function recordQuestion(seconds) {
  const s = getStats();
  write(STATS_KEY, { questions: s.questions + 1, totalSeconds: s.totalSeconds + seconds });
}

function headers(s) {
  const h = { "Content-Type": "application/json" };
  if (s.apiKey) h["X-API-Key"] = s.apiKey;
  return h;
}

export async function checkHealth(timeoutMs = 3000) {
  const s = getSettings();
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const r = await fetch(`${s.apiUrl}/health`, { signal: ctrl.signal });
    if (!r.ok) return false;
    const j = await r.json();
    return j.status === "ok";
  } catch {
    return false;
  } finally {
    clearTimeout(t);
  }
}

/** POST /chat. Returns the backend Answer dict; throws Error with a readable message. */
export async function ask(question) {
  const s = getSettings();
  const started = performance.now();
  let r;
  try {
    r = await fetch(`${s.apiUrl}/chat`, {
      method: "POST",
      headers: headers(s),
      body: JSON.stringify({ question, k: Number(s.k) || 5 }),
    });
  } catch {
    throw new Error("Could not reach the DocuMind backend.");
  }
  if (!r.ok) {
    let detail = `${r.status} ${r.statusText}`;
    try {
      detail = (await r.json()).detail || detail;
    } catch {
      /* non-JSON error body */
    }
    if (r.status === 401) detail = "The backend rejected the API key. Check Settings.";
    if (r.status === 503) detail = "No index is loaded yet. Run `documind ingest <folder>` first.";
    throw new Error(detail);
  }
  const body = await r.json();
  const wall = (performance.now() - started) / 1000;
  recordQuestion(wall);
  return { ...body, wallSeconds: wall };
}

async function apiError(r, fallback) {
  try {
    const j = await r.json();
    const d = j.detail;
    if (typeof d === "string") return d;
    if (d?.rejected?.length) return d.rejected.map((x) => `${x.file}: ${x.reason}`).join("\n");
    if (d?.message) return d.message;
  } catch {
    /* non-JSON body */
  }
  return r.status === 401 ? "The backend rejected the API key. Check Settings." : fallback;
}

/** GET /documents: uploaded files, index status and the background re-index job. */
export async function getLibrary() {
  const s = getSettings();
  const r = await fetch(`${s.apiUrl}/documents`, { headers: headers(s) });
  if (!r.ok) throw new Error(await apiError(r, `Could not load documents (${r.status}).`));
  return r.json();
}

/** POST /upload with progress (fetch cannot report upload progress, XHR can). Resolves {saved, rejected}. */
export function uploadFiles(files, onProgress) {
  const s = getSettings();
  return new Promise((resolve, reject) => {
    const form = new FormData();
    for (const f of files) form.append("files", f);
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${s.apiUrl}/upload`);
    if (s.apiKey) xhr.setRequestHeader("X-API-Key", s.apiKey);
    xhr.upload.onprogress = (e) => e.lengthComputable && onProgress?.(e.loaded / e.total);
    xhr.onerror = () => reject(new Error("Could not reach the DocuMind backend."));
    xhr.onload = () => {
      let body = {};
      try {
        body = JSON.parse(xhr.responseText);
      } catch {
        /* keep empty */
      }
      if (xhr.status >= 200 && xhr.status < 300) return resolve(body);
      const d = body.detail;
      let msg = typeof d === "string" ? d : d?.rejected?.map((x) => `${x.file}: ${x.reason}`).join("\n") || `Upload failed (${xhr.status}).`;
      if (xhr.status === 401) msg = "The backend rejected the API key. Check Settings.";
      reject(new Error(msg));
    };
    xhr.send(form);
  });
}

export async function reindex() {
  const s = getSettings();
  const r = await fetch(`${s.apiUrl}/reindex`, { method: "POST", headers: headers(s) });
  if (!r.ok) throw new Error(await apiError(r, "Could not start re-indexing."));
}

export async function deleteDocument(name) {
  const s = getSettings();
  const r = await fetch(`${s.apiUrl}/documents/${encodeURIComponent(name)}`, { method: "DELETE", headers: headers(s) });
  if (!r.ok) throw new Error(await apiError(r, `Could not delete ${name}.`));
}

/** Library state, refreshed every few seconds (fast while the index is rebuilding). */
export function useLibrary(connected) {
  const [lib, setLib] = useState(null);
  const [error, setError] = useState("");
  const reload = useCallback(async () => {
    if (!connected) return;
    try {
      setLib(await getLibrary());
      setError("");
    } catch (e) {
      setError(e.message);
    }
  }, [connected]);
  useEffect(() => {
    if (!connected) {
      setLib(null);
      return undefined;
    }
    reload();
    const running = lib?.job?.state === "running";
    const id = setInterval(reload, running ? 1500 : 15000);
    return () => clearInterval(id);
  }, [connected, reload, lib?.job?.state]);
  return { lib, error, reload };
}

/** Polls /health. status: "checking" | "connected" | "demo". */
export function useBackend(intervalMs = 15000) {
  const [status, setStatus] = useState("checking");
  const refresh = useCallback(async () => {
    setStatus((await checkHealth()) ? "connected" : "demo");
  }, []);
  useEffect(() => {
    refresh();
    const id = setInterval(refresh, intervalMs);
    return () => clearInterval(id);
  }, [refresh, intervalMs]);
  return { status, refresh };
}

/** Canned answer used only when the backend is unreachable (clearly labelled in the UI). */
export function demoAnswer(question) {
  return {
    question,
    answer: "Revenue increased 18% to $42.6M, primarily driven by enterprise accounts and recurring platform usage. [1]",
    abstained: false,
    abstain_reason: "",
    citations: [{ n: 1, chunk_id: "demo-1", doc: "Annual_Report.pdf", page: 12, label: "Annual_Report.pdf · p.12" }],
    warnings: [],
    gate_score: 0.91,
    timings: { generate_s: 1.2 },
    wallSeconds: 1.2,
    demo: true,
  };
}

export const SAMPLE_DOCS = [
  { name: "Annual_Report.pdf", kind: "PDF", pages: 64, chunks: 1842, updated: "Sample" },
  { name: "Product_Handbook.docx", kind: "DOCX", pages: 38, chunks: 1260, updated: "Sample" },
  { name: "Security_Policy.md", kind: "MD", pages: 12, chunks: 1179, updated: "Sample" },
];

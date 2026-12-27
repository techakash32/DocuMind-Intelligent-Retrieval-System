import { useEffect, useRef, useState } from "react";
import { Link, useOutletContext } from "react-router-dom";
import { FileText, Loader2, MessageCircle, Trash2, UploadCloud, AlertTriangle, CheckCircle2 } from "lucide-react";
import { SAMPLE_DOCS, deleteDocument, reindex, uploadFiles } from "../lib/api.js";

const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
const fmtSize = (b) => (b >= 1048576 ? `${(b / 1048576).toFixed(1)} MB` : `${Math.max(1, Math.round(b / 1024))} KB`);

export default function Documents() {
  const { status, library } = useOutletContext();
  const { lib, error, reload } = library;
  const connected = status === "connected";
  const inputRef = useRef(null);
  const [drag, setDrag] = useState(false);
  const [progress, setProgress] = useState(null); // 0..1 while uploading
  const [msg, setMsg] = useState({ kind: "", text: "" });

  const job = lib?.job;
  const indexing = job?.state === "running";
  const busy = progress !== null || indexing;
  // When a re-index finishes, replace the transient "Indexing now…" message with the job's own status line below.
  const wasIndexing = useRef(false);
  useEffect(() => {
    if (wasIndexing.current && !indexing) setMsg((m) => (m.kind === "ok" ? { kind: "", text: "" } : m));
    wasIndexing.current = indexing;
  }, [indexing]);

  const accept = (lib?.allowed || [".pdf", ".docx", ".md", ".png", ".jpg"]).join(",");
  const docs = connected ? lib?.documents || [] : [];
  const replacing = connected && lib?.index && !lib.index.managed;

  async function send(fileList) {
    const files = Array.from(fileList || []);
    if (!files.length || busy || !connected) return;
    const tooBig = files.find((f) => lib && f.size > lib.max_upload_mb * 1048576);
    if (tooBig) return setMsg({ kind: "error", text: `${tooBig.name} is larger than ${lib.max_upload_mb} MB.` });
    setMsg({ kind: "", text: "" });
    setProgress(0);
    try {
      const res = await uploadFiles(files, setProgress);
      const skipped = res.rejected?.length ? ` Skipped: ${res.rejected.map((r) => r.file).join(", ")}.` : "";
      setMsg({ kind: "ok", text: `Uploaded ${res.saved.length} file${res.saved.length > 1 ? "s" : ""}. Indexing now…${skipped}` });
    } catch (e) {
      setMsg({ kind: "error", text: e.message });
    } finally {
      setProgress(null);
      if (inputRef.current) inputRef.current.value = "";
      reload();
    }
  }

  async function remove(name) {
    if (busy || !window.confirm(`Remove ${name} from the library?`)) return;
    try {
      await deleteDocument(name);
      setMsg({ kind: "ok", text: `Removed ${name}. Re-indexing…` });
    } catch (e) {
      setMsg({ kind: "error", text: e.message });
    }
    reload();
  }

  async function rescan() {
    try {
      setMsg({ kind: "ok", text: "Re-scanning documents…" });
      await reindex();
    } catch (e) {
      setMsg({ kind: "error", text: e.message });
    }
    reload();
  }

  const unreadable = docs.filter((d) => d.readable === false && !indexing);
  const ready = connected && !indexing && lib?.index && docs.length > 0;

  return (
    <>
      <div className="page-head">
        <div>
          <div className="mono-label eyebrow-plain">WORKSPACE / 02</div>
          <h1 className="h1">Documents</h1>
        </div>
        {ready && (
          <Link to="/app/chat" className="btn soft">
            Ask your documents <MessageCircle size={16} />
          </Link>
        )}
      </div>

      <section className="panel">
        <div className="panel-top">
          <span className="mono-label tiny">UPLOAD</span>
          <span className="mono-label tiny muted">
            {connected && lib ? `PDF, DOCX, Markdown, images · up to ${lib.max_upload_mb} MB each` : "backend offline"}
          </span>
        </div>

        <div
          className={`dropzone ${drag ? "drag" : ""} ${!connected || busy ? "disabled" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            if (connected && !busy) setDrag(true);
          }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDrag(false);
            send(e.dataTransfer.files);
          }}
          onClick={() => connected && !busy && inputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && connected && !busy && inputRef.current?.click()}
          aria-label="Upload documents"
        >
          <input ref={inputRef} type="file" multiple accept={accept} hidden onChange={(e) => send(e.target.files)} />
          <span className="icon-box lg">{busy ? <Loader2 size={20} className="spin" /> : <UploadCloud size={20} />}</span>
          {progress !== null ? (
            <>
              <strong>Uploading… {Math.round(progress * 100)}%</strong>
              <div className="bar">
                <i style={{ width: `${progress * 100}%` }} />
              </div>
            </>
          ) : indexing ? (
            <>
              <strong>Indexing your documents…</strong>
              <span className="muted small-text">{job.message || "Working"}</span>
              <div className="bar indeterminate">
                <i />
              </div>
            </>
          ) : connected ? (
            <>
              <strong>Drop files here, or click to browse</strong>
              <span className="muted small-text">They are indexed on the server and become searchable in DocuMind AI.</span>
            </>
          ) : (
            <>
              <strong>Start the backend to upload documents</strong>
              <span className="muted small-text">
                Run <code>documind serve</code>, then reload this page.
              </span>
            </>
          )}
        </div>

        {msg.text && (
          <div className={`notice ${msg.kind}`} role="status">
            {msg.kind === "error" ? <AlertTriangle size={16} /> : <CheckCircle2 size={16} />}
            <span style={{ whiteSpace: "pre-line" }}>{msg.text}</span>
          </div>
        )}
        {job?.state === "error" && (
          <div className="notice error" role="alert">
            <AlertTriangle size={16} />
            <span>Indexing failed: {job.message}</span>
          </div>
        )}
        {job?.state === "done" && !indexing && !msg.text && docs.length > 0 && (
          <div className="notice ok">
            <CheckCircle2 size={16} />
            <span>Index is up to date ({plural(lib.index?.chunks ?? 0, "chunk")}).</span>
          </div>
        )}
        {unreadable.length > 0 && (
          <div className="notice warn" role="alert">
            <AlertTriangle size={16} />
            <div>
              <div>
                No readable text was found in {unreadable.map((d) => d.name).join(", ")}, so {unreadable.length > 1 ? "they" : "it"} can't answer questions.
              </div>
              <div className="why">
                {job?.vision === "none" && job?.vision_note
                  ? `Why: image reading was off. ${job.vision_note}.`
                  : job?.vision_error
                    ? `Why: the image reader failed: ${job.vision_error}`
                    : "Scanned files and photos need OCR: start an Ollama vision model or install Tesseract."}
              </div>
              <button type="button" className="btn soft rescan" disabled={busy} onClick={rescan}>
                Fix the cause, then re-scan now
              </button>
            </div>
          </div>
        )}
        {unreadable.length === 0 && job?.vision_error && !indexing && (
          <div className="notice warn" role="alert">
            <AlertTriangle size={16} />
            <div>
              <div>Some images were only partly read: {job.vision_error}</div>
              <button type="button" className="btn soft rescan" disabled={busy} onClick={rescan}>
                Fix the cause, then re-scan now
              </button>
            </div>
          </div>
        )}
        {replacing && (
          <div className="notice warn">
            <AlertTriangle size={16} />
            <span>
              An index built from <code>{lib.index.source}</code> is loaded. Uploading files replaces it with the uploaded library.
            </span>
          </div>
        )}
        {error && connected && <div className="notice error">{error}</div>}
      </section>

      <section className="panel table-panel">
        <div className="panel-top">
          <span className="mono-label tiny">{connected ? "YOUR LIBRARY" : "SAMPLE LIBRARY"}</span>
          <span className="mono-label tiny muted">
            {connected ? `${plural(docs.length, "file")}${lib?.index ? ` · ${plural(lib.index.chunks, "chunk")}` : ""}` : `${SAMPLE_DOCS.length} files · demo data`}
          </span>
        </div>

        {connected && docs.length === 0 ? (
          <p className="muted empty-note">No documents yet. Upload one above, then ask questions about it in DocuMind AI.</p>
        ) : (
          <table className="table">
            <thead>
              <tr>
                <th>Name</th>
                <th>Type</th>
                <th>Size</th>
                <th>Chunks</th>
                {connected && <th aria-label="Actions" />}
              </tr>
            </thead>
            <tbody>
              {(connected ? docs : SAMPLE_DOCS).map((d) => (
                <tr key={d.name}>
                  <td>
                    <span className="file-cell">
                      <span className="icon-box sm">
                        <FileText size={15} />
                      </span>
                      {d.name}
                      {connected && d.readable === false && !indexing && <span className="tag-warn">no text found</span>}
                    </span>
                  </td>
                  <td className="mono">{d.kind}</td>
                  <td className="mono">{connected ? fmtSize(d.size) : `${d.pages} pages`}</td>
                  <td className="mono">{d.chunks != null ? d.chunks.toLocaleString() : indexing ? "…" : "–"}</td>
                  {connected && (
                    <td className="actions">
                      <button type="button" className="icon-btn" onClick={() => remove(d.name)} disabled={busy} aria-label={`Remove ${d.name}`} title="Remove">
                        <Trash2 size={16} />
                      </button>
                    </td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </section>
    </>
  );
}

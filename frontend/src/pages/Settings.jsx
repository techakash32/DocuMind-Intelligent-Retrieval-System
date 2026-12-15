import { useState } from "react";
import { getSettings, saveSettings, checkHealth } from "../lib/api.js";

export default function SettingsPage() {
  const [s, setS] = useState(getSettings());
  const [msg, setMsg] = useState("");
  const set = (k) => (e) => setS({ ...s, [k]: e.target.value });

  async function save(e) {
    e.preventDefault();
    saveSettings(s);
    setMsg("Checking…");
    setMsg((await checkHealth()) ? "Saved. Backend reachable." : "Saved, but the backend did not answer /health.");
  }

  return (
    <>
      <div className="page-head">
        <div>
          <div className="mono-label eyebrow-plain">WORKSPACE / 04</div>
          <h1 className="h1">Settings</h1>
        </div>
      </div>
      <form className="panel form" onSubmit={save}>
        <label>
          <span className="mono-label tiny">BACKEND URL</span>
          <input value={s.apiUrl} onChange={set("apiUrl")} placeholder="/api" />
          <small className="muted">Default <code>/api</code> uses the dev proxy to <code>http://127.0.0.1:8000</code>.</small>
        </label>
        <label>
          <span className="mono-label tiny">API KEY (OPTIONAL)</span>
          <input type="password" value={s.apiKey} onChange={set("apiKey")} placeholder="Only if API_KEY is set on the server" autoComplete="off" />
          <small className="muted">Stored in this browser only and sent as <code>X-API-Key</code>.</small>
        </label>
        <label>
          <span className="mono-label tiny">PASSAGES RETRIEVED (k)</span>
          <input type="number" min="1" max="20" value={s.k} onChange={set("k")} />
        </label>
        <label>
          <span className="mono-label tiny">WORKSPACE NAME</span>
          <input value={s.workspace} onChange={set("workspace")} />
        </label>
        <label>
          <span className="mono-label tiny">DISPLAY NAME</span>
          <input value={s.userName} onChange={set("userName")} />
        </label>
        <div className="form-actions">
          <button className="btn primary" type="submit">
            Save settings
          </button>
          <span className="muted small-text">{msg}</span>
        </div>
      </form>
    </>
  );
}

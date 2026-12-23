import { NavLink, Outlet, Link, useLocation, useNavigate } from "react-router-dom";
import { LayoutGrid, FileText, MessageCircle, Settings, Zap, Database, LogOut, ChevronDown, ChevronLeft, HelpCircle } from "lucide-react";
import Logo from "../components/Logo.jsx";
import { useBackend, useLibrary, getSettings, resetSettings, SAMPLE_DOCS } from "../lib/api.js";

const TITLES = { "/app": "Overview", "/app/documents": "Documents", "/app/chat": "DocuMind AI", "/app/settings": "Settings" };

const initials = (s) =>
  s
    .split(/\s+/)
    .map((w) => w[0])
    .join("")
    .slice(0, 2)
    .toUpperCase() || "DM";

export default function AppShell() {
  const { status, refresh } = useBackend();
  const { pathname } = useLocation();
  const nav = useNavigate();
  const s = getSettings();
  const title = TITLES[pathname.replace(/\/$/, "")] || "Overview";
  const connected = status === "connected";
  const library = useLibrary(connected);
  const docCount = connected && library.lib ? library.lib.documents.length : SAMPLE_DOCS.length;

  return (
    <div className="shell">
      <aside className="sidebar">
        <Link to="/" className="brand">
          <Logo size={40} />
          <span>
            <strong>DocuMind</strong>
            <small className="mono-label tiny">BEYOND TECH INTELLIGENCE</small>
          </span>
        </Link>

        <div className="mono-label tiny side-label">WORKSPACE</div>
        <button className="workspace" type="button">
          <span className="ws-avatar">{initials(s.workspace)[0]}</span>
          <span className="ws-text">
            <strong>{s.workspace}</strong>
            <small className="mono-label tiny">Product intelligence</small>
          </span>
          <ChevronDown size={16} />
        </button>

        <div className="mono-label tiny side-label">NAVIGATION</div>
        <nav className="nav">
          <NavLink to="/app" end>
            <LayoutGrid size={19} /> Overview
          </NavLink>
          <NavLink to="/app/documents">
            <FileText size={19} /> Documents <span className="badge">{docCount}</span>
          </NavLink>
          <NavLink to="/app/chat">
            <MessageCircle size={19} /> DocuMind AI
          </NavLink>
          <NavLink to="/app/settings">
            <Settings size={19} /> Settings
          </NavLink>
        </nav>

        <div className="layers">
          <div className="mono-label tiny side-label">CONNECTED LAYERS</div>
          <div className="layer">
            <span className="icon-box sm">
              <Zap size={16} />
            </span>
            <span>
              <small className="mono-label tiny">AI Engine</small>
              <strong>Ollama</strong>
            </span>
            <b className={`dot ${connected ? "green" : "amber"}`} />
          </div>
          <div className="layer">
            <span className="icon-box sm">
              <Database size={16} />
            </span>
            <span>
              <small className="mono-label tiny">Search</small>
              <strong>Hybrid index</strong>
            </span>
            <b className={`dot ${connected ? "green" : "amber"}`} />
          </div>
        </div>

        <div className="side-foot">
          <div className="user">
            <span className="ws-avatar soft">{initials(s.userName)}</span>
            <span>
              <strong>{s.userName}</strong>
              <small className="mono-label tiny">Local workspace</small>
            </span>
          </div>
          <button
            className="logout"
            type="button"
            onClick={() => {
              resetSettings();
              nav("/");
            }}
          >
            <LogOut size={18} /> Log out
          </button>
          <Link to="/" className="back mono-label tiny">
            <ChevronLeft size={13} /> Back to product site
          </Link>
        </div>
      </aside>

      <div className="content">
        <div className="topbar">
          <div className="crumbs">
            <span>DocuMind</span>
            <span className="sep">›</span>
            <strong>{title}</strong>
          </div>
          <div className="top-right">
            <button type="button" className={`pill mono-label tiny ${connected ? "ok" : "warn"}`} onClick={refresh} title="Re-check backend">
              <b className={`dot ${connected ? "green" : "amber"}`} />
              {status === "checking" ? "Checking…" : connected ? "Backend connected" : "Demo mode"}
            </button>
            <Link to="/app/settings" className="round" aria-label="Help and settings">
              <HelpCircle size={20} />
            </Link>
            <span className="ws-avatar soft sq">{initials(s.userName)}</span>
          </div>
        </div>
        <main className="page">
          <Outlet context={{ status, library }} />
        </main>
      </div>
    </div>
  );
}

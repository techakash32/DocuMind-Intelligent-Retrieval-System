import { useState } from "react";
import { Link, useNavigate, useOutletContext } from "react-router-dom";
import { FileText, Layers, MessageCircle, Zap, BarChart3, Sparkles, Send, ArrowRight, ArrowUpRight } from "lucide-react";
import Answer from "../components/Answer.jsx";
import { demoAnswer, getStats, SAMPLE_DOCS } from "../lib/api.js";

export default function Overview() {
  const { status, library } = useOutletContext();
  const nav = useNavigate();
  const [q, setQ] = useState("");
  const stats = getStats();
  const live = status === "connected";
  const hasUsage = stats.questions > 0;
  const avg = hasUsage ? (stats.totalSeconds / stats.questions).toFixed(1) : "1.2";

  const real = live && library.lib;
  const cards = [
    ["DOCUMENTS", real ? String(library.lib.documents.length) : "12", real ? "uploaded library" : "demo / sample library", FileText],
    [
      "INDEXED CHUNKS",
      real ? (library.lib.index?.chunks ?? 0).toLocaleString() : SAMPLE_DOCS.reduce((a, d) => a + d.chunks, 0).toLocaleString(),
      real ? "live index" : "demo / hybrid-ready",
      Layers,
    ],
    ["QUESTIONS ANSWERED", hasUsage ? stats.questions.toLocaleString() : "1,284", hasUsage ? "this browser" : "demo activity", MessageCircle],
    ["AVG. RESPONSE", `${avg}s`, hasUsage ? "measured end to end" : "retrieval + generation", Zap],
    ["RETRIEVAL ACCURACY", "94%", "sample benchmark", BarChart3],
  ];

  const submit = (e) => {
    e.preventDefault();
    if (q.trim()) nav("/app/chat", { state: { q: q.trim() } });
  };

  return (
    <>
      <div className="page-head">
        <div>
          <div className="mono-label eyebrow-plain">WORKSPACE / 01</div>
          <h1 className="h1">Overview</h1>
        </div>
        <div className="mono-label tiny status-line">
          <b className={`dot ${live ? "green" : "amber"}`} /> {live ? "API connected" : "API offline"} <span className="sep">·</span> {live ? "Live data" : "Demo data"}
        </div>
      </div>

      <section className="banner">
        <span className="icon-box lg">
          <Sparkles size={18} />
        </span>
        <div>
          <strong>You’re exploring DocuMind AI</strong>
          <p>
            {live
              ? "The backend is connected. Questions are answered from the documents in your local index."
              : "Sample documents and grounded responses are loaded. Start the DocuMind backend to use your own knowledge base."}
          </p>
        </div>
        <Link to="/app/settings" className="btn soft">
          View AI settings <ArrowUpRight size={15} />
        </Link>
      </section>

      <section className="stats">
        {cards.map(([label, value, sub, Icon]) => (
          <div className="stat" key={label}>
            <div className="stat-top">
              <span className="mono-label tiny">{label}</span>
              <span className="icon-box sm">
                <Icon size={16} />
              </span>
            </div>
            <strong>{value}</strong>
            <span className="mono-label tiny muted">{sub}</span>
          </div>
        ))}
      </section>

      <section className="two-col">
        <div className="panel">
          <div className="panel-top">
            <span className="mono-label tiny">DOCUMIND AI · HYBRID RAG</span>
            <Link to="/app/chat" className="link-arrow">
              Open DocuMind AI <ArrowRight size={15} />
            </Link>
          </div>
          <h2 className="h2 sm">Ask your documents</h2>
          <hr />
          <Answer data={demoAnswer("")} compact />
          <form className="composer inline" onSubmit={submit}>
            <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Ask DocuMind AI about your documents…" aria-label="Ask a question" />
            <button type="submit" aria-label="Send">
              <Send size={18} />
            </button>
          </form>
        </div>

        <div className="panel">
          <div className="panel-top">
            <span className="mono-label tiny">LOCAL AI MODEL</span>
            <span className="icon-box">
              <Sparkles size={18} />
            </span>
          </div>
          <h2 className="h2 sm">Fast, grounded answers</h2>
          <div className="spacer" />
          <h3 className="h3">One focused chatbot for your knowledge base.</h3>
          <p className="muted">
            Secure backend inference, source citations,
            <br />
            and retrieval details in one calm workspace.
          </p>
          <Link to="/app/chat" className="btn outline block">
            Ask DocuMind AI <MessageCircle size={16} />
          </Link>
        </div>
      </section>
    </>
  );
}

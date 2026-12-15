import { useEffect, useRef, useState } from "react";
import { useLocation, useOutletContext } from "react-router-dom";
import { Send, Loader2 } from "lucide-react";
import Answer from "../components/Answer.jsx";
import { ask, demoAnswer } from "../lib/api.js";

const SUGGESTIONS = ["What are the key findings?", "Summarise the security policy", "Which documents mention revenue?"];

export default function Chat() {
  const { status } = useOutletContext();
  const location = useLocation();
  const [messages, setMessages] = useState([]);
  const [q, setQ] = useState("");
  const [busy, setBusy] = useState(false);
  const endRef = useRef(null);
  const sentInitial = useRef(false);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, busy]);

  async function send(text) {
    const question = text.trim();
    if (!question || busy) return;
    setQ("");
    setMessages((m) => [...m, { role: "user", text: question }]);
    setBusy(true);
    try {
      const data = status === "connected" ? await ask(question) : demoAnswer(question);
      setMessages((m) => [...m, { role: "ai", data }]);
    } catch (err) {
      setMessages((m) => [...m, { role: "error", text: err.message }]);
    } finally {
      setBusy(false);
    }
  }

  // A question typed on the Overview page arrives via router state.
  useEffect(() => {
    const initial = location.state?.q;
    if (initial && status !== "checking" && !sentInitial.current) {
      sentInitial.current = true;
      send(initial);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [status]);

  return (
    <>
      <div className="page-head">
        <div>
          <div className="mono-label eyebrow-plain">DOCUMIND AI · HYBRID RAG</div>
          <h1 className="h1">What can I help you find?</h1>
        </div>
        <div className="mono-label tiny status-line">
          <b className={`dot ${status === "connected" ? "green" : "amber"}`} /> {status === "connected" ? "AI online" : "Demo mode"}
        </div>
      </div>

      <section className="panel chat-panel">
        <div className="thread">
          {messages.length === 0 && (
            <div className="empty">
              <p className="muted">Ask anything about your knowledge base. Answers carry citations, and DocuMind says so when the evidence is too weak.</p>
              {status !== "connected" && <p className="muted small-text">Backend not reachable, so replies come from a built-in demo answer.</p>}
              <div className="chips">
                {SUGGESTIONS.map((s) => (
                  <button key={s} type="button" className="chip btn-chip" onClick={() => send(s)}>
                    {s}
                  </button>
                ))}
              </div>
            </div>
          )}
          {messages.map((m, i) =>
            m.role === "user" ? (
              <div className="bubble-user big" key={i}>
                {m.text}
              </div>
            ) : m.role === "error" ? (
              <div className="error-box" key={i}>
                {m.text}
              </div>
            ) : (
              <Answer data={m.data} key={i} />
            )
          )}
          {busy && (
            <div className="thinking mono-label tiny">
              <Loader2 size={14} className="spin" /> RETRIEVING AND GENERATING…
            </div>
          )}
          <div ref={endRef} />
        </div>
        <form
          className="composer inline"
          onSubmit={(e) => {
            e.preventDefault();
            send(q);
          }}
        >
          <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Ask DocuMind AI about your documents…" aria-label="Ask a question" disabled={busy} />
          <button type="submit" disabled={busy || !q.trim()} aria-label="Send">
            <Send size={18} />
          </button>
        </form>
      </section>
    </>
  );
}

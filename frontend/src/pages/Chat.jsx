import { useEffect, useRef, useState } from "react";
import { useLocation, useOutletContext } from "react-router-dom";
import { Send, Loader2 } from "lucide-react";
import Answer from "../components/Answer.jsx";
import { useChat, sendQuestion, clearChat } from "../lib/chatStore.js";

const SUGGESTIONS = ["What are the key findings?", "Summarise the security policy", "Which documents mention revenue?"];

export default function Chat() {
  const { status } = useOutletContext();
  const location = useLocation();
  const { messages, busy } = useChat();
  const [q, setQ] = useState("");
  const endRef = useRef(null);
  const inputRef = useRef(null);
  const sentInitial = useRef(false);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages, busy]);

  function send(text) {
    const question = text.trim();
    if (!question || busy) return;
    setQ("");
    sendQuestion(question, status === "connected");
    inputRef.current?.focus();
  }

  // keep the cursor in the box: on open, and again when an answer arrives
  useEffect(() => {
    if (!busy) inputRef.current?.focus();
  }, [busy]);

  // A question typed on the Overview page arrives via router state.
  useEffect(() => {
    const initial = location.state?.q;
    if (initial && status !== "checking" && !sentInitial.current) {
      sentInitial.current = true;
      window.history.replaceState({}, "");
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
          {messages.length > 0 && !busy && (
            <button type="button" className="btn-chip chip" onClick={clearChat} style={{ marginRight: 12 }}>
              New chat
            </button>
          )}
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
          <input ref={inputRef} autoFocus value={q} onChange={(e) => setQ(e.target.value)} placeholder="Ask DocuMind AI about your documents…" aria-label="Ask a question" />
          <button type="submit" disabled={busy || !q.trim()} aria-label="Send">
            <Send size={18} />
          </button>
        </form>
      </section>
    </>
  );
}

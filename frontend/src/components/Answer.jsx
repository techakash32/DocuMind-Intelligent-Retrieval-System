import { FileText, AlertTriangle } from "lucide-react";

/** Renders text with [n] citation markers as small badges. */
function withMarkers(text) {
  return text.split(/(\[\d+\])/g).map((part, i) => {
    const m = part.match(/^\[(\d+)\]$/);
    return m ? (
      <sup key={i} className="cite-mark">
        {m[1]}
      </sup>
    ) : (
      <span key={i}>{part}</span>
    );
  });
}

export default function Answer({ data, compact = false }) {
  const seconds = data.timings?.generate_s ?? data.wallSeconds;
  const label = data.smalltalk ? "DOCUMIND" : data.abstained ? "ABSTAINED" : "GROUNDED ANSWER";
  return (
    <div className="answer">
      <span className={`answer-icon ${data.abstained ? "warn" : ""}`}>
        {data.abstained ? <AlertTriangle size={16} /> : <SparkleDot />}
      </span>
      <div className="answer-body">
        <div className="mono-label small">
          {label}
          {seconds != null && ` · ${Number(seconds).toFixed(1)}s`}
          {data.demo && " · DEMO"}
        </div>
        <p className={compact ? "answer-quote" : "answer-text"}>
          {compact ? `“${data.answer.replace(/\s*\[\d+\]/g, "")}”` : withMarkers(data.answer)}
        </p>
        {data.abstained && data.abstain_reason && (
          <p className="muted small-text">Reason: {data.abstain_reason}</p>
        )}
        {data.citations?.length > 0 && (
          <div className="chips">
            {data.citations.map((c) => (
              <span className="chip" key={c.n}>
                <FileText size={13} />
                {c.label || `${c.doc}${c.page ? ` · p.${c.page}` : ""}`}
              </span>
            ))}
          </div>
        )}
        {data.warnings?.length > 0 && (
          <ul className="warnings">
            {data.warnings.map((w, i) => (
              <li key={i}>{w}</li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}

function SparkleDot() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M12 3l1.9 5.1L19 10l-5.1 1.9L12 17l-1.9-5.1L5 10l5.1-1.9L12 3z" />
    </svg>
  );
}

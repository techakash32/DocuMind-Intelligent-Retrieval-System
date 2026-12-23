import { Link } from "react-router-dom";
import { ArrowRight, ArrowUpRight, Sparkles, Send, UploadCloud, FileText, Boxes, Database, GitMerge, ListChecks, ShieldCheck } from "lucide-react";
import Logo from "../components/Logo.jsx";

const BARS = Array.from({ length: 22 }, (_, i) => 18 + Math.round(Math.abs(Math.sin(i * 0.9) * 34 + Math.cos(i * 0.37) * 10)));

function HeroMock() {
  return (
    <div className="mock-wrap" aria-hidden="true">
      <div className="mock">
        <div className="mock-bar">
          <span className="dots">
            <i />
            <i />
            <i />
          </span>
          <span className="mono-label tiny">app.documind.ai / workspace</span>
          <span className="live mono-label tiny">
            <b className="dot green" /> LIVE DEMO
          </span>
        </div>
        <div className="mock-body">
          <aside className="mock-side">
            <Logo size={34} />
            <div className="mono-label tiny side-title">WORKSPACE</div>
            {["Overview", "Documents", "DocuMind AI"].map((t, i) => (
              <div className={`mock-nav ${i === 2 ? "active" : ""}`} key={t}>
                <span className="num">{i + 1}</span>
                {t}
              </div>
            ))}
            <div className="mock-demo mono-label tiny">
              <b className="dot green" /> Demo mode
            </div>
          </aside>
          <section className="mock-main">
            <div className="mock-head">
              <div>
                <div className="mono-label tiny">DOCUMIND AI · HYBRID RAG</div>
                <h3>What can I help you find?</h3>
              </div>
              <span className="mono-label tiny online">
                <b className="dot green" /> AI online
              </span>
            </div>
            <div className="mock-grid">
              <div className="mock-chat">
                <div className="bubble-row">
                  <span className="avatar-sq">D</span>
                  <span className="tiny-text">Hi, I’m DocuMind AI. Ask me anything about your knowledge base.</span>
                </div>
                <div className="bubble-user">What are the key findings?</div>
                <div className="bubble-row top">
                  <span className="avatar-sq alt">
                    <Sparkles size={9} />
                  </span>
                  <div>
                    <div className="mono-label tiny accent">GROUNDED ANSWER</div>
                    <div className="tiny-text">
                      Revenue increased <b>18%</b> to $42.6M, primarily driven by enterprise accounts.
                    </div>
                    <div className="mock-chips">
                      <span>Annual_Report.pdf · p.12</span>
                      <span>+1 source</span>
                    </div>
                  </div>
                </div>
                <div className="mock-input">
                  <span>Ask DocuMind AI about your documents…</span>
                  <Send size={11} />
                </div>
              </div>
              <div className="mock-model">
                <div className="mono-label tiny">LOCAL AI MODEL</div>
                <Sparkles size={22} />
                <strong>Fast, grounded answers.</strong>
                <span className="tiny-text muted">Powered by a secure backend API</span>
                <div className="wave">
                  {BARS.map((h, i) => (
                    <i key={i} style={{ height: h, animationDelay: `${i * 70}ms` }} />
                  ))}
                </div>
              </div>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}

export default function Landing() {
  return (
    <div className="landing">
      <div className="hairline" />
      <div className="orbit o1" />
      <div className="orbit o2" />
      <div className="orbit o3" />

      <header className="hero">
        <div className="hero-copy">
          <div className="eyebrow mono-label">
            <span className="rule" /> BEYOND TECH INTELLIGENCE · 01 / PRODUCT
          </div>
          <h1 className="display">
            <span>Your</span>
            <span>documents.</span>
            <span className="grad">Now</span>
            <span className="grad">intelligent.</span>
          </h1>
          <p className="lede">DocuMind transforms PDFs, documents, and internal knowledge into an AI assistant you can search, question, and act on.</p>
          <div className="cta-row">
            <Link to="/app" className="btn primary">
              Try DocuMind <ArrowUpRight size={16} />
            </Link>
            <a href="#how" className="btn ghost">
              Explore how it works <ArrowRight size={16} />
            </a>
          </div>
        </div>
        <HeroMock />
        <div className="hero-foot mono-label tiny">
          <span>
            <b className="dot green" /> DEMO ENVIRONMENT READY
          </span>
          <span>
            <em>01</em> WORKSPACE · KNOWLEDGE BASE
          </span>
        </div>
      </header>

      <section id="how" className="section">
        <div className="eyebrow mono-label">
          <span className="rule" /> 02 / HOW IT WORKS
        </div>
        <h2 className="h2">From raw files to cited answers.</h2>
        <div className="steps">
          {[
            [UploadCloud, "01", "Upload documents", "PDFs, Word files, Markdown and images go in through the workspace."],
            [FileText, "02", "Document processing", "Text is extracted with page context intact. Scans and photos are read with OCR or a vision model."],
            [Boxes, "03", "Chunking + embeddings", "Content becomes retrievable, meaning-rich units."],
            [Database, "04", "Hybrid index", "One index supports both lexical and vector paths."],
            [GitMerge, "05", "Hybrid retrieval", "BM25 + vector search feed rank fusion."],
            [ListChecks, "06", "Context assembly", "Relevant passages become grounded context."],
            [ShieldCheck, "07", "Grounded answer", "The model answers from that context with verified [n] citations, or abstains when the evidence is weak."],
          ].map(([Icon, n, t, d]) => (
            <article className="step" key={n}>
              <div className="step-top">
                <span className="icon-box">
                  <Icon size={18} />
                </span>
                <span className="mono-label tiny">{n}</span>
              </div>
              <h3>{t}</h3>
              <p>{d}</p>
            </article>
          ))}
          <Link to="/app" className="step cta-step">
            <strong>Try it on your own files</strong>
            <span className="btn primary">
              Open the workspace <ArrowUpRight size={16} />
            </span>
          </Link>
        </div>
      </section>

      <section className="section">
        <div className="eyebrow mono-label">
          <span className="rule" /> 03 / MEASURED, NOT PROMISED
        </div>
        <h2 className="h2">Evaluation is the product.</h2>
        <div className="numbers">
          {[
            ["100%", "evidence hit@5"],
            ["93.9%", "citation correctness"],
            ["8 / 8", "unanswerable queries abstained"],
            ["0", "cloud APIs required"],
          ].map(([v, l]) => (
            <div className="number" key={l}>
              <strong>{v}</strong>
              <span className="mono-label tiny">{l}</span>
            </div>
          ))}
        </div>
        <p className="muted foot-note">Sealed single held-out test run, 128 queries. See the repository README for methodology and confidence intervals.</p>
      </section>

      <section className="cta-band">
        <h2 className="h2">Ask your documents anything.</h2>
        <Link to="/app" className="btn primary">
          Open the workspace <ArrowUpRight size={16} />
        </Link>
      </section>
    </div>
  );
}

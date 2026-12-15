import { FileText, Terminal } from "lucide-react";
import { SAMPLE_DOCS } from "../lib/api.js";

export default function Documents() {
  return (
    <>
      <div className="page-head">
        <div>
          <div className="mono-label eyebrow-plain">WORKSPACE / 02</div>
          <h1 className="h1">Documents</h1>
        </div>
      </div>

      <section className="panel">
        <div className="panel-top">
          <span className="mono-label tiny">SAMPLE LIBRARY</span>
          <span className="mono-label tiny muted">{SAMPLE_DOCS.length} files · demo data</span>
        </div>
        <table className="table">
          <thead>
            <tr>
              <th>Name</th>
              <th>Type</th>
              <th>Pages</th>
              <th>Chunks</th>
              <th>Source</th>
            </tr>
          </thead>
          <tbody>
            {SAMPLE_DOCS.map((d) => (
              <tr key={d.name}>
                <td>
                  <span className="file-cell">
                    <span className="icon-box sm">
                      <FileText size={15} />
                    </span>
                    {d.name}
                  </span>
                </td>
                <td className="mono">{d.kind}</td>
                <td className="mono">{d.pages}</td>
                <td className="mono">{d.chunks.toLocaleString()}</td>
                <td className="mono muted">{d.updated}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section className="banner">
        <span className="icon-box lg">
          <Terminal size={18} />
        </span>
        <div>
          <strong>Index your own files</strong>
          <p>
            The backend builds its index from the command line, so this list shows sample data. Run <code>documind ingest ./your-folder</code>, then restart{" "}
            <code>documind serve</code>.
          </p>
        </div>
      </section>
    </>
  );
}

import React, { useMemo, useState } from "react";
import { createRoot } from "react-dom/client";
import { ComplaintResult, sendMessage, uploadDocument } from "./api";
import "./styles.css";

type ChatItem = { role: "user" | "assistant"; content: string };

function App() {
  // One browser session gets one stable LangGraph checkpoint thread.
  const threadId = useMemo(() => crypto.randomUUID(), []);

  // UI state is separate from backend ComplaintState. It controls rendering;
  // the authoritative case facts remain inside the backend workflow.
  const [message, setMessage] = useState("");
  const [chat, setChat] = useState<ChatItem[]>([]);
  const [documentIds, setDocumentIds] = useState<string[]>([]);
  const [filenames, setFilenames] = useState<string[]>([]);
  const [result, setResult] = useState<ComplaintResult>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function onUpload(files: FileList | null) {
    if (!files) return;
    setBusy(true);
    setError("");
    try {
      for (const file of Array.from(files)) {
        // Upload first, then retain the returned ID for subsequent chat turns.
        const uploaded = await uploadDocument(file);
        setDocumentIds((current) => [...current, uploaded.id]);
        setFilenames((current) => [...current, uploaded.filename]);
      }
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Upload failed.");
    } finally {
      setBusy(false);
    }
  }

  async function onSubmit(event: React.FormEvent) {
    event.preventDefault();
    if (!message.trim() || busy) return;
    // Add the user's message optimistically while the backend agents run.
    const outgoing = message.trim();
    setChat((current) => [...current, { role: "user", content: outgoing }]);
    setMessage("");
    setBusy(true);
    setError("");
    try {
      const response = await sendMessage(threadId, outgoing, documentIds);
      setChat((current) => [
        ...current,
        { role: "assistant", content: response.message },
      ]);
      // A result exists only after the writer/reviewer workflow finishes.
      if (response.result) setResult(response.result);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Request failed.");
    } finally {
      setBusy(false);
    }
  }

  // Left column is conversational intake; right column renders final artifacts.
  return (
    <main>
      <header>
        <span className="eyebrow">Evidence-first resolution</span>
        <h1>Turn a messy complaint into a clear case.</h1>
        <p>
          Organize evidence, understand official policies, and produce a
          reviewed complaint draft.
        </p>
      </header>

      <section className="workspace">
        <div className="conversation card">
          <div className="card-title">
            <h2>Your case</h2>
            <span className="status">{busy ? "Working…" : "Ready"}</span>
          </div>

          <div className="chat">
            {chat.length === 0 && (
              <p className="empty">
                Describe what happened, the company involved, and what outcome
                you want.
              </p>
            )}
            {chat.map((item, index) => (
              <div className={`bubble ${item.role}`} key={index}>
                {item.content}
              </div>
            ))}
          </div>

          <form onSubmit={onSubmit}>
            <textarea
              value={message}
              onChange={(event) => setMessage(event.target.value)}
              placeholder="Example: My cancelled order has not been refunded…"
              rows={5}
            />
            <div className="controls">
              <label className="upload">
                Add evidence
                <input
                  type="file"
                  multiple
                  accept=".pdf,.docx,.txt,.md,.csv,.png,.jpg,.jpeg,.webp"
                  onChange={(event) => onUpload(event.target.files)}
                />
              </label>
              <button disabled={busy || !message.trim()}>Continue</button>
            </div>
          </form>

          {filenames.length > 0 && (
            <div className="files">
              {filenames.map((filename) => (
                <span key={filename}>{filename}</span>
              ))}
            </div>
          )}
          {error && <p className="error">{error}</p>}
        </div>

        <div className="result card">
          <div className="card-title">
            <h2>Case package</h2>
            <span className="status muted">Reviewed output</span>
          </div>
          {!result ? (
            <p className="empty">
              Your timeline, policy sources, evidence gaps, and complaint draft
              will appear here.
            </p>
          ) : (
            <>
              <h3>Summary</h3>
              <p>{result.case_summary}</p>

              <h3>Timeline</h3>
              <ol className="timeline">
                {result.timeline.map((event, index) => (
                  <li key={index}>
                    <strong>{event.date || "Date unknown"}</strong>
                    <span>{event.event}</span>
                  </li>
                ))}
              </ol>

              {result.policy_summary && (
                <>
                  <h3>Official policy</h3>
                  <p>{result.policy_summary.summary}</p>
                  {result.policy_summary.sources.map((source) => (
                    <a
                      href={source.source_url}
                      target="_blank"
                      rel="noreferrer"
                      key={source.source_url}
                    >
                      {source.source_title || "View official source"} ↗
                    </a>
                  ))}
                </>
              )}

              <h3>Evidence gaps</h3>
              <ul>
                {result.missing_evidence.length
                  ? result.missing_evidence.map((item) => (
                      <li key={item}>{item}</li>
                    ))
                  : <li>No material evidence gap identified.</li>}
              </ul>

              {result.complaint_draft && (
                <div className="draft">
                  <h3>{result.complaint_draft.subject}</h3>
                  <pre>{result.complaint_draft.formal_body}</pre>
                  <button
                    onClick={() =>
                      navigator.clipboard.writeText(
                        result.complaint_draft?.formal_body || "",
                      )
                    }
                  >
                    Copy complaint
                  </button>
                </div>
              )}
            </>
          )}
        </div>
      </section>
    </main>
  );
}

// Attach the React application to <div id="root"> in index.html.
createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);

import React, { useState } from "react";
import axios from "axios";

interface RetrievalResult {
  id: number;
  doc_id: string;
  chunk_id: number;
  text: string;
  metadata: any;
  distance: number;
}

const App: React.FC = () => {
  const API_BASE = "http://localhost:8000";

  const [file, setFile] = useState<File | null>(null);
  const [uploadStatus, setUploadStatus] = useState<any>(null);
  const [uploadLoading, setUploadLoading] = useState(false);

  const [query, setQuery] = useState("");
  const [docFilter, setDocFilter] = useState("");
  const [topK, setTopK] = useState<number>(5);
  const [results, setResults] = useState<RetrievalResult[]>([]);
  const [searchLoading, setSearchLoading] = useState(false);

  const [answer, setAnswer] = useState("");
  const [answerLoading, setAnswerLoading] = useState(false);

async function handleUpload(e: React.FormEvent) {
  e.preventDefault();
  if (!file) return;

  const form = new FormData();
  form.append("file", file, file.name);

  setUploadLoading(true);
  setUploadStatus(null);

  try {
    const resp = await axios.post(`${API_BASE}/upload`, form);
    setUploadStatus({ ok: true, data: resp.data });
  } catch (err: any) {
    console.error(err);
    setUploadStatus({ ok: false, error: err.response?.data || err.message });
  } finally {
    setUploadLoading(false);
  }
}


  async function handleQuery(e?: React.FormEvent) {
    e?.preventDefault();
    if (!query) return;

    setSearchLoading(true);
    setResults([]);

    try {
      const body: any = { query, top_k: Number(topK) };
      if (docFilter) body.doc_ids = [docFilter];

      const resp = await axios.post(`${API_BASE}/query`, body);
      setResults(resp.data.results || []);
    } catch (err: any) {
      alert("Query failed: " + (err.response?.data?.detail || err.message));
    } finally {
      setSearchLoading(false);
    }
  }

  async function handleAnswer(e?: React.FormEvent) {
    e?.preventDefault();
    if (!query) return;

    setAnswerLoading(true);
    setAnswer("");

    try {
      const body: any = { question: query, top_k: Number(topK), model: null, temperature: 0.0 };
      if (docFilter) body.doc_ids = [docFilter];

      const resp = await axios.post(`${API_BASE}/answer`, body);
      setAnswer(resp.data.answer || "No answer returned");
    } catch (err: any) {
      alert("Answer failed: " + (err.response?.data?.detail || err.message));
    } finally {
      setAnswerLoading(false);
    }
  }

  return (
    <div style={{ padding: "20px", fontFamily: "sans-serif" }}>
      <h1>RAG Assistant</h1>
      <p>Upload files, query your knowledge base, and generate answers.</p>

      <div style={{ marginTop: "20px", padding: "16px", border: "1px solid #ddd" }}>
        <h2>Upload document</h2>
        <form onSubmit={handleUpload}>
          <input type="file" onChange={(e) => setFile(e.target.files?.[0] || null)} />
          <button type="submit" disabled={uploadLoading} style={{ marginLeft: "10px" }}>
            {uploadLoading ? "Uploading..." : "Upload"}
          </button>
        </form>

        {uploadStatus && (
          <div style={{ marginTop: "10px", fontSize: "14px" }}>
            {uploadStatus.ok ? (
              <div style={{ color: "green" }}>
                Uploaded: {uploadStatus.data.filename}, chunks: {uploadStatus.data.num_chunks}
              </div>
            ) : (
              <div style={{ color: "red" }}>
                Error: {JSON.stringify(uploadStatus.error)}
              </div>
            )}
          </div>
        )}
      </div>

      <div style={{ marginTop: "20px", padding: "16px", border: "1px solid #ddd" }}>
        <h2>Query</h2>

        <form onSubmit={handleQuery}>
          <input
            type="text"
            value={query}
            placeholder="Ask something"
            onChange={(e) => setQuery(e.target.value)}
            style={{ width: "250px", marginRight: "10px" }}
          />

          <input
            type="text"
            value={docFilter}
            placeholder="optional doc_id filter"
            onChange={(e) => setDocFilter(e.target.value)}
            style={{ width: "180px", marginRight: "10px" }}
          />

          <input
            type="number"
            value={topK}
            min={1}
            max={50}
            onChange={(e) => setTopK(Number(e.target.value))}
            style={{ width: "60px", marginRight: "10px" }}
          />

          <button type="submit" disabled={searchLoading}>
            {searchLoading ? "Searching..." : "Search"}
          </button>

          <button
            type="button"
            disabled={answerLoading}
            onClick={handleAnswer}
            style={{ marginLeft: "10px" }}
          >
            {answerLoading ? "Thinking..." : "Ask AI"}
          </button>
        </form>

        {results.length > 0 && (
          <div style={{ marginTop: "20px" }}>
            <h3>Retrieved chunks</h3>
            {results.map((r) => (
              <div key={r.id} style={{ marginBottom: "12px", padding: "10px", border: "1px solid #ccc" }}>
                <div style={{ fontSize: "12px", color: "#666" }}>
                  {r.doc_id} | chunk {r.chunk_id} | distance {r.distance.toFixed(3)}
                </div>
                <div style={{ marginTop: "6px", whiteSpace: "pre-wrap" }}>{r.text}</div>
              </div>
            ))}
          </div>
        )}

        {answer && (
          <div style={{ marginTop: "20px", padding: "10px", border: "1px solid #ccc" }}>
            <h3>Answer</h3>
            <div style={{ marginTop: "10px", whiteSpace: "pre-wrap" }}>{answer}</div>
          </div>
        )}
      </div>
    </div>
  );
};

export default App;

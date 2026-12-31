/* DocuMind AI - frontend application (vanilla JavaScript, no build step) */
"use strict";

const byId = (id) => document.getElementById(id);

const VIEW_META = {
  overview: { title: "Overview", subtitle: "Runtime state and pipeline status" },
  ingestion: { title: "Document Ingestion", subtitle: "Load sample documents or upload PDF and TXT files" },
  chunks: { title: "Chunk Explorer", subtitle: "Inspect chunks, offsets, sources and statistics" },
  evaluation: { title: "Evaluation Dashboard", subtitle: "Measured retrieval quality and diagnostics" },
  recommendation: { title: "Intelligent Recommendation", subtitle: "Transparent, measured strategy recommendation" },
  compare: { title: "Retrieval Comparison", subtitle: "Compare semantic, BM25, hybrid and MMR retrieval on one query" },
  chat: { title: "Document Chat", subtitle: "Grounded answers with source citations" },
  agent: { title: "AI Agent", subtitle: "Single agent with five tools and clear selection labels" },
};

const STRATEGY_LABELS = { fixed: "Fixed-size", recursive: "Recursive", semantic: "Semantic" };
const STRATEGY_COLORS = { fixed: "#6366f1", recursive: "#3b82f6", semantic: "#8b5cf6" };
const MODE_LABELS = { accuracy_first: "Accuracy-first", speed_first: "Speed-first", balanced: "Balanced" };
const METRIC_LABELS = {
  mrr: "MRR",
  "hit_rate@1": "Hit@1",
  "hit_rate@3": "Hit@3",
  "hit_rate@5": "Hit@5",
  "precision@1": "Precision@1",
  "precision@3": "Precision@3",
  "precision@5": "Precision@5",
  "recall@1": "Recall@1",
  "recall@3": "Recall@3",
  "recall@5": "Recall@5",
  avg_similarity: "Average similarity",
  avg_retrieval_latency_ms: "Average retrieval latency (ms)",
  median_retrieval_latency_ms: "Median retrieval latency (ms)",
  chunking_seconds: "Chunking time (s)",
  embedding_seconds: "Embedding time (s)",
  index_build_seconds: "Index build time (s)",
  index_storage_bytes: "Index storage (bytes)",
};
const MODE_BADGES = {
  extractive: "Extractive response · not LLM-generated",
  generative: "Generative RAG · local Ollama",
  extractive_fallback: "Extractive fallback · not LLM-generated",
  insufficient_evidence: "Insufficient evidence",
};
const SUGGESTED_QUESTIONS = [
  "What is retrieval augmented generation?",
  "What is machine learning?",
  "What is Python used for?",
  "How does semantic chunking split text?",
];
const RETRIEVAL_METHODS = ["semantic", "bm25", "hybrid", "mmr"];
const METHOD_LABELS = {
  semantic: "Semantic",
  bm25: "BM25",
  hybrid: "Hybrid (RRF)",
  mmr: "MMR",
};
const METHOD_COLORS = {
  semantic: "#6366f1",
  bm25: "#22d3ee",
  hybrid: "#3b82f6",
  mmr: "#8b5cf6",
};
const SCORE_NAME = {
  semantic: "cosine similarity",
  bm25: "BM25 score",
  hybrid: "RRF score",
  mmr: "MMR score",
};
const METHOD_DESCRIPTIONS = {
  semantic: "Dense semantic search: ONNX query embedding and cosine similarity in the existing FAISS (or NumPy) index.",
  bm25: "Keyword search with BM25 (k1=1.5, b=0.75). Missing query terms add zero to the score.",
  hybrid: "Reciprocal Rank Fusion of the semantic and BM25 rankings. Equal weights, rank constant k=60.",
  mmr: "Maximal Marginal Relevance re-ranks semantic candidates with existing chunk vectors. Lambda balances relevance and diversity.",
};
const SCORE_HINTS = {
  semantic: "Cosine similarity scale: -1 to 1, higher is better. The min-similarity gate applies to this method only.",
  bm25: "BM25 scale: unbounded, higher is better. Not a cosine similarity. The min-similarity gate is not applied.",
  hybrid: "RRF scale: sum of 1/(60 + rank) from equal-weight lists, higher is better. Not a cosine similarity. The min-similarity gate is not applied.",
  mmr: "MMR scale: objective value for the chosen lambda, higher is better. Not a cosine similarity. The min-similarity gate is not applied.",
};

const AGENT_TOOL_LABELS = {
  auto: "Auto (agent chooses)",
  document_search: "Document Search",
  calculator: "Calculator",
  datetime: "Date and Time",
  summarize: "Document Summarization",
  retrieval_selection: "Retrieval Selection",
};
const AGENT_MODE_BADGES = {
  llm_agent: "LLM-driven selection · JSON prompt",
  rule_based_fallback: "Rule-based selection · offline (no LLM)",
  manual_tool: "Manual tool selection",
};
const AGENT_MODE_CLASSES = {
  llm_agent: "badge badge-green",
  rule_based_fallback: "badge badge-blue",
  manual_tool: "badge badge-amber",
};
const AGENT_EXAMPLES = [
  "What is retrieval augmented generation?",
  "Calculate (12 + 8) * 3 / 5",
  "What is the current date and time in UTC?",
  "Summarize the documents in 5 sentences.",
  "Which retrieval method should I use for exact keyword lookup?",
];

const state = {
  section: "overview",
  source: "sample",
  overview: null,
  sample: null,
  chunks: { strategy: null, document: "all", page: 1, pageSize: 10, search: "", data: null, seq: 0 },
  evaluation: { data: null, busy: false, timer: null },
  recommendation: { mode: "balanced", data: null },
  compare: { busy: false },
  chat: { history: [], busy: false, shellFor: null },
  agent: { history: [], busy: false, tools: null, examplesRendered: false },
};

/* ------------------------------------------------------------------ */
/* DOM helpers (textContent only, no innerHTML for data)              */
/* ------------------------------------------------------------------ */

function appendChildren(node, children) {
  const list = Array.isArray(children) ? children : [children];
  for (const child of list) {
    if (child === null || child === undefined || child === false) continue;
    if (Array.isArray(child)) {
      appendChildren(node, child);
    } else if (child instanceof Node) {
      node.appendChild(child);
    } else {
      node.appendChild(document.createTextNode(String(child)));
    }
  }
}

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = String(value);
    else if (key === "dataset") Object.assign(node.dataset, value);
    else if (key === "style" && typeof value === "object") Object.assign(node.style, value);
    else if (key.startsWith("on") && typeof value === "function") {
      node.addEventListener(key.slice(2), value);
    } else if (value === true) node.setAttribute(key, "");
    else node.setAttribute(key, String(value));
  }
  appendChildren(node, children);
  return node;
}

function clear(node) {
  while (node.firstChild) node.removeChild(node.firstChild);
}

function setAlert(node, message, type = "info") {
  if (!node) return;
  if (!message) {
    clear(node);
    node.className = "";
    return;
  }
  node.className = `alert alert-${type}`;
  node.textContent = String(message);
}

function metricCard(label, value, sub) {
  return el("div", { class: "metric-card" }, [
    el("div", { class: "metric-label", text: label }),
    el("div", { class: "metric-value", text: value }),
    sub ? el("div", { class: "metric-sub", text: sub }) : null,
  ]);
}

function kvRows(rows) {
  const wrap = el("div", { class: "kv" });
  for (const row of rows) {
    wrap.appendChild(
      el("div", { class: "kv-row" }, [
        el("span", { class: "kv-key", text: row.key }),
        el("span", { class: "kv-val" }, row.value instanceof Node ? row.value : String(row.value ?? "n/a")),
      ])
    );
  }
  return wrap;
}

function dataTable(headers, rows) {
  const table = el("table");
  const thead = el("thead");
  const headRow = el("tr");
  const specs = headers.map((h) => (typeof h === "string" ? { label: h, num: false } : h));
  for (const spec of specs) {
    headRow.appendChild(el("th", { class: spec.num ? "num" : null, text: spec.label }));
  }
  thead.appendChild(headRow);
  table.appendChild(thead);
  const tbody = el("tbody");
  if (!rows.length) {
    tbody.appendChild(el("tr", {}, el("td", { colspan: specs.length, class: "hint", text: "No rows." })));
  }
  for (const cells of rows) {
    const tr = el("tr");
    cells.forEach((cell, index) => {
      const td = el("td", { class: specs[index] && specs[index].num ? "num" : null });
      appendChildren(td, cell);
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  }
  table.appendChild(tbody);
  return el("div", { class: "table-wrap" }, table);
}

function emptyState(title, message, buttonLabel, goto) {
  return el("div", { class: "empty-state" }, [
    el("strong", { text: title }),
    el("span", { text: message }),
    buttonLabel ? el("button", { class: "btn btn-primary btn-sm", "data-goto": goto, text: buttonLabel }) : null,
  ]);
}

function loadingBlock(text) {
  return el("div", { class: "panel progress" }, [el("span", { class: "spinner" }), el("span", { text })]);
}

/* ------------------------------------------------------------------ */
/* Formatting helpers                                                 */
/* ------------------------------------------------------------------ */

function fmtNum(value, digits = 3) {
  if (value === null || value === undefined || typeof value !== "number" || !Number.isFinite(value)) return "n/a";
  return value.toFixed(digits);
}

function fmtInt(value) {
  if (value === null || value === undefined || typeof value !== "number" || !Number.isFinite(value)) return "n/a";
  return Math.round(value).toLocaleString("en-US");
}

function fmtBytes(value) {
  if (value === null || value === undefined || typeof value !== "number" || !Number.isFinite(value)) return "n/a";
  if (value < 1024) return `${fmtInt(value)} B`;
  if (value < 1024 * 1024) return `${fmtNum(value / 1024, 1)} KB`;
  return `${fmtNum(value / (1024 * 1024), 2)} MB`;
}

function fmtMs(value) {
  const text = fmtNum(value, 2);
  return text === "n/a" ? text : `${text} ms`;
}

/* ------------------------------------------------------------------ */
/* Toasts and API                                                     */
/* ------------------------------------------------------------------ */

function toast(message, type = "info") {
  const stack = byId("toastStack");
  if (!stack) return;
  const node = el("div", { class: `toast toast-${type}`, text: message });
  stack.appendChild(node);
  setTimeout(() => {
    node.classList.add("hide");
    setTimeout(() => node.remove(), 320);
  }, 4300);
}

async function api(path, options = {}) {
  const opts = { credentials: "same-origin", ...options };
  if (opts.body && !(opts.body instanceof FormData)) {
    opts.headers = { "Content-Type": "application/json", ...(opts.headers || {}) };
    if (typeof opts.body !== "string") opts.body = JSON.stringify(opts.body);
  }
  let response;
  try {
    response = await fetch(path, opts);
  } catch (err) {
    throw new Error("Cannot reach the DocuMind server. Check that the app is running.");
  }
  const contentType = response.headers.get("content-type") || "";
  let payload = null;
  if (contentType.includes("application/json")) {
    try { payload = await response.json(); } catch (err) { payload = null; }
  } else {
    try { payload = await response.text(); } catch (err) { payload = null; }
  }
  if (!response.ok) {
    let message = `Request failed (${response.status})`;
    if (payload && typeof payload === "object" && payload.detail !== undefined) {
      if (typeof payload.detail === "string") message = payload.detail;
      else if (Array.isArray(payload.detail)) {
        message = payload.detail
          .map((item) => (item && item.msg ? item.msg : JSON.stringify(item)))
          .join("; ");
      }
    } else if (typeof payload === "string" && payload.trim()) {
      message = payload.trim().slice(0, 240);
    }
    throw new Error(message);
  }
  return payload;
}

/* ------------------------------------------------------------------ */
/* Navigation and topbar                                              */
/* ------------------------------------------------------------------ */

function toggleSidebar() {
  if (window.matchMedia("(max-width: 900px)").matches) {
    document.body.classList.toggle("sidebar-open");
  } else {
    document.body.classList.toggle("sidebar-collapsed");
  }
}

function navigate(section) {
  if (!VIEW_META[section]) section = "overview";
  state.section = section;
  document.querySelectorAll(".view").forEach((view) => {
    view.classList.toggle("active", view.dataset.view === section);
  });
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.goto === section);
  });
  byId("pageTitle").textContent = VIEW_META[section].title;
  byId("pageSubtitle").textContent = VIEW_META[section].subtitle;
  document.body.classList.remove("sidebar-open");
  loaders[section]();
}

function updateChips(data) {
  const runtime = data.runtime || {};
  const emb = runtime.embedding;
  const chipEmbedding = byId("chipEmbedding");
  const chipStore = byId("chipStore");
  if (emb) {
    chipEmbedding.textContent = `Embedding: ${emb.model_name} · ${emb.backend}`;
    chipEmbedding.title = `${emb.embedding_id} · ${emb.dimension} dims · ${emb.is_neural ? "neural" : "lexical fallback (not neural)"}`;
  } else {
    chipEmbedding.textContent = "Embedding: unavailable";
    chipEmbedding.title = runtime.embedding_error || "";
  }
  const store = data.indexed ? data.pipeline.active_store : runtime.resolved_store_backend;
  chipStore.textContent = `Store: ${store}`;
  chipStore.title = `Store choice: ${runtime.store_backend_choice || "auto"} · FAISS available: ${runtime.faiss_available ? "yes" : "no"}`;
}

/* ------------------------------------------------------------------ */
/* Overview                                                           */
/* ------------------------------------------------------------------ */

async function loadOverview() {
  try {
    const data = await api("/api/overview");
    state.overview = data;
    renderOverview(data);
    updateChips(data);
  } catch (err) {
    setAlert(byId("overviewAlert"), `Could not load overview: ${err.message}`, "error");
  }
}

function renderOverview(data) {
  const runtime = data.runtime || {};
  const emb = runtime.embedding;
  const pipeline = data.pipeline || {};
  const metrics = byId("overviewMetrics");
  clear(metrics);
  const cards = [
    ["Documents", fmtInt(data.documents.count_files), `${fmtInt(data.documents.count_units)} loaded unit(s)` + (data.pending.count_files ? ` · ${data.pending.count_files} pending upload(s)` : "")],
    ["Chunks", pipeline.indexed ? fmtInt(pipeline.total_chunks) : "0", pipeline.indexed ? `${pipeline.strategies.length} strategies indexed` : "not indexed"],
    ["Embedding model", emb ? emb.model_name : "unavailable", emb ? `${emb.dimension} dims · ${emb.backend}` : (runtime.embedding_error || "")],
    ["Vector store", pipeline.indexed ? pipeline.active_store : runtime.resolved_store_backend, "cosine similarity"],
    ["Evaluation", data.evaluation ? data.evaluation.dataset_label : "not run", data.evaluation ? `${data.evaluation.collection_label} · ${data.evaluation.created_at}` : "Run one in the Evaluation Dashboard"],
    ["Ollama (optional)", runtime.ollama && runtime.ollama.available ? "available" : "not available", runtime.ollama && runtime.ollama.available ? `${(runtime.ollama.models || []).length} local model(s)` : "generative mode falls back to extractive"],
  ];
  for (const [label, value, sub] of cards) metrics.appendChild(metricCard(label, value, sub));

  setAlert(byId("overviewAlert"), data.invalidation_message || "", "warning");

  const runtimePanel = byId("runtimePanel");
  clear(runtimePanel);
  if (emb) {
    runtimePanel.appendChild(kvRows([
      { key: "Embedding backend", value: emb.backend },
      { key: "Embedding model", value: emb.model_name },
      { key: "Dimensions", value: String(emb.dimension) },
      { key: "Embedding type", value: emb.is_neural ? "neural (ONNX Runtime, CPU)" : "lexical fallback (not neural)" },
      { key: "Embedding identity", value: el("code", { text: emb.embedding_id }) },
      { key: "Model initialization", value: `${fmtNum(emb.initialization_seconds, 2)} s (measured once, cached)` },
      { key: "FAISS available", value: runtime.faiss_available ? "yes" : "no (NumPy fallback)" },
      { key: "Resolved store backend", value: `${runtime.resolved_store_backend} (choice: ${runtime.store_backend_choice})` },
      { key: "Ollama (local LLM)", value: runtime.ollama && runtime.ollama.available ? `available · models: ${(runtime.ollama.models || []).join(", ") || "none"}` : `not available (${(runtime.ollama && runtime.ollama.error) || "no response"})` },
      { key: "Python", value: runtime.python || "n/a" },
    ]));
  } else {
    setAlert(runtimePanel, runtime.embedding_error || "Embedding model is not available.", "error");
  }

  const collectionPanel = byId("collectionPanel");
  clear(collectionPanel);
  collectionPanel.appendChild(kvRows([
    { key: "Status", value: pipeline.status_text || "not processed" },
    { key: "Collection", value: pipeline.collection_label || "none" },
    { key: "Source", value: pipeline.doc_source || "n/a" },
    { key: "Chunk settings", value: pipeline.indexed ? `chunk_size=${pipeline.chunk_size}, overlap=${pipeline.overlap}` : "not processed" },
    { key: "Indexed strategies", value: pipeline.indexed ? pipeline.strategies.join(", ") : "none" },
    { key: "Embedding backend (indexes)", value: pipeline.embedding_backend || "n/a" },
    { key: "Vector store", value: pipeline.indexed ? pipeline.active_store : "n/a" },
    { key: "Processed at", value: pipeline.processed_at || "n/a" },
    { key: "Pending uploads", value: data.pending.count_files ? `${data.pending.count_files} file(s): ${data.pending.file_names.join(", ")}` : "none" },
    { key: "Chat history", value: `${data.chat_count} turn(s)` },
  ]));
  if (pipeline.summary) {
    collectionPanel.appendChild(el("p", { class: "hint", style: { marginTop: "10px" }, text: pipeline.summary }));
  }

  const docsWrap = byId("overviewDocs");
  clear(docsWrap);
  byId("overviewDocsHint").textContent = data.documents.count_files
    ? `${data.documents.count_files} file(s) · ${data.documents.count_units} unit(s)`
    : "no documents processed yet";
  if (!data.documents.rows.length) {
    docsWrap.appendChild(emptyState(
      "No documents loaded",
      "Process the built-in sample documents or upload PDF and TXT files in Document Ingestion.",
      "Open Document Ingestion",
      "ingestion"
    ));
    return;
  }
  const rows = data.documents.rows.map((row) => [
    row.file_name,
    row.file_type,
    row.pages === null || row.pages === undefined ? "n/a" : String(row.pages),
    fmtInt(row.characters),
    el("span", { class: "file-preview", text: row.preview }),
  ]);
  docsWrap.appendChild(dataTable(
    ["File", "Type", { label: "Pages", num: true }, { label: "Characters", num: true }, "Preview"],
    rows
  ));
}

/* ------------------------------------------------------------------ */
/* Document Ingestion                                                 */
/* ------------------------------------------------------------------ */

let sampleRendered = false;

function setSource(source) {
  state.source = source;
  document.querySelectorAll(".source-tab").forEach((tab) => {
    const active = tab.dataset.source === source;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", active ? "true" : "false");
  });
  byId("sampleSourcePanel").classList.toggle("hidden", source !== "sample");
  byId("uploadSourcePanel").classList.toggle("hidden", source !== "upload");
}

function renderSampleFiles() {
  const wrap = byId("sampleFiles");
  clear(wrap);
  if (!state.sample) return;
  const list = el("div", { class: "file-list" });
  for (const row of state.sample.files) {
    list.appendChild(el("div", { class: "file-card" }, [
      el("div", { class: "file-card-head" }, [
        el("span", { class: "file-name", text: row.file_name }),
        el("span", { class: "chunk-tag", text: row.file_type }),
        row.pages !== null && row.pages !== undefined ? el("span", { class: "file-meta", text: `${row.pages} page(s)` }) : null,
        el("span", { class: "file-meta", text: `${fmtInt(row.characters)} chars` }),
      ]),
      el("div", { class: "file-preview", text: row.preview }),
    ]));
  }
  wrap.appendChild(list);
}

function renderPendingFiles(rows) {
  const wrap = byId("pendingFiles");
  clear(wrap);
  if (!rows || !rows.length) {
    wrap.appendChild(el("p", { class: "hint", style: { marginTop: "10px" }, text: "No pending upload files in this session." }));
    return;
  }
  wrap.appendChild(el("p", { class: "hint", style: { marginTop: "10px" }, text: `${rows.length} pending file(s). Uploading again replaces the pending set.` }));
  const list = el("div", { class: "file-list" });
  for (const row of rows) {
    list.appendChild(el("div", { class: "file-card" }, [
      el("div", { class: "file-card-head" }, [
        el("span", { class: "file-name", text: row.file_name }),
        el("span", { class: "chunk-tag", text: row.file_type }),
        row.pages !== null && row.pages !== undefined ? el("span", { class: "file-meta", text: `${row.pages} page(s)` }) : null,
        el("span", { class: "file-meta", text: `${fmtInt(row.characters)} chars` }),
      ]),
      el("div", { class: "file-preview", text: row.preview }),
    ]));
  }
  wrap.appendChild(list);
}

function renderIngestResult(overview) {
  const wrap = byId("ingestResult");
  clear(wrap);
  const pipeline = overview.pipeline || {};
  if (!pipeline.indexed) {
    wrap.appendChild(emptyState(
      "No indexes yet",
      "Process the sample documents or uploaded files above to build fixed, recursive and semantic indexes.",
      null
    ));
    return;
  }
  wrap.appendChild(el("div", {
    class: "alert alert-info",
    text: `Current collection: ${pipeline.collection_label} · settings chunk_size=${pipeline.chunk_size}, overlap=${pipeline.overlap} · indexed strategies: ${pipeline.strategies.join(", ")}`,
  }));
  if (overview.invalidation_message) {
    wrap.appendChild(el("div", { class: "alert alert-warning", text: overview.invalidation_message }));
  }
  const headers = [
    "Strategy",
    { label: "Chunks", num: true },
    { label: "Avg size", num: true },
    { label: "Min size", num: true },
    { label: "Max size", num: true },
    { label: "Chunking (s)", num: true },
    { label: "Embedding (s)", num: true },
    { label: "Index build (s)", num: true },
    "Store",
  ];
  const rows = (pipeline.strategy_rows || []).map((row) => [
    `${row.strategy_label || row.strategy} (${row.strategy})`,
    fmtInt(row.total_chunks),
    fmtNum(row.average_chunk_size, 1),
    fmtInt(row.min_chunk_size),
    fmtInt(row.max_chunk_size),
    fmtNum(row.chunking_seconds, 4),
    fmtNum(row.embedding_seconds, 4),
    fmtNum(row.index_build_seconds, 4),
    row.store_backend,
  ]);
  wrap.appendChild(dataTable(headers, rows));
  if (pipeline.summary) {
    wrap.appendChild(el("p", { class: "hint", style: { marginTop: "10px" }, text: pipeline.summary }));
  }
  wrap.appendChild(el("div", { class: "action-row" }, [
    el("button", { class: "btn btn-ghost btn-sm", "data-goto": "chunks", text: "Open Chunk Explorer" }),
    el("button", { class: "btn btn-ghost btn-sm", "data-goto": "evaluation", text: "Open Evaluation Dashboard" }),
  ]));
}

async function refreshIngestionData() {
  const overview = await api("/api/overview");
  state.overview = overview;
  updateChips(overview);
  renderPendingFiles(overview.pending.rows);
  renderIngestResult(overview);
}

async function loadIngestion() {
  try {
    if (!state.sample) {
      state.sample = await api("/api/documents/sample");
    }
    if (!sampleRendered) {
      renderSampleFiles();
      sampleRendered = true;
    }
    setSource(state.source);
    await refreshIngestionData();
  } catch (err) {
    setAlert(byId("ingestAlert"), err.message, "error");
  }
}

function syncStrategyPick() {
  const all = byId("processAll").checked;
  document.querySelectorAll("#strategyPick input[type=checkbox]").forEach((box) => {
    if (all) box.checked = true;
    box.disabled = all;
    const card = box.closest(".strategy-card");
    if (card) card.classList.toggle("disabled", all);
  });
}

function collectStrategies() {
  if (byId("processAll").checked) return ["fixed", "recursive", "semantic"];
  return Array.from(document.querySelectorAll("#strategyPick input[type=checkbox]:checked")).map((box) => box.value);
}

function startElapsed(container, textNode, prefix) {
  const started = Date.now();
  const update = () => {
    const seconds = ((Date.now() - started) / 1000).toFixed(1);
    textNode.textContent = `${prefix} ${seconds}s elapsed`;
  };
  update();
  container.classList.remove("hidden");
  return setInterval(update, 200);
}

async function processDocuments() {
  if (byId("processBtn").disabled) return;
  const source = state.source;
  const chunk_size = parseInt(byId("chunkSize").value, 10);
  const overlap = parseInt(byId("chunkOverlap").value, 10);
  if (!Number.isInteger(chunk_size) || !Number.isInteger(overlap)) {
    setAlert(byId("ingestAlert"), "Chunk size and overlap must be whole numbers.", "error");
    return;
  }
  if (chunk_size < 50 || chunk_size > 5000) {
    setAlert(byId("ingestAlert"), "Chunk size must be between 50 and 5000 characters.", "error");
    return;
  }
  if (overlap < 0 || overlap >= chunk_size) {
    setAlert(byId("ingestAlert"), "Chunk overlap must be 0 or more and smaller than the chunk size.", "error");
    return;
  }
  const strategies = collectStrategies();
  if (!strategies.length) {
    setAlert(byId("ingestAlert"), "Select at least one chunking strategy.", "error");
    return;
  }
  if (source === "upload" && !(state.overview && state.overview.pending && state.overview.pending.count_files > 0)) {
    setAlert(byId("ingestAlert"), "Upload at least one PDF or TXT file first.", "error");
    return;
  }
  const button = byId("processBtn");
  const progress = byId("processProgress");
  const progressText = byId("processProgressText");
  button.disabled = true;
  setAlert(byId("ingestAlert"), "", "info");
  const timer = startElapsed(progress, progressText, "Chunking, embedding and indexing...");
  try {
    const result = await api("/api/documents/process", {
      method: "POST",
      body: { source, chunk_size, overlap, strategies, process_all: byId("processAll").checked },
    });
    clearInterval(timer);
    progress.classList.add("hidden");
    toast("Documents processed and indexes built.", "success");
    const message = `Processed ${result.files} file(s) / ${result.units} document unit(s) in ${fmtNum(result.total_seconds, 2)}s. Indexed strategies: ${result.strategies.join(", ")}.`;
    setAlert(byId("ingestAlert"), message, "success");
    state.chunks = { ...state.chunks, strategy: null, document: "all", page: 1, search: "", data: null };
    byId("chunkSearch").value = "";
    await refreshIngestionData();
  } catch (err) {
    clearInterval(timer);
    progress.classList.add("hidden");
    setAlert(byId("ingestAlert"), err.message, "error");
    toast(err.message, "error");
  } finally {
    button.disabled = false;
  }
}

let uploadBusy = false;

async function uploadFiles(fileList) {
  const files = Array.from(fileList || []);
  if (!files.length || uploadBusy) return;
  uploadBusy = true;
  setAlert(byId("uploadError"), "Uploading and validating files...", "info");
  const form = new FormData();
  files.forEach((file) => form.append("files", file, file.name));
  try {
    const result = await api("/api/documents/upload", { method: "POST", body: form });
    setAlert(byId("uploadError"), `Loaded ${result.count} file(s) / ${result.units} document unit(s). Preview is shown below.`, "success");
    toast("Files uploaded and validated.", "success");
    await refreshIngestionData();
  } catch (err) {
    setAlert(byId("uploadError"), err.message, "error");
    toast(err.message, "error");
  } finally {
    uploadBusy = false;
    byId("fileInput").value = "";
  }
}

/* ------------------------------------------------------------------ */
/* Chunk Explorer                                                     */
/* ------------------------------------------------------------------ */

async function loadChunks() {
  const chunksState = state.chunks;
  const seq = ++chunksState.seq;
  const params = new URLSearchParams();
  if (chunksState.strategy) params.set("strategy", chunksState.strategy);
  if (chunksState.document && chunksState.document !== "all") params.set("document", chunksState.document);
  params.set("page", String(chunksState.page));
  params.set("page_size", String(chunksState.pageSize));
  if (chunksState.search) params.set("search", chunksState.search);

  try {
    const data = await api(`/api/chunks?${params.toString()}`);
    if (seq !== chunksState.seq) return;
    chunksState.data = data;
    chunksState.strategy = data.strategy;
    chunksState.document = data.document_filter;
    chunksState.page = data.page;
    chunksState.pageSize = data.page_size;
    renderChunks(data);
  } catch (err) {
    if (seq !== chunksState.seq) return;
    chunksState.data = null;
    byId("chunksContent").classList.add("hidden");
    const emptyWrap = byId("chunksEmpty");
    clear(emptyWrap);
    emptyWrap.classList.remove("hidden");
    emptyWrap.appendChild(emptyState("No chunks to show", err.message, "Open Document Ingestion", "ingestion"));
  }
}

function renderChunks(data) {
  byId("chunksEmpty").classList.add("hidden");
  const content = byId("chunksContent");
  content.classList.remove("hidden");

  const strategySelect = byId("chunkStrategy");
  clear(strategySelect);
  for (const name of data.strategies) {
    strategySelect.appendChild(el("option", { value: name, text: `${STRATEGY_LABELS[name] || name} (${name})` }));
  }
  strategySelect.value = data.strategy;

  const documentSelect = byId("chunkDocument");
  clear(documentSelect);
  documentSelect.appendChild(el("option", { value: "all", text: "All documents" }));
  for (const name of data.documents) {
    documentSelect.appendChild(el("option", { value: name, text: name }));
  }
  documentSelect.value = data.document_filter;
  byId("chunkPageSize").value = String(data.page_size);

  const statsWrap = byId("chunkStats");
  clear(statsWrap);
  const stats = data.stats;
  const filterNote = data.total_filtered !== data.total_in_strategy
    ? `${data.total_filtered} after filters`
    : `${data.total_in_strategy} in strategy`;
  statsWrap.appendChild(metricCard("Total chunks", fmtInt(data.total_in_strategy), filterNote));
  statsWrap.appendChild(metricCard("Average size", fmtNum(stats.average_size, 1), "characters (filtered chunks)"));
  statsWrap.appendChild(metricCard("Minimum size", fmtInt(stats.min_size), "characters"));
  statsWrap.appendChild(metricCard("Maximum size", fmtInt(stats.max_size), "characters"));
  statsWrap.appendChild(metricCard("Chunking time", stats.chunking_time === null || stats.chunking_time === undefined ? "n/a" : `${fmtNum(stats.chunking_time, 4)} s`, data.strategy_label || data.strategy));
  statsWrap.appendChild(metricCard("Embedding backend", stats.embedding_backend, stats.embedding_backend_key));
  statsWrap.appendChild(metricCard("Vector store", stats.vector_store_backend, "cosine similarity"));

  const list = byId("chunkList");
  clear(list);
  if (!data.chunks.length) {
    list.appendChild(emptyState("No chunks match this filter", "Change the strategy, document filter or search text.", null));
  } else {
    for (const chunk of data.chunks) {
      const pageText = chunk.page_number === null || chunk.page_number === undefined ? "no page" : `page ${chunk.page_number}`;
      list.appendChild(el("article", { class: "chunk-card" }, [
        el("div", { class: "chunk-head" }, [
          el("span", { class: "chunk-id", text: chunk.chunk_id }),
          el("span", { class: "chunk-tag", text: chunk.source }),
          el("span", { class: "chunk-tag", text: pageText }),
          el("span", { class: "chunk-tag", text: `chars ${chunk.start_char}:${chunk.end_char}` }),
          el("span", { class: "chunk-tag", text: `${fmtInt(chunk.length)} chars` }),
          el("span", { class: "chunk-tag", text: `${STRATEGY_LABELS[chunk.strategy] || chunk.strategy} (${chunk.strategy})` }),
        ]),
        el("div", { class: "chunk-text", text: chunk.text }),
      ]));
    }
  }

  const pagination = byId("chunkPagination");
  clear(pagination);
  const start = data.total_filtered ? (data.page - 1) * data.page_size + 1 : 0;
  const end = Math.min(data.total_filtered, data.page * data.page_size);
  const info = `Showing ${start}-${end} of ${fmtInt(data.total_filtered)} chunk(s) · Page ${data.page} of ${data.pages}`;
  const actions = el("div", { class: "pagination-actions" }, [
    el("button", {
      class: "btn btn-ghost btn-sm",
      text: "Previous",
      disabled: data.page <= 1,
      onclick: () => { state.chunks.page = Math.max(1, data.page - 1); loadChunks(); },
    }),
    el("button", {
      class: "btn btn-ghost btn-sm",
      text: "Next",
      disabled: data.page >= data.pages,
      onclick: () => { state.chunks.page = Math.min(data.pages, data.page + 1); loadChunks(); },
    }),
  ]);
  pagination.appendChild(el("span", { class: "hint", text: info }));
  pagination.appendChild(actions);
}

/* ------------------------------------------------------------------ */
/* Evaluation Dashboard                                               */
/* ------------------------------------------------------------------ */

function renderSampleInfo(info) {
  const wrap = byId("sampleDatasetInfo");
  clear(wrap);
  const types = Object.entries(info.question_type_counts || {}).map(([k, v]) => `${k}: ${v}`).join(" · ");
  const categories = Object.entries(info.category_counts || {}).map(([k, v]) => `${k}: ${v}`).join(" · ");
  wrap.appendChild(kvRows([
    { key: "Dataset version", value: info.version },
    { key: "Questions", value: `${info.answerable_count} answerable · ${info.unanswerable_count} unanswerable (diagnostic only)` },
    { key: "Question types", value: types || "n/a" },
    { key: "Categories", value: categories || "n/a" },
    { key: "Documents", value: (info.documents || []).join(", ") },
    { key: "Settings", value: `chunk_size=${info.default_chunk_size}, overlap=${info.default_overlap} · all three strategies` },
  ]));
}

function renderEvalCurrent(overview) {
  const wrap = byId("evalCurrentInfo");
  clear(wrap);
  const pipeline = overview.pipeline || {};
  if (!pipeline.indexed) {
    wrap.appendChild(emptyState("No documents processed yet", "Process sample or uploaded documents in Document Ingestion to see collection statistics.", "Open Document Ingestion", "ingestion"));
  } else {
    wrap.appendChild(kvRows([
      { key: "Collection", value: pipeline.collection_label },
      { key: "Indexed strategies", value: pipeline.strategies.join(", ") },
      { key: "Settings", value: `chunk_size=${pipeline.chunk_size}, overlap=${pipeline.overlap}` },
      { key: "Total chunks", value: fmtInt(pipeline.total_chunks) },
      { key: "Embedding backend", value: pipeline.embedding_backend },
      { key: "Vector store", value: pipeline.active_store },
    ]));
    wrap.appendChild(el("p", { class: "hint", style: { marginTop: "8px" }, text: "Collection statistics only. They are not retrieval accuracy." }));
    const missing = ["fixed", "recursive", "semantic"].filter((name) => !pipeline.strategies.includes(name));
    if (missing.length) {
      wrap.appendChild(el("div", { class: "alert alert-warning", text: `Process all three strategies (fixed, recursive, semantic) before a custom evaluation. Missing: ${missing.join(", ")}` }));
    }
  }
  renderCustomEvalBox(pipeline);
}

function renderCustomEvalBox(pipeline) {
  const box = byId("customEvalBox");
  clear(box);
  if (!pipeline.indexed) return;
  const missing = ["fixed", "recursive", "semantic"].filter((name) => !pipeline.strategies.includes(name));
  if (missing.length) return;
  box.appendChild(el("h3", { style: { marginTop: "18px" }, text: "Custom labeled evaluation" }));
  box.appendChild(el("p", {
    class: "hint",
    text: "Choose a JSON file with evidence-labeled questions for the current documents (same format as data/eval/eval_questions.json). Without valid labels, no accuracy score or accuracy-based recommendation is calculated.",
  }));
  box.appendChild(el("label", { style: { marginTop: "10px" }, text: "Labeled questions (JSON)" }, el("input", { type: "file", id: "customEvalFile", accept: ".json,application/json" })));
  box.appendChild(el("div", { class: "action-row" }, [
    el("button", { class: "btn btn-primary btn-sm", id: "runCustomEvalBtn", text: "Run custom evaluation", onclick: runCustomEvaluation }),
  ]));
}

async function runCustomEvaluation() {
  const input = byId("customEvalFile");
  const file = input && input.files && input.files[0];
  if (!file) {
    setAlert(byId("evalCustomAlert"), "Choose a labeled JSON file first.", "error");
    return;
  }
  let parsed;
  try {
    parsed = JSON.parse(await file.text());
  } catch (err) {
    setAlert(byId("evalCustomAlert"), `The labels file is not valid JSON: ${err.message}`, "error");
    return;
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    setAlert(byId("evalCustomAlert"), "The labels file must contain a JSON object.", "error");
    return;
  }
  const button = byId("runCustomEvalBtn");
  if (button) button.disabled = true;
  setAlert(byId("evalCustomAlert"), "Validating labels and evaluating the current documents...", "info");
  try {
    await api("/api/evaluation/custom", { method: "POST", body: { dataset: parsed, file_name: file.name } });
    setAlert(byId("evalCustomAlert"), "Custom evaluation finished.", "success");
    toast("Custom evaluation finished.", "success");
    await loadEvaluation();
  } catch (err) {
    setAlert(byId("evalCustomAlert"), err.message, "error");
    toast(err.message, "error");
    if (button) button.disabled = false;
  }
}

async function runSampleEvaluation() {
  if (state.evaluation.busy) return;
  state.evaluation.busy = true;
  const button = byId("runSampleEvalBtn");
  button.disabled = true;
  setAlert(byId("evalSampleAlert"), "", "info");
  const timer = startElapsed(byId("evalProgress"), byId("evalProgressText"), "Running evaluation on CPU...");
  try {
    await api("/api/evaluation/sample", { method: "POST" });
    clearInterval(timer);
    byId("evalProgress").classList.add("hidden");
    setAlert(byId("evalSampleAlert"), "Sample evaluation finished. The metrics come from the built-in labeled evidence passages.", "success");
    toast("Sample evaluation finished.", "success");
    const overview = await api("/api/overview");
    state.overview = overview;
    updateChips(overview);
    renderEvalCurrent(overview);
    await loadEvaluationResults();
  } catch (err) {
    clearInterval(timer);
    byId("evalProgress").classList.add("hidden");
    setAlert(byId("evalSampleAlert"), err.message, "error");
    toast(err.message, "error");
  } finally {
    state.evaluation.busy = false;
    button.disabled = false;
  }
}

async function loadEvaluation() {
  try {
    const info = await api("/api/evaluation/sample-info");
    renderSampleInfo(info);
  } catch (err) {
    setAlert(byId("evalSampleAlert"), err.message, "error");
  }
  try {
    const overview = await api("/api/overview");
    state.overview = overview;
    updateChips(overview);
    renderEvalCurrent(overview);
  } catch (err) {
    setAlert(byId("evalCustomAlert"), err.message, "error");
  }
  await loadEvaluationResults();
}

async function loadEvaluationResults() {
  try {
    const data = await api("/api/evaluation/results");
    state.evaluation.data = data;
    renderEvaluationResults(data);
  } catch (err) {
    state.evaluation.data = null;
    const wrap = byId("evalResults");
    clear(wrap);
    wrap.appendChild(el("div", { class: "panel" }, emptyState(
      "No evaluation results yet",
      err.message,
      null
    )));
  }
}

function qualityBarChart(report) {
  const strategies = Object.keys(report.strategies || {});
  const chart = el("div", { class: "chart-panel" });
  chart.appendChild(el("div", { class: "chart-title", text: "Retrieval quality by strategy" }));
  const legend = el("div", { class: "chart-legend" });
  for (const strategy of strategies) {
    legend.appendChild(el("span", { class: "legend-item" }, [
      el("span", { class: "legend-dot", style: { background: STRATEGY_COLORS[strategy] || "#6366f1" } }),
      `${STRATEGY_LABELS[strategy] || strategy} (${strategy})`,
    ]));
  }
  chart.appendChild(legend);
  const metrics = [
    ["Hit@1", "hit_rate@1"],
    ["Hit@3", "hit_rate@3"],
    ["Hit@5", "hit_rate@5"],
    ["MRR", "mrr"],
    ["Precision@5", "precision@5"],
    ["Recall@5", "recall@5"],
  ];
  for (const [label, key] of metrics) {
    const bars = el("div", { class: "chart-bars" });
    for (const strategy of strategies) {
      const value = (((report.strategies[strategy] || {}).metrics) || {})[key];
      const width = value === null || value === undefined ? 0 : Math.max(0, Math.min(1, Number(value))) * 100;
      bars.appendChild(el("div", { class: "chart-bar-line" }, [
        el("div", { class: "chart-track" }, el("div", {
          class: "chart-fill",
          style: { width: `${width}%`, background: STRATEGY_COLORS[strategy] || "#6366f1" },
        })),
        el("span", { class: "chart-value", text: fmtNum(value, 3) }),
      ]));
    }
    chart.appendChild(el("div", { class: "chart-row" }, [
      el("span", { class: "chart-label", text: label }),
      bars,
    ]));
  }
  return chart;
}

function latencyBarChart(report) {
  const strategies = Object.keys(report.strategies || {});
  const values = strategies.map((strategy) => {
    const value = (((report.strategies[strategy] || {}).performance) || {}).median_retrieval_latency_ms;
    return { strategy, value: typeof value === "number" ? value : null };
  });
  const max = Math.max(0, ...values.map((item) => item.value || 0));
  const chart = el("div", { class: "chart-panel" });
  chart.appendChild(el("div", { class: "chart-title", text: "Median retrieval latency (ms)" }));
  for (const item of values) {
    const width = max > 0 && item.value !== null ? (item.value / max) * 100 : 0;
    chart.appendChild(el("div", { class: "chart-row" }, [
      el("span", { class: "chart-label", text: `${STRATEGY_LABELS[item.strategy] || item.strategy} (${item.strategy})` }),
      el("div", { class: "chart-bar-line" }, [
        el("div", { class: "chart-track" }, el("div", {
          class: "chart-fill",
          style: { width: `${width}%`, background: STRATEGY_COLORS[item.strategy] || "#6366f1" },
        })),
        el("span", { class: "chart-value", text: item.value === null ? "n/a" : `${fmtNum(item.value, 1)} ms` }),
      ]),
    ]));
  }
  return chart;
}

function renderEvaluationResults(data) {
  const wrap = byId("evalResults");
  clear(wrap);
  const report = data.report || {};
  const evaluation = data.evaluation || {};
  const metadata = report.metadata || {};
  const strategies = Object.keys(report.strategies || {});

  const top = el("div", { class: "panel" });
  top.appendChild(el("h3", { text: `Evaluation results · ${evaluation.collection_label || "collection"}` }));
  const meta = el("div", { class: "eval-meta" }, [
    el("span", { class: "badge badge-blue", text: `Dataset: ${evaluation.dataset_label || metadata.dataset_version || "n/a"}` }),
    el("span", { class: "badge", text: `Collection: ${evaluation.collection_label || "n/a"}` }),
    el("span", { class: "badge", text: `Created: ${evaluation.created_at || "n/a"}` }),
    el("span", { class: "badge", text: `Embedding: ${metadata.embedding_backend || "n/a"}` }),
    el("span", { class: "badge", text: `Store: ${metadata.vector_store_backend || "n/a"}` }),
    el("span", { class: "badge", text: `chunk_size=${metadata.chunk_size}, overlap=${metadata.overlap}` }),
    el("span", { class: "badge", text: `Reused indexes: ${metadata.reused_indexes ? "yes" : "no"}` }),
  ]);
  top.appendChild(meta);
  if (!data.matches_current_documents) {
    top.appendChild(el("div", {
      class: "alert alert-warning",
      text: "This evaluation was run on a different document collection than the current one. The metrics describe the evaluated collection only.",
    }));
  }
  top.appendChild(el("div", { class: "eval-actions" }, [
    el("a", { class: "btn btn-primary btn-sm", href: "/api/evaluation/report.json", download: "evaluation_report.json", text: "Download JSON report" }),
    el("a", { class: "btn btn-ghost btn-sm", href: "/api/evaluation/report.csv", download: "metrics_comparison.csv", text: "Download CSV comparison" }),
  ]));

  const headers = [
    "Strategy",
    { label: "Chunks", num: true },
    { label: "Avg size", num: true },
    { label: "Hit@1", num: true },
    { label: "Hit@3", num: true },
    { label: "Hit@5", num: true },
    { label: "MRR", num: true },
    { label: "P@5", num: true },
    { label: "R@5", num: true },
    { label: "Avg sim", num: true },
    { label: "Chunk (s)", num: true },
    { label: "Embed (s)", num: true },
    { label: "Index build (s)", num: true },
    { label: "Median latency (ms)", num: true },
    { label: "Index (KB)", num: true },
  ];
  const rows = strategies.map((strategy) => {
    const item = report.strategies[strategy] || {};
    const metrics = item.metrics || {};
    const performance = item.performance || {};
    const storage = performance.index_storage_bytes;
    return [
      `${item.strategy_label || STRATEGY_LABELS[strategy] || strategy} (${strategy})`,
      fmtInt(performance.chunk_count),
      fmtNum(performance.average_chunk_size, 1),
      fmtNum(metrics["hit_rate@1"], 3),
      fmtNum(metrics["hit_rate@3"], 3),
      fmtNum(metrics["hit_rate@5"], 3),
      fmtNum(metrics.mrr, 3),
      fmtNum(metrics["precision@5"], 3),
      fmtNum(metrics["recall@5"], 3),
      fmtNum(metrics.avg_similarity, 3),
      fmtNum(performance.chunking_seconds, 4),
      fmtNum(performance.embedding_seconds, 4),
      fmtNum(performance.index_build_seconds, 4),
      fmtNum(performance.median_retrieval_latency_ms, 2),
      storage === null || storage === undefined ? "n/a" : fmtNum(storage / 1024, 1),
    ];
  });
  top.appendChild(dataTable(headers, rows));
  top.appendChild(qualityBarChart(report));
  top.appendChild(latencyBarChart(report));

  const directHeaders = [
    "Strategy",
    { label: "Direct Hit@1", num: true },
    { label: "Direct MRR", num: true },
    { label: "Direct R@5", num: true },
    { label: "Paraphrased Hit@1", num: true },
    { label: "Paraphrased MRR", num: true },
    { label: "Paraphrased R@5", num: true },
  ];
  const directRows = strategies.map((strategy) => {
    const item = report.strategies[strategy] || {};
    const direct = item.metrics_direct || {};
    const para = item.metrics_paraphrased || {};
    return [
      `${STRATEGY_LABELS[strategy] || strategy} (${strategy})`,
      fmtNum(direct["hit_rate@1"], 3),
      fmtNum(direct.mrr, 3),
      fmtNum(direct["recall@5"], 3),
      fmtNum(para["hit_rate@1"], 3),
      fmtNum(para.mrr, 3),
      fmtNum(para["recall@5"], 3),
    ];
  });
  top.appendChild(el("div", { class: "chart-title", style: { marginTop: "16px" }, text: "Direct vs paraphrased questions" }));
  top.appendChild(dataTable(directHeaders, directRows));

  const unanswerableNotes = strategies.map((strategy) => {
    const item = report.strategies[strategy] || {};
    const avgTop = (item.unanswerable || {}).average_top_score;
    return avgTop === null || avgTop === undefined ? `${strategy}: n/a` : `${strategy}: avg top score ${fmtNum(avgTop, 3)}`;
  });
  top.appendChild(el("p", {
    class: "hint",
    style: { marginTop: "12px" },
    text: `Unanswerable questions (diagnostic only, not in metrics): ${unanswerableNotes.join(" · ")}`,
  }));
  const notes = (metadata.notes || []).slice();
  notes.push("Average similarity is a diagnostic value and not retrieval accuracy.");
  if (metadata.timing_methodology) notes.push(metadata.timing_methodology);
  top.appendChild(el("ul", { class: "reasons-list", style: { marginTop: "10px" } },
    notes.map((note) => el("li", { text: note }))
  ));
  wrap.appendChild(top);
}

/* ------------------------------------------------------------------ */
/* Intelligent Recommendation                                         */
/* ------------------------------------------------------------------ */

async function loadRecommendation() {
  const mode = state.recommendation.mode;
  document.querySelectorAll(".mode-tab").forEach((tab) => {
    tab.classList.toggle("active", tab.dataset.mode === mode);
  });
  const body = byId("recommendationBody");
  clear(body);
  body.appendChild(loadingBlock("Loading recommendation..."));
  try {
    const data = await api(`/api/recommendation?mode=${encodeURIComponent(mode)}`);
    state.recommendation.data = data;
    renderRecommendation(data);
  } catch (err) {
    state.recommendation.data = null;
    clear(body);
    body.appendChild(el("div", { class: "panel" }, emptyState(
      "No recommendation yet",
      err.message,
      "Open Evaluation Dashboard",
      "evaluation"
    )));
  }
}

function formatMetricValue(key, value) {
  if (value === null || value === undefined || typeof value !== "number" || !Number.isFinite(value)) return "n/a";
  if (key === "index_storage_bytes") return `${fmtInt(value)} (${fmtBytes(value)})`;
  if (key === "avg_retrieval_latency_ms") return `${fmtNum(value, 2)} ms`;
  if (key.endsWith("_seconds")) return `${fmtNum(value, 4)} s`;
  return fmtNum(value, 4);
}

function renderRecommendation(data) {
  const body = byId("recommendationBody");
  clear(body);
  const rec = data.recommendation || {};
  const raw = data.recommendation_input || {};
  const evaluation = data.evaluation || {};
  const ranking = rec.ranking || [];
  const scores = rec.scores || {};
  const normalized = rec.normalized_metrics || {};
  const weights = rec.weights_used || {};
  const recommended = rec.recommended_strategy;

  const metrics = el("div", { class: "metric-grid" }, [
    metricCard("Recommended strategy", recommended || "n/a", `${STRATEGY_LABELS[recommended] || recommended || ""} · weighted score ${fmtNum(scores[recommended], 4)}`),
    metricCard("Mode", data.mode_label || MODE_LABELS[data.mode] || data.mode, "Transparent weighted scoring"),
    metricCard("Tie", rec.tie ? "yes" : "no", rec.tie ? "Tie broken by fixed strategy order" : "No tie in the weighted scores"),
    metricCard("Strategies evaluated", String(ranking.length), evaluation.dataset_label || "n/a"),
  ]);
  body.appendChild(metrics);

  const panel = el("div", { class: "panel" });
  panel.appendChild(el("div", { class: "eval-meta" }, [
    el("span", { class: "badge badge-blue", text: `Dataset: ${evaluation.dataset_label || "n/a"}` }),
    el("span", { class: "badge", text: `Collection: ${evaluation.collection_label || "n/a"}` }),
    el("span", { class: "badge", text: `Created: ${evaluation.created_at || "n/a"}` }),
    el("span", { class: "badge", text: `Mode: ${data.mode_label || data.mode}` }),
  ]));
  if (!data.matches_current_documents) {
    panel.appendChild(el("div", {
      class: "alert alert-warning",
      text: "This evaluation belongs to a different document collection than the current one. The recommendation describes the evaluated collection only.",
    }));
  }

  panel.appendChild(el("h3", { style: { marginTop: "12px" }, text: "Strategy ranking" }));
  panel.appendChild(dataTable(
    [{ label: "Rank", num: true }, "Strategy", { label: "Weighted score", num: true }],
    ranking.map((strategy, index) => [
      String(index + 1),
      `${STRATEGY_LABELS[strategy] || strategy} (${strategy})`,
      fmtNum(scores[strategy], 6),
    ])
  ));

  panel.appendChild(el("h3", { style: { marginTop: "18px" }, text: "Normalized metrics used (0-1, higher is better)" }));
  const normHeaders = ["Metric", { label: "Weight", num: true }, ...ranking.map((s) => ({ label: `${STRATEGY_LABELS[s] || s} (${s})`, num: true }))];
  const normRows = Object.entries(weights).map(([metric, weight]) => [
    METRIC_LABELS[metric] || metric,
    fmtNum(weight, 4),
    ...ranking.map((strategy) => fmtNum((normalized[strategy] || {})[metric], 4)),
  ]);
  panel.appendChild(dataTable(normHeaders, normRows));

  panel.appendChild(el("h3", { style: { marginTop: "18px" }, text: "Measured values" }));
  const measuredKeys = [
    "mrr", "hit_rate@1", "hit_rate@3", "hit_rate@5",
    "avg_retrieval_latency_ms", "chunking_seconds", "embedding_seconds",
    "index_build_seconds", "index_storage_bytes",
  ];
  const measuredHeaders = ["Metric", ...ranking.map((s) => ({ label: `${STRATEGY_LABELS[s] || s} (${s})`, num: true }))];
  const measuredRows = measuredKeys.map((key) => [
    METRIC_LABELS[key] || key,
    ...ranking.map((strategy) => formatMetricValue(key, (raw[strategy] || {})[key])),
  ]);
  panel.appendChild(dataTable(measuredHeaders, measuredRows));

  const hasTolerance = rec.tolerances_used && Object.keys(rec.tolerances_used).length > 0;
  if (hasTolerance || rec.equal_within_tolerance) {
    const details = el("details", { style: { marginTop: "14px" } }, el("summary", { text: "Tolerance details" }));
    const rows = [];
    if (hasTolerance) {
      const parts = Object.entries(rec.tolerances_used).map(([metric, value]) => `${METRIC_LABELS[metric] || metric}: ${value}`);
      rows.push({ key: "Tolerances used", value: parts.join(" · ") });
    }
    if (rec.equal_within_tolerance) {
      const eq = rec.equal_within_tolerance;
      let text;
      if (Array.isArray(eq)) text = eq.join(", ") || "none";
      else if (typeof eq === "object") text = Object.entries(eq).map(([k, v]) => `${METRIC_LABELS[k] || k}: ${v}`).join(" · ") || "none";
      else text = String(eq);
      rows.push({ key: "Treated as equal within tolerance", value: text });
    }
    details.appendChild(kvRows(rows));
    panel.appendChild(details);
  }

  panel.appendChild(el("h3", { style: { marginTop: "18px" }, text: "Reasons" }));
  panel.appendChild(el("ul", { class: "reasons-list" }, (rec.reasons || []).map((reason) => el("li", { text: reason }))));

  panel.appendChild(el("h3", { style: { marginTop: "18px" }, text: "Limitations" }));
  panel.appendChild(el("ul", { class: "limits-list" }, (rec.limitations || []).map((item) => el("li", { text: item }))));

  panel.appendChild(el("p", { class: "hint", style: { marginTop: "14px" }, text: data.scope_note || "" }));
  body.appendChild(panel);
}

/* ------------------------------------------------------------------ */
/* Retrieval Comparison                                               */
/* ------------------------------------------------------------------ */

let compareSuggestionsRendered = false;

async function loadCompare() {
  const emptyWrap = byId("compareEmpty");
  try {
    const overview = await api("/api/overview");
    state.overview = overview;
    updateChips(overview);
    if (!overview.indexed) {
      byId("compareContent").classList.add("hidden");
      clear(emptyWrap);
      emptyWrap.classList.remove("hidden");
      emptyWrap.appendChild(emptyState(
        "No indexes yet",
        "Process documents in Document Ingestion before comparing retrieval methods.",
        "Open Document Ingestion",
        "ingestion"
      ));
      return;
    }
    emptyWrap.classList.add("hidden");
    byId("compareContent").classList.remove("hidden");
    populateCompareStrategies(overview);
    renderCompareSuggestions();
  } catch (err) {
    byId("compareContent").classList.add("hidden");
    clear(emptyWrap);
    emptyWrap.classList.remove("hidden");
    emptyWrap.appendChild(emptyState("Could not load retrieval comparison", err.message, null));
  }
}

function populateCompareStrategies(overview) {
  const select = byId("compareStrategy");
  const previous = select.value;
  clear(select);
  const values = [];
  for (const strategy of (overview.pipeline || {}).strategies || []) {
    select.appendChild(el("option", {
      value: strategy,
      text: `${STRATEGY_LABELS[strategy] || strategy} (${strategy})`,
    }));
    values.push(strategy);
  }
  if (previous && values.includes(previous)) {
    select.value = previous;
  } else if (overview.recommended_strategy && values.includes(overview.recommended_strategy)) {
    select.value = overview.recommended_strategy;
  }
}

function renderCompareSuggestions() {
  if (compareSuggestionsRendered) return;
  const wrap = byId("compareSuggestions");
  clear(wrap);
  for (const question of SUGGESTED_QUESTIONS) {
    wrap.appendChild(el("button", {
      type: "button",
      class: "suggestion-chip",
      text: question,
      onclick: () => {
        byId("compareQuery").value = question;
        byId("compareQuery").focus();
      },
    }));
  }
  compareSuggestionsRendered = true;
}

function retrievalTimeChart(outcomes) {
  const rows = outcomes
    .filter((item) => item.ok)
    .map((item) => ({
      method: item.method,
      seconds: typeof item.data.retrieval_seconds === "number" ? item.data.retrieval_seconds : null,
    }));
  const max = Math.max(0, ...rows.map((row) => row.seconds || 0));
  const chart = el("div", { class: "chart-panel" });
  chart.appendChild(el("div", {
    class: "chart-title",
    text: "Retrieval execution time by method (query embedding + search)",
  }));
  for (const row of rows) {
    const ms = row.seconds === null ? null : row.seconds * 1000;
    const width = max > 0 && row.seconds !== null ? (row.seconds / max) * 100 : 0;
    chart.appendChild(el("div", { class: "chart-row" }, [
      el("span", {
        class: "chart-label",
        text: `${METHOD_LABELS[row.method] || row.method} (${row.method})`,
      }),
      el("div", { class: "chart-bar-line" }, [
        el("div", { class: "chart-track" }, el("div", {
          class: "chart-fill",
          style: { width: `${width}%`, background: METHOD_COLORS[row.method] || "#6366f1" },
        })),
        el("span", { class: "chart-value", text: ms === null ? "n/a" : `${fmtNum(ms, 2)} ms` }),
      ]),
    ]));
  }
  chart.appendChild(el("p", {
    class: "hint",
    text: "Times are single measured runs on this machine. Semantic, hybrid and MMR include the query embedding time. BM25 needs no query embedding. Small differences can be timing noise.",
  }));
  return chart;
}

function comparePassage(result, method) {
  const head = el("div", { class: "compare-passage-head" }, [
    el("span", { class: "compare-rank", text: `#${result.rank}` }),
    el("span", {
      class: "compare-score",
      text: `${SCORE_NAME[method] || "score"} ${fmtNum(result.score, 4)}`,
    }),
    el("span", { class: "chunk-tag", text: result.source || "unknown source" }),
    result.page_number !== null && result.page_number !== undefined
      ? el("span", { class: "chunk-tag", text: `page ${result.page_number}` })
      : null,
    el("span", { class: "mono", text: result.chunk_id || "" }),
  ]);
  return el("div", { class: "compare-passage" }, [
    head,
    el("div", { class: "passage-text", text: result.text || "" }),
    el("div", { class: "bubble-meta", text: result.score_label || SCORE_HINTS[method] || "" }),
  ]);
}

function compareCard(outcome, context) {
  const method = outcome.method;
  const card = el("div", { class: "compare-card" });
  card.appendChild(el("div", { class: "compare-card-head" }, [
    el("span", { class: "compare-card-title", text: `${METHOD_LABELS[method]} (${method})` }),
    el("span", { class: "method-badge", text: SCORE_NAME[method] || "score" }),
  ]));
  card.appendChild(el("p", { class: "hint", text: METHOD_DESCRIPTIONS[method] }));
  if (!outcome.ok) {
    card.appendChild(el("div", {
      class: "alert alert-error",
      style: { margin: 0 },
      text: outcome.error || "Request failed.",
    }));
    return card;
  }
  const data = outcome.data || {};
  const seconds = typeof data.retrieval_seconds === "number" ? data.retrieval_seconds : null;
  card.appendChild(el("div", { class: "compare-meta" }, [
    el("span", {
      class: "badge badge-blue",
      text: `Retrieval time: ${seconds === null ? "n/a" : `${fmtNum(seconds * 1000, 3)} ms`}`,
    }),
    el("span", { class: "badge", text: `Query embedding: ${fmtNum((data.query_embedding_seconds || 0) * 1000, 3)} ms` }),
    el("span", { class: "badge", text: `Search: ${fmtNum((data.search_seconds || 0) * 1000, 3)} ms` }),
    el("span", {
      class: "badge",
      text: `Results: ${data.count ?? ((data.results || []).length)} of top-k ${data.top_k ?? context.top_k}`,
    }),
    method === "mmr" ? el("span", { class: "badge", text: `lambda: ${fmtNum(data.mmr_lambda, 2)}` }) : null,
  ]));
  card.appendChild(el("div", {
    class: "hint",
    text: `${data.score_label || SCORE_HINTS[method] || ""} ${SCORE_HINTS[method] || ""}`,
  }));
  const results = Array.isArray(data.results) ? data.results : [];
  if (!results.length) {
    card.appendChild(el("div", {
      class: "compare-empty",
      text: method === "bm25"
        ? "No chunks contain the query terms. BM25 returns only chunks with a positive keyword score."
        : "No chunks were retrieved for this query.",
    }));
    return card;
  }
  const list = el("div", { class: "compare-passages" });
  for (const result of results) list.appendChild(comparePassage(result, method));
  card.appendChild(list);
  return card;
}

function renderCompareResults(outcomes, context) {
  const wrap = byId("compareOutput");
  clear(wrap);
  const panel = el("div", { class: "panel", style: { marginTop: "18px" } });
  panel.appendChild(el("div", { class: "eval-meta" }, [
    el("span", { class: "badge badge-blue", text: `Query: ${context.query}` }),
    el("span", {
      class: "badge",
      text: `Strategy: ${STRATEGY_LABELS[context.strategy] || context.strategy} (${context.strategy})`,
    }),
    el("span", { class: "badge", text: `Top-k: ${context.top_k}` }),
    el("span", { class: "badge", text: `MMR lambda: ${fmtNum(context.lambda, 2)}` }),
  ]));
  panel.appendChild(el("p", {
    class: "hint",
    text: "Each method uses its own score scale. The query and chunk index are the same for all methods, so rankings and execution times can be compared. Raw scores cannot be compared across methods.",
  }));
  wrap.appendChild(panel);
  if (outcomes.some((item) => item.ok)) {
    wrap.appendChild(retrievalTimeChart(outcomes));
  }
  const grid = el("div", { class: "compare-grid" });
  for (const outcome of outcomes) grid.appendChild(compareCard(outcome, context));
  wrap.appendChild(grid);
}

async function runComparison() {
  if (state.compare.busy) return;
  const query = byId("compareQuery").value.trim();
  if (!query) {
    setAlert(byId("compareAlert"), "Type a query first.", "error");
    return;
  }
  const strategy = byId("compareStrategy").value;
  if (!strategy) {
    setAlert(byId("compareAlert"), "Choose a chunking strategy.", "error");
    return;
  }
  const top_k = parseInt(byId("compareTopK").value, 10);
  if (!Number.isInteger(top_k) || top_k < 1 || top_k > 10) {
    setAlert(byId("compareAlert"), "Top-k must be between 1 and 10.", "error");
    return;
  }
  const lambda = parseFloat(byId("compareLambda").value);
  if (!Number.isFinite(lambda) || lambda < 0 || lambda > 1) {
    setAlert(byId("compareAlert"), "MMR lambda must be a number between 0 and 1.", "error");
    return;
  }
  state.compare.busy = true;
  const button = byId("compareBtn");
  const progress = byId("compareProgress");
  button.disabled = true;
  progress.classList.remove("hidden");
  setAlert(byId("compareAlert"), "", "info");
  clear(byId("compareOutput"));
  try {
    const outcomes = await Promise.all(RETRIEVAL_METHODS.map((method) =>
      api("/api/retrieval/search", {
        method: "POST",
        body: {
          query,
          strategy,
          top_k,
          retrieval_method: method,
          mmr_lambda: lambda,
        },
      })
        .then((data) => ({ ok: true, method, data }))
        .catch((err) => ({ ok: false, method, error: err.message }))
    ));
    const failed = outcomes.filter((item) => !item.ok);
    if (failed.length === outcomes.length) {
      setAlert(byId("compareAlert"), `Could not run the comparison: ${failed[0].error}`, "error");
      return;
    }
    if (failed.length) {
      setAlert(
        byId("compareAlert"),
        `Some methods failed: ${failed.map((item) => `${METHOD_LABELS[item.method]}: ${item.error}`).join(" · ")}`,
        "warning"
      );
    } else {
      toast("Compared all four retrieval methods.", "success");
    }
    renderCompareResults(outcomes, { query, strategy, top_k, lambda });
  } catch (err) {
    setAlert(byId("compareAlert"), err.message, "error");
  } finally {
    state.compare.busy = false;
    button.disabled = false;
    progress.classList.add("hidden");
  }
}

/* ------------------------------------------------------------------ */
/* Document Chat                                                      */
/* ------------------------------------------------------------------ */

function syncChatMethod() {
  const method = byId("chatMethod").value;
  const isSemantic = method === "semantic";
  byId("chatLambdaWrap").classList.toggle("hidden", method !== "mmr");
  const minSim = byId("chatMinSim");
  minSim.disabled = !isSemantic;
  const minSimWrap = byId("chatMinSimWrap");
  minSimWrap.classList.toggle("control-disabled", !isSemantic);
  minSimWrap.title = isSemantic
    ? "Heuristic cosine similarity threshold for sufficient evidence. Not a calibrated probability."
    : "Cosine similarity threshold applies to semantic retrieval only. It is not applied to BM25, RRF or MMR scores.";
  byId("chatMethodNote").textContent = SCORE_HINTS[method] || "";
}

function renderChatEmpty(message) {
  byId("chatContent").classList.add("hidden");
  const wrap = byId("chatEmpty");
  clear(wrap);
  wrap.classList.remove("hidden");
  wrap.appendChild(emptyState("No indexes yet", message, "Open Document Ingestion", "ingestion"));
}

function updateOllamaNote(overview) {
  const note = byId("ollamaNote");
  if (!overview) return;
  const ollama = (overview.runtime || {}).ollama || {};
  const mode = byId("chatMode").value;
  let text = "";
  if (mode === "generative") {
    if (ollama.available) {
      text = `Local Ollama is available at ${ollama.base_url} (models: ${(ollama.models || []).join(", ") || "none"}). No model is downloaded automatically. A lightweight preferred model is used when installed; otherwise the first local model is used.`;
    } else {
      text = `Local Ollama is not available (${ollama.error || "no response"}). Generative mode falls back to extractive mode. No download is attempted.`;
    }
  } else {
    text = "Extractive mode selects document sentences with citations and no language model. It is labeled as an extractive response, not LLM-generated text.";
  }
  if (!overview.recommended_strategy) {
    text += " No valid evaluation for the current documents yet. Run an evaluation in the Evaluation Dashboard to enable the recommended-strategy option.";
  }
  note.textContent = text;
}

function populateChatStrategies(overview) {
  const select = byId("chatStrategy");
  const previous = select.value;
  clear(select);
  const values = [];
  if (overview.recommended_strategy) {
    select.appendChild(el("option", {
      value: overview.recommended_strategy,
      text: `Recommended strategy: ${overview.recommended_strategy} (balanced mode)`,
    }));
    values.push(overview.recommended_strategy);
  }
  for (const strategy of (overview.pipeline || {}).strategies || []) {
    select.appendChild(el("option", { value: strategy, text: `Index: ${strategy}` }));
    values.push(strategy);
  }
  if (previous && values.includes(previous)) select.value = previous;
}

function renderChatShell(overview) {
  if (!overview.indexed) {
    renderChatEmpty("Process documents in Document Ingestion before asking questions.");
    return;
  }
  byId("chatEmpty").classList.add("hidden");
  byId("chatContent").classList.remove("hidden");
  populateChatStrategies(overview);
  syncChatMethod();
  const suggestions = byId("chatSuggestions");
  if (!suggestions.children.length) {
    for (const question of SUGGESTED_QUESTIONS) {
      suggestions.appendChild(el("button", {
        type: "button",
        class: "suggestion-chip",
        text: question,
        onclick: () => { byId("chatInput").value = question; byId("chatInput").focus(); },
      }));
    }
  }
  updateOllamaNote(overview);
}

async function loadChat() {
  try {
    const [overview, qa] = await Promise.all([api("/api/overview"), api("/api/qa")]);
    state.overview = overview;
    updateChips(overview);
    state.chat.history = qa.history || [];
    renderChatShell(overview);
    if (overview.indexed) renderChatLog();
  } catch (err) {
    renderChatEmpty(err.message);
  }
}

function renderChatEntry(entry) {
  const result = entry.result || {};
  const answer = result.answer || {};
  const mode = answer.mode || "extractive";
  const method = result.retrieval_method || entry.retrieval_method || "semantic";
  const methodLabel = result.retrieval_method_label || METHOD_LABELS[method] || method;
  const scoreName = SCORE_NAME[method] || "score";
  const userBubble = el("div", { class: "bubble bubble-user" }, [
    el("div", { class: "bubble-head" }, [
      el("span", { class: "badge", text: "You" }),
      el("span", { class: "bubble-time", text: entry.timestamp || "" }),
    ]),
    el("div", { class: "answer-text", text: entry.question || "" }),
  ]);

  const badgeClass = mode === "generative"
    ? "badge badge-green"
    : (mode === "insufficient_evidence" || mode === "extractive_fallback")
      ? "badge badge-amber"
      : "badge badge-blue";
  const botBubble = el("div", { class: "bubble bubble-bot" });
  botBubble.appendChild(el("div", { class: "bubble-head" }, [
    el("span", { class: badgeClass, text: MODE_BADGES[mode] || mode }),
    el("span", { class: "badge", text: `Strategy: ${result.strategy || entry.strategy || "n/a"}` }),
    el("span", { class: "badge badge-blue", text: `Retrieval: ${methodLabel}` }),
    el("span", { class: "bubble-time", text: entry.timestamp || "" }),
  ]));

  if (answer.insufficient) {
    botBubble.appendChild(el("div", { class: "alert alert-warning", style: { margin: "0" }, text: answer.answer_text || "Not enough evidence." }));
  } else {
    botBubble.appendChild(el("div", { class: "answer-text", text: answer.answer_text || "" }));
    if (answer.message) botBubble.appendChild(el("div", { class: "bubble-meta", text: answer.message }));
    if (mode === "generative") {
      botBubble.appendChild(el("div", {
        class: "bubble-meta",
        text: `Model: ${answer.model || "n/a"} · generation time: ${answer.generation_seconds === null || answer.generation_seconds === undefined ? "n/a" : fmtNum(answer.generation_seconds, 2) + " s"}`,
      }));
    }
  }

  if (Array.isArray(answer.sources) && answer.sources.length) {
    botBubble.appendChild(el("strong", { style: { fontSize: "12px" }, text: "Sources" }));
    const list = el("ol", { class: "source-list" });
    for (const source of answer.sources) {
      let text = `[${source.index}] ${source.citation}`;
      if (source.page_number !== null && source.page_number !== undefined) text += ` · page ${source.page_number}`;
      text += ` · ${source.chunk_id}`;
      if (source.similarity !== null && source.similarity !== undefined) text += ` · ${scoreName} ${fmtNum(source.similarity, 4)}`;
      list.appendChild(el("li", { text }));
    }
    botBubble.appendChild(list);
  }

  const passageCount = Array.isArray(result.passages) ? result.passages.length : 0;
  botBubble.appendChild(el("div", {
    class: "bubble-meta",
    text: `Response time: ${fmtNum(result.total_seconds, 3)} s · retrieval: ${fmtNum((result.retrieval_seconds || 0) * 1000, 1)} ms · retrieval method: ${methodLabel} · top-k: ${result.top_k ?? "n/a"} · ${passageCount} passage(s) · answer mode requested: ${result.answer_mode_requested || "n/a"} · embedding backend: ${result.embedding_backend || "n/a"} · vector store: ${result.vector_store_backend || "n/a"}`,
  }));

  if (Array.isArray(result.passages) && result.passages.length) {
    const passages = el("div", { class: "passages" });
    for (const passage of result.passages) {
      const details = el("details");
      const score = typeof passage.score === "number" ? passage.score.toFixed(4) : "n/a";
      details.appendChild(el("summary", { text: `#${passage.rank} · ${scoreName} ${score} · ${passage.citation} · ${passage.chunk_id}` }));
      const pageText = passage.page_number === null || passage.page_number === undefined ? "no page" : `page ${passage.page_number}`;
      details.appendChild(el("div", {
        class: "bubble-meta",
        style: { marginBottom: "7px" },
        text: `${passage.source} · ${pageText} · chars ${passage.start_char}:${passage.end_char} · ${passage.score_label || scoreName} ${score}`,
      }));
      details.appendChild(el("div", { class: "passage-text", text: passage.text || "" }));
      passages.appendChild(details);
    }
    botBubble.appendChild(el("strong", { style: { fontSize: "12px" }, text: "Retrieved passages" }));
    botBubble.appendChild(passages);
  }
  return [userBubble, botBubble];
}

function renderChatLog() {
  const log = byId("chatLog");
  clear(log);
  if (!state.chat.history.length) {
    log.appendChild(el("div", { class: "empty-state" }, [
      el("strong", { text: "No questions yet" }),
      el("span", { text: "Ask a question about the processed documents, or choose an example above." }),
    ]));
    return;
  }
  for (const entry of state.chat.history) {
    const [userBubble, botBubble] = renderChatEntry(entry);
    log.appendChild(userBubble);
    log.appendChild(botBubble);
  }
  log.scrollTop = log.scrollHeight;
}

async function sendChat(event) {
  if (event) event.preventDefault();
  if (state.chat.busy) return;
  const input = byId("chatInput");
  const question = input.value.trim();
  if (!question) {
    setAlert(byId("chatAlert"), "Type a question first.", "error");
    return;
  }
  const strategy = byId("chatStrategy").value;
  if (!strategy) {
    setAlert(byId("chatAlert"), "Choose a chunking strategy.", "error");
    return;
  }
  const top_k = parseInt(byId("chatTopK").value, 10);
  const min_similarity = parseFloat(byId("chatMinSim").value);
  if (!Number.isFinite(min_similarity) || min_similarity < 0 || min_similarity > 1) {
    setAlert(byId("chatAlert"), "Min similarity must be a number between 0 and 1.", "error");
    return;
  }
  const retrieval_method = byId("chatMethod").value;
  const mmr_lambda = parseFloat(byId("chatLambda").value);
  if (!Number.isFinite(mmr_lambda) || mmr_lambda < 0 || mmr_lambda > 1) {
    setAlert(byId("chatAlert"), "MMR lambda must be a number between 0 and 1.", "error");
    return;
  }
  state.chat.busy = true;
  const button = byId("chatSendBtn");
  button.disabled = true;
  setAlert(byId("chatAlert"), "", "info");
  const log = byId("chatLog");
  if (!state.chat.history.length) clear(log);
  const pending = el("div", { class: "bubble bubble-bot bubble-pending" }, [
    el("span", { class: "spinner" }),
    el("span", { text: `Retrieving evidence with ${METHOD_LABELS[retrieval_method] || retrieval_method} and building an answer...` }),
  ]);
  log.appendChild(pending);
  log.scrollTop = log.scrollHeight;
  try {
    const entry = await api("/api/qa", {
      method: "POST",
      body: {
        question,
        strategy,
        top_k,
        answer_mode: byId("chatMode").value,
        min_similarity,
        retrieval_method,
        mmr_lambda,
      },
    });
    pending.remove();
    state.chat.history.push(entry);
    input.value = "";
    renderChatLog();
  } catch (err) {
    pending.remove();
    if (!state.chat.history.length) renderChatLog();
    setAlert(byId("chatAlert"), err.message, "error");
    toast(err.message, "error");
  } finally {
    state.chat.busy = false;
    button.disabled = false;
    input.focus();
  }
}

async function clearChat() {
  try {
    await api("/api/qa/clear", { method: "POST" });
    state.chat.history = [];
    renderChatLog();
    setAlert(byId("chatAlert"), "", "info");
    toast("Chat history cleared.", "info");
  } catch (err) {
    toast(err.message, "error");
  }
}

/* ------------------------------------------------------------------ */
/* AI Agent                                                           */
/* ------------------------------------------------------------------ */

async function loadAgent() {
  const output = byId("agentOutput");
  try {
    const [overview, tools, history] = await Promise.all([
      api("/api/overview"),
      api("/api/agent/tools"),
      api("/api/agent/history"),
    ]);
    state.overview = overview;
    state.agent.tools = tools;
    state.agent.history = history.history || [];
    updateChips(overview);
    populateAgentControls(overview);
    syncAgentControls();
    renderAgentExamples();
    renderAgentHistory();
    updateAgentModeNote(overview, tools);
  } catch (err) {
    setAlert(byId("agentAlert"), `Could not load the AI Agent: ${err.message}`, "error");
    clear(output);
    output.appendChild(el("div", { class: "panel" }, emptyState(
      "Could not load the AI Agent",
      err.message,
      null,
      null
    )));
  }
}

function populateAgentControls(overview) {
  const strategySelect = byId("agentStrategy");
  const previousStrategy = strategySelect.value;
  clear(strategySelect);
  strategySelect.appendChild(el("option", { value: "", text: "First indexed strategy" }));
  const strategies = (overview.pipeline || {}).strategies || [];
  for (const strategy of strategies) {
    strategySelect.appendChild(el("option", {
      value: strategy,
      text: `${STRATEGY_LABELS[strategy] || strategy} (${strategy})`,
    }));
  }
  if (previousStrategy && strategies.includes(previousStrategy)) {
    strategySelect.value = previousStrategy;
  }

  const sourceSelect = byId("agentSource");
  const previousSource = sourceSelect.value;
  clear(sourceSelect);
  sourceSelect.appendChild(el("option", { value: "", text: "All documents" }));
  const names = [];
  for (const row of (overview.documents || {}).rows || []) {
    if (!row.file_name) continue;
    sourceSelect.appendChild(el("option", { value: row.file_name, text: row.file_name }));
    names.push(row.file_name);
  }
  if (previousSource && names.includes(previousSource)) {
    sourceSelect.value = previousSource;
  }
}

function syncAgentControls() {
  const tool = byId("agentTool").value;
  const method = byId("agentMethod").value;
  const showStrategy = ["auto", "document_search", "summarize", "retrieval_selection"].includes(tool);
  const showSearch = ["auto", "document_search"].includes(tool);
  const showSummary = ["auto", "summarize"].includes(tool);
  byId("agentStrategyWrap").classList.toggle("hidden", !showStrategy);
  byId("agentMethodWrap").classList.toggle("hidden", !showSearch);
  byId("agentTopKWrap").classList.toggle("hidden", !showSearch);
  byId("agentLambdaWrap").classList.toggle("hidden", !(showSearch && method === "mmr"));
  byId("agentSummaryWrap").classList.toggle("hidden", !showSummary);
  byId("agentSourceWrap").classList.toggle("hidden", !showSummary);
}

function renderAgentExamples() {
  if (state.agent.examplesRendered) return;
  const wrap = byId("agentSuggestions");
  clear(wrap);
  for (const example of AGENT_EXAMPLES) {
    wrap.appendChild(el("button", {
      type: "button",
      class: "suggestion-chip",
      text: example,
      onclick: () => {
        byId("agentMessage").value = example;
        byId("agentMessage").focus();
      },
    }));
  }
  state.agent.examplesRendered = true;
}

function updateAgentModeNote(overview, tools) {
  const note = byId("agentModeNote");
  if (!note) return;
  const ollama = (tools || {}).ollama || (overview.runtime || {}).ollama || {};
  const availability = ollama.available
    ? `Local Ollama is available (models: ${(ollama.models || []).join(", ") || "none"}). LLM-driven selection uses a JSON prompt with the local model. This is not native Ollama function calling.`
    : `Local Ollama is not available (${ollama.error || "no response"}). Automatic selection uses deterministic offline rules and is labeled as rule-based, not LLM-generated.`;
  const indexed = (overview.pipeline || {}).indexed;
  const docsNote = indexed
    ? `Indexed strategies: ${((overview.pipeline || {}).strategies || []).join(", ")}.`
    : "No documents are indexed yet. Calculator, Date and Time and Retrieval Selection work without documents. Document Search and Document Summarization return a clear error until documents are processed.";
  note.textContent = `${availability} ${docsNote} Manual tool selection is labeled as manual.`;
}

function agentToolResultRows(entry) {
  const result = entry.tool_result || {};
  const data = result.data || {};
  const rows = [];
  if (entry.tool === "document_search") {
    rows.push({ key: "Retrieval method", value: `${data.retrieval_method_label || "n/a"} (${data.retrieval_method || "n/a"})` });
    rows.push({ key: "Chunking strategy", value: `${data.strategy_label || "n/a"} (${data.strategy || "n/a"})` });
    rows.push({ key: "Score label", value: data.score_label || "n/a" });
    rows.push({ key: "Results", value: `${data.count ?? 0} of top-k ${data.top_k ?? "n/a"}` });
    rows.push({ key: "Query embedding time", value: `${fmtNum((data.query_embedding_seconds || 0) * 1000, 3)} ms` });
    rows.push({ key: "Search time", value: `${fmtNum((data.search_seconds || 0) * 1000, 3)} ms` });
    rows.push({ key: "Answer mode", value: `${data.answer_mode || "extractive"} · ${data.answer_note || ""}` });
    rows.push({ key: "Method note", value: data.method_note || "" });
  } else if (entry.tool === "calculator") {
    rows.push({ key: "Expression", value: data.expression || "n/a" });
    rows.push({ key: "Result", value: String(data.formatted_result ?? data.result ?? "n/a") });
    rows.push({ key: "Normalized expression", value: data.normalized_expression || "n/a" });
    rows.push({ key: "Allowed functions", value: (data.allowed_functions || []).join(", ") });
    rows.push({ key: "Safety", value: "Strict AST allowlist. No eval() or exec()." });
  } else if (entry.tool === "datetime") {
    rows.push({ key: "Timezone mode", value: data.timezone_mode || "n/a" });
    rows.push({ key: "Date", value: data.date || "n/a" });
    rows.push({ key: "Time", value: data.time || "n/a" });
    rows.push({ key: "Weekday", value: data.weekday || "n/a" });
    rows.push({ key: "Timezone", value: `${data.timezone || "n/a"} (${data.utc_offset || "n/a"})` });
    rows.push({ key: "ISO date and time", value: data.iso_datetime || "n/a" });
  } else if (entry.tool === "summarize") {
    rows.push({ key: "Summary mode", value: `${data.summary_label || "Extractive summary · not LLM-generated"}` });
    rows.push({ key: "Chunking strategy", value: `${data.strategy_label || "n/a"} (${data.strategy || "n/a"})` });
    rows.push({ key: "Source filter", value: data.source_filter || "all documents" });
    rows.push({ key: "Summary length", value: `${data.max_sentences ?? "n/a"} sentence(s)` });
    rows.push({ key: "Sentences selected", value: String(data.sentence_count ?? 0) });
    rows.push({ key: "Available documents", value: (data.available_sources || []).join(", ") || "none" });
    rows.push({ key: "Note", value: data.note || "" });
  } else if (entry.tool === "retrieval_selection") {
    rows.push({ key: "Recommended method", value: `${data.recommended_method_label || "n/a"} (${data.recommended_method || "n/a"})` });
    rows.push({ key: "Recommendation basis", value: data.heuristic_label || data.recommendation_basis || "heuristic" });
    rows.push({ key: "Reason", value: data.reason || "n/a" });
    rows.push({ key: "Signals", value: (data.signals || []).join(", ") || "none" });
    const chunking = data.chunking_recommendation || {};
    rows.push({
      key: "Chunking recommendation",
      value: chunking.available
        ? `${chunking.recommended_strategy} (${chunking.mode_label || chunking.mode || "balanced"} mode, reused from the existing evaluation)`
        : `not available: ${chunking.note || "no valid evaluation"}`,
    });
    rows.push({ key: "Score comparison", value: data.score_comparison_note || "Raw scores across methods are not compared." });
  }
  if (result.mode_label) rows.unshift({ key: "Tool mode", value: result.mode_label });
  return rows;
}

function agentPassage(passage) {
  const score = typeof passage.score === "number" ? fmtNum(passage.score, 4) : "n/a";
  const details = el("details");
  details.appendChild(el("summary", {
    text: `#${passage.rank} · ${score} · ${passage.citation || "unknown source"} · ${passage.chunk_id || ""}`,
  }));
  details.appendChild(el("div", {
    class: "bubble-meta",
    style: { marginBottom: "7px" },
    text: `${passage.source || "unknown source"}${passage.page_number !== null && passage.page_number !== undefined ? ` · page ${passage.page_number}` : ""} · ${passage.score_label || "score"}`,
  }));
  details.appendChild(el("div", { class: "passage-text", text: passage.text || "" }));
  return details;
}

function renderAgentEntry(entry) {
  const mode = entry.agent_mode || "rule_based_fallback";
  const wrap = el("div", { class: "agent-entry" });
  wrap.appendChild(el("div", { class: "bubble bubble-user" }, [
    el("div", { class: "bubble-head" }, [
      el("span", { class: "badge", text: "User Query" }),
      el("span", { class: "bubble-time", text: entry.timestamp || "" }),
    ]),
    el("div", { class: "answer-text", text: entry.query || "" }),
  ]));

  const card = el("div", { class: "panel agent-result" });
  card.appendChild(el("div", { class: "bubble-head" }, [
    el("span", { class: "badge badge-blue", text: `Tool: ${entry.tool_label || AGENT_TOOL_LABELS[entry.tool] || entry.tool} (${entry.tool})` }),
    el("span", { class: AGENT_MODE_CLASSES[mode] || "badge", text: AGENT_MODE_BADGES[mode] || entry.agent_mode_label || mode }),
    el("span", { class: "badge", text: `Selection: ${entry.selection_source_label || entry.selection_source || "n/a"}` }),
    entry.llm_model ? el("span", { class: "badge", text: `Model: ${entry.llm_model}` }) : null,
  ]));
  card.appendChild(el("div", { class: "compare-meta", style: { marginTop: "8px" } }, [
    el("span", { class: "badge", text: `Tool execution: ${fmtNum((entry.tool_seconds || 0) * 1000, 2)} ms` }),
    el("span", { class: "badge", text: `Total: ${fmtNum((entry.total_seconds || 0) * 1000, 2)} ms` }),
    el("span", { class: "badge", text: `Ollama: ${entry.ollama_available ? "available" : "not available"}` }),
  ]));
  card.appendChild(el("div", {
    class: "answer-text agent-answer",
    style: { whiteSpace: "pre-line", marginTop: "10px" },
    text: entry.answer_text || "",
  }));
  if (entry.selection_reason) {
    card.appendChild(el("div", { class: "bubble-meta", text: `Selection reason: ${entry.selection_reason}` }));
  }
  if (entry.fallback_reason) {
    card.appendChild(el("div", { class: "alert alert-warning", style: { margin: "8px 0 0" }, text: entry.fallback_reason }));
  }
  if (entry.message) {
    card.appendChild(el("div", { class: "bubble-meta", text: entry.message }));
  }

  if (Array.isArray(entry.citations) && entry.citations.length) {
    card.appendChild(el("strong", { style: { fontSize: "12px", display: "block", marginTop: "8px" }, text: "Citations" }));
    card.appendChild(el("ol", { class: "source-list" }, entry.citations.map((citation) => el("li", { text: citation }))));
  }
  if (Array.isArray(entry.sources) && entry.sources.length) {
    card.appendChild(el("strong", { style: { fontSize: "12px", display: "block", marginTop: "8px" }, text: "Sources" }));
    const list = el("ol", { class: "source-list" });
    for (const source of entry.sources) {
      let text = `[${source.index}] ${source.citation || "unknown source"}`;
      if (source.page_number !== null && source.page_number !== undefined) text += ` · page ${source.page_number}`;
      if (source.chunk_id) text += ` · ${source.chunk_id}`;
      list.appendChild(el("li", { text }));
    }
    card.appendChild(list);
  }
  if (Array.isArray(entry.passages) && entry.passages.length) {
    card.appendChild(el("strong", { style: { fontSize: "12px", display: "block", marginTop: "8px" }, text: `Retrieved passages (${entry.passages.length})` }));
    const passages = el("div", { class: "passages" });
    for (const passage of entry.passages) passages.appendChild(agentPassage(passage));
    card.appendChild(passages);
  }

  const details = el("details", { style: { marginTop: "12px" } });
  details.appendChild(el("summary", { text: "Tool arguments and execution details" }));
  details.appendChild(kvRows([
    { key: "Selected tool", value: `${entry.tool_label || entry.tool} (${entry.tool})` },
    { key: "Selection source", value: `${entry.selection_source_label || entry.selection_source} · ${entry.agent_mode_label || mode}` },
    { key: "Selection reason", value: entry.selection_reason || "n/a" },
    { key: "Tool arguments", value: el("pre", { class: "agent-args", text: JSON.stringify(entry.arguments || {}, null, 2) }) },
    ...agentToolResultRows(entry),
    { key: "Tool execution time", value: `${fmtNum((entry.tool_seconds || 0) * 1000, 2)} ms (${fmtNum(entry.tool_seconds || 0, 4)} s)` },
    { key: "Total execution time", value: `${fmtNum((entry.total_seconds || 0) * 1000, 2)} ms (${fmtNum(entry.total_seconds || 0, 4)} s)` },
    { key: "Ollama available", value: entry.ollama_available ? "yes" : "no" },
    { key: "LLM model", value: entry.llm_model || "none" },
    { key: "Fallback reason", value: entry.fallback_reason || "none" },
    { key: "Selection note", value: entry.selection_note || "n/a" },
  ]));
  card.appendChild(details);
  wrap.appendChild(card);
  return wrap;
}

function renderAgentHistory() {
  const output = byId("agentOutput");
  clear(output);
  if (!state.agent.history.length) {
    output.appendChild(el("div", { class: "panel" }, emptyState(
      "No agent runs yet",
      "Type a request above or choose an example prompt. The agent selects one tool, runs it and shows the answer with citations and execution details.",
      null,
      null
    )));
    return;
  }
  const log = el("div", { class: "agent-history" });
  for (const entry of state.agent.history) log.appendChild(renderAgentEntry(entry));
  output.appendChild(log);
}

async function sendAgent(event) {
  if (event) event.preventDefault();
  if (state.agent.busy) return;
  const input = byId("agentMessage");
  const message = input.value.trim();
  if (!message) {
    setAlert(byId("agentAlert"), "Type a request first.", "error");
    return;
  }
  const tool = byId("agentTool").value;
  const strategy = byId("agentStrategy").value;
  const retrieval_method = byId("agentMethod").value;
  const top_k = parseInt(byId("agentTopK").value, 10);
  if (!Number.isInteger(top_k) || top_k < 1 || top_k > 10) {
    setAlert(byId("agentAlert"), "Top-k must be between 1 and 10.", "error");
    return;
  }
  const mmr_lambda = parseFloat(byId("agentLambda").value);
  if (!Number.isFinite(mmr_lambda) || mmr_lambda < 0 || mmr_lambda > 1) {
    setAlert(byId("agentAlert"), "MMR lambda must be a number between 0 and 1.", "error");
    return;
  }
  const max_sentences = parseInt(byId("agentSummaryLength").value, 10);
  if (!Number.isInteger(max_sentences) || max_sentences < 1 || max_sentences > 20) {
    setAlert(byId("agentAlert"), "Summary length must be between 1 and 20 sentences.", "error");
    return;
  }
  const source = byId("agentSource").value || null;
  state.agent.busy = true;
  const button = byId("agentRunBtn");
  const progress = byId("agentProgress");
  button.disabled = true;
  progress.classList.remove("hidden");
  setAlert(byId("agentAlert"), "", "info");
  try {
    const entry = await api("/api/agent/run", {
      method: "POST",
      body: {
        message,
        tool,
        strategy,
        top_k,
        retrieval_method,
        mmr_lambda,
        source,
        max_sentences,
      },
    });
    state.agent.history.push(entry);
    input.value = "";
    renderAgentHistory();
    toast(`Agent ran with ${entry.tool_label || entry.tool}.`, "success");
  } catch (err) {
    setAlert(byId("agentAlert"), err.message, "error");
    toast(err.message, "error");
  } finally {
    state.agent.busy = false;
    button.disabled = false;
    progress.classList.add("hidden");
  }
}

async function clearAgent() {
  try {
    await api("/api/agent/clear", { method: "POST" });
    state.agent.history = [];
    renderAgentHistory();
    setAlert(byId("agentAlert"), "", "info");
    toast("Agent history cleared.", "info");
  } catch (err) {
    toast(err.message, "error");
  }
}

/* ------------------------------------------------------------------ */
/* Clear session                                                      */
/* ------------------------------------------------------------------ */

async function clearSession() {
  if (!window.confirm("Clear this session? Documents, indexes, evaluation results and chat history will be removed from this browser session.")) return;
  try {
    await api("/api/session/clear", { method: "POST" });
    state.overview = null;
    state.evaluation = { data: null, busy: false, timer: null };
    state.recommendation = { mode: state.recommendation.mode, data: null };
    state.compare = { busy: false };
    state.chat = { history: [], busy: false, shellFor: null };
    state.agent = { history: [], busy: false, tools: state.agent.tools, examplesRendered: state.agent.examplesRendered };
    state.chunks = { ...state.chunks, strategy: null, document: "all", page: 1, search: "", data: null };
    byId("chunkSearch").value = "";
    clear(byId("compareOutput"));
    setAlert(byId("compareAlert"), "", "info");
    setAlert(byId("ingestAlert"), "", "info");
    setAlert(byId("uploadError"), "", "info");
    setAlert(byId("evalSampleAlert"), "", "info");
    setAlert(byId("evalCustomAlert"), "", "info");
    setAlert(byId("chatAlert"), "", "info");
    setAlert(byId("agentAlert"), "", "info");
    clear(byId("agentOutput"));
    toast("Session cleared.", "success");
    await loadOverview();
    navigate(state.section);
  } catch (err) {
    toast(err.message, "error");
  }
}

/* ------------------------------------------------------------------ */
/* Loaders and event wiring                                           */
/* ------------------------------------------------------------------ */

const loaders = {
  overview: loadOverview,
  ingestion: loadIngestion,
  chunks: loadChunks,
  evaluation: loadEvaluation,
  recommendation: loadRecommendation,
  compare: loadCompare,
  chat: loadChat,
  agent: loadAgent,
};

let searchTimer = null;

function wireEvents() {
  document.addEventListener("click", (event) => {
    const target = event.target.closest("[data-goto]");
    if (target) {
      event.preventDefault();
      navigate(target.dataset.goto);
    }
  });

  byId("menuToggle").addEventListener("click", toggleSidebar);
  byId("sidebarBackdrop").addEventListener("click", () => document.body.classList.remove("sidebar-open"));
  byId("clearSessionBtn").addEventListener("click", clearSession);

  // Ingestion
  document.querySelectorAll(".source-tab").forEach((tab) => {
    tab.addEventListener("click", () => setSource(tab.dataset.source));
  });
  byId("processAll").addEventListener("change", syncStrategyPick);
  byId("processBtn").addEventListener("click", processDocuments);

  const dropzone = byId("dropzone");
  const fileInput = byId("fileInput");
  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (event) => {
    if (event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      fileInput.click();
    }
  });
  dropzone.addEventListener("dragover", (event) => {
    event.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropzone.classList.remove("dragover");
    uploadFiles(event.dataTransfer.files);
  });
  fileInput.addEventListener("change", () => uploadFiles(fileInput.files));

  // Chunk explorer
  byId("chunkStrategy").addEventListener("change", (event) => {
    state.chunks.strategy = event.target.value;
    state.chunks.document = "all";
    state.chunks.page = 1;
    loadChunks();
  });
  byId("chunkDocument").addEventListener("change", (event) => {
    state.chunks.document = event.target.value;
    state.chunks.page = 1;
    loadChunks();
  });
  byId("chunkPageSize").addEventListener("change", (event) => {
    state.chunks.pageSize = parseInt(event.target.value, 10) || 10;
    state.chunks.page = 1;
    loadChunks();
  });
  byId("chunkSearch").addEventListener("input", (event) => {
    clearTimeout(searchTimer);
    const value = event.target.value.trim();
    searchTimer = setTimeout(() => {
      state.chunks.search = value;
      state.chunks.page = 1;
      loadChunks();
    }, 320);
  });

  // Evaluation
  byId("runSampleEvalBtn").addEventListener("click", runSampleEvaluation);

  // Recommendation
  byId("modeTabs").addEventListener("click", (event) => {
    const tab = event.target.closest(".mode-tab");
    if (!tab) return;
    state.recommendation.mode = tab.dataset.mode;
    loadRecommendation();
  });

  // Retrieval comparison
  byId("compareBtn").addEventListener("click", runComparison);
  byId("compareQuery").addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      runComparison();
    }
  });

  // Chat
  byId("chatForm").addEventListener("submit", sendChat);
  byId("chatInput").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      sendChat();
    }
  });
  byId("chatMethod").addEventListener("change", syncChatMethod);
  byId("chatMode").addEventListener("change", () => updateOllamaNote(state.overview));
  byId("clearChatBtn").addEventListener("click", clearChat);

  // AI Agent
  byId("agentRunBtn").addEventListener("click", sendAgent);
  byId("clearAgentBtn").addEventListener("click", clearAgent);
  byId("agentTool").addEventListener("change", syncAgentControls);
  byId("agentMethod").addEventListener("change", syncAgentControls);
  byId("agentMessage").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
      event.preventDefault();
      sendAgent();
    }
  });
}

document.addEventListener("DOMContentLoaded", () => {
  wireEvents();
  syncStrategyPick();
  setSource("sample");
  navigate("overview");
  // Load sample document list in the background so the ingestion view is instant.
  api("/api/documents/sample")
    .then((data) => {
      state.sample = data;
      if (!sampleRendered) {
        renderSampleFiles();
        sampleRendered = true;
      }
    })
    .catch(() => {});
});

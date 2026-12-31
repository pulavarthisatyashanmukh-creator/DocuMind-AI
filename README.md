# DocuMind AI

**Intelligent RAG Pipeline with Chunking Strategy Evaluation and Recommendation**

DocuMind AI is an internship project. It ingests PDF and TXT documents, splits
them with different chunking strategies, stores embeddings in FAISS (or a
NumPy fallback), evaluates the strategies with labeled retrieval questions,
recommends a chunking strategy from the measured results, and answers questions
with citations.

Status: **Phase 8 complete: FastAPI backend, HTML/CSS/JS dashboard and single AI agent.**
**Week 2 adds four retrieval pipelines: semantic, BM25, hybrid (RRF) and MMR.**
**Week 3 adds a single AI agent with five tools: document search, calculator, date and time, document summarization and retrieval selection.**
The Phase 6 Streamlit app (`app.py`) is kept as a working backup interface.

## Architecture

```
             PDF / TXT files (sample docs or user upload)
                    |
                    v
        [1. Ingestion and preprocessing]
        - loaders.py: read PDF (pypdf) and TXT files
        - preprocessing.py: clean whitespace and control characters
                    |
                    v
        [2. Chunking (three strategies)]
        - fixed_size.py: fixed size with configurable overlap
        - recursive.py: split by paragraphs, lines, sentences, words
        - semantic.py: split where sentence embedding similarity drops
                    |
                    v
        [3. Embeddings]
        - sentence_embedder.py: backend selection, cache, fallback
        - onnx_embedder.py: ONNX Runtime all-MiniLM-L6-v2 (no PyTorch)
        - embedder.py: EmbeddingModel for chunks and queries
                    |
                    v
        [4. Vector store]
        - faiss_store.py: FAISS IndexFlatIP, cosine-equivalent search
        - numpy_store.py: NumPy cosine similarity fallback
        - base.py: shared interface, safe save/load, validation
                    |
                    v
        [5. Retrieval pipelines + evaluation + recommendation]
        - pipeline.py: RAGPipeline, one index per strategy, four search methods
        - retrieval/base.py: method names, score labels, validation
        - retrieval/bm25.py: BM25 keyword search (k1=1.5, b=0.75)
        - retrieval/hybrid.py: Reciprocal Rank Fusion (RRF, k=60)
        - retrieval/mmr.py: Maximal Marginal Relevance (lambda=0.5)
        - evaluation/dataset.py: labeled questions, evidence validation
        - evaluation/matching.py: evidence-level relevance
        - evaluation/metrics.py: Hit@k, MRR, Precision@k, Recall@k
        - evaluation/evaluator.py: timings, metrics, sub-groups
        - evaluation/runner.py: reusable evaluate_documents() for CLI and UI
        - recommendation/recommender.py: accuracy / speed / balanced
        - scripts/run_evaluation.py: CLI, JSON and CSV reports
                    |
                    v
        [6. Answers]
        - generation/extractive.py: selected sentences with citations (default)
        - generation/rag.py: grounded prompt + optional local Ollama model
        - generation/ollama_client.py: HTTP client for 127.0.0.1:11434
        - generation/qa.py: ask_question() workflow (index is reused)
                    |
                    v
        [7. Single AI agent (Week 3)]
        - agent/base.py: tool specs, tool results, mode and label constants
        - agent/registry.py: five tools, argument validation, execution
        - agent/selector.py: LLM JSON selection, offline rules, manual selection
        - agent/agent.py: one-tool workflow and structured result
        - agent/tools/: calculator, datetime_tool, document_search,
          summarize, retrieval_selection
                    |
                    v
        [8. Web interface]
        - main.py: FastAPI app, static files, startup entry point
        - api/routes.py: /api endpoints (same-origin, no CORS needed)
        - api/service.py: per-session state, processing, evaluation, Q&A, agent
        - api/schemas.py: request and response models
        - frontend/index.html: eight-section dashboard shell
        - frontend/css/style.css: dark navy/indigo/violet theme
        - frontend/js/app.js: Fetch API logic, method comparison, agent UI, charts
        - app.py + ui/: Phase 6 Streamlit backup interface (still works)
```

## Folder structure

```
.
|-- main.py                     # FastAPI entry point (start here)
|-- app.py                      # Streamlit backup interface
|-- frontend/
|   |-- index.html              # Dashboard shell (eight sections)
|   |-- css/style.css           # Dark navy/indigo/violet theme
|   `-- js/app.js               # Fetch API logic, charts, toasts
|-- requirements.txt            # Core dependencies
|-- requirements-optional.txt   # Optional neural and FAISS extras
|-- README.md
|-- .gitignore
|-- .streamlit/
|   `-- config.toml             # Dark navy/blue/purple theme, headless server
|-- documind/
|   |-- config.py
|   |-- models.py
|   |-- pipeline.py             # End-to-end retrieval pipeline
|   |-- ingestion/              # PDF/TXT loading and preprocessing
|   |-- chunking/               # fixed, recursive, semantic
|   |-- embeddings/             # backend selection, ONNX, EmbeddingModel
|   |-- vectorstore/            # shared store, FAISS and NumPy backends
|   |-- evaluation/
|   |   |-- dataset.py          # dataset loading and evidence resolution
|   |   |-- matching.py         # strategy-independent evidence matching
|   |   |-- metrics.py          # retrieval metric functions
|   |   |-- evaluator.py        # timing, evaluation, sub-group metrics
|   |   |-- runner.py           # reusable evaluate_documents()
|   |   `-- report.py           # JSON/CSV export and table formatting
|   |-- recommendation/
|   |   `-- recommender.py      # accuracy / speed / balanced modes
|   |-- retrieval/              # Week 2 retrieval methods
|   |   |-- base.py             # method names, score labels, validation
|   |   |-- bm25.py             # BM25 keyword retrieval (Python + NumPy)
|   |   |-- hybrid.py           # Reciprocal Rank Fusion (RRF)
|   |   `-- mmr.py              # Maximal Marginal Relevance
|   |-- agent/                  # Week 3 single agent
|   |   |-- base.py             # tool specs, results, mode labels
|   |   |-- registry.py         # five tools, validation, execution
|   |   |-- selector.py         # LLM JSON selection and offline rules
|   |   |-- agent.py            # single-agent workflow
|   |   `-- tools/
|   |       |-- calculator.py          # safe AST calculator
|   |       |-- datetime_tool.py       # local and UTC date/time
|   |       |-- document_search.py     # document search with 4 methods
|   |       |-- summarize.py           # offline extractive summary
|   |       `-- retrieval_selection.py # heuristic retrieval recommendation
|   |-- generation/
|   |   |-- extractive.py       # extractive answers, evidence gate
|   |   |-- ollama_client.py    # optional local Ollama HTTP client
|   |   |-- rag.py              # grounded prompt, generative answer, fallback
|   |   `-- qa.py               # ask_question() workflow
|   |-- api/
|   |   |-- routes.py           # FastAPI routes under /api
|   |   |-- service.py          # session state, processing, evaluation, Q&A, agent
|   |   `-- schemas.py          # request and response models
|   `-- ui/
|       |-- service.py          # pure helper functions (testable)
|       |-- state.py            # session state and invalidation
|       |-- cache.py            # st.cache_resource / st.cache_data wrappers
|       |-- theme.py            # page config and CSS
|       `-- sections.py         # six Streamlit sections (backup)
|-- data/
|   |-- sample_docs/            # Sample PDF and TXT documents
|   `-- eval/
|       `-- eval_questions.json # Labeled evaluation dataset v1.0
|-- models/                     # Local ONNX model files (gitignored)
|-- outputs/                    # Generated reports and indexes (gitignored)
|-- scripts/
|   |-- make_sample_pdf.py
|   |-- fetch_onnx_model.py
|   |-- run_retrieval_demo.py
|   `-- run_evaluation.py       # Phase 5 evaluation CLI
`-- tests/
```

## Phase plan

| Phase | Scope | Status |
|-------|-------|--------|
| 1 | Environment check, architecture, folder structure, requirements | Done |
| 2 | Ingestion, preprocessing, sample documents | Done |
| 3 | Chunking strategies | Done |
| 4 | Embeddings, vector store, retrieval pipeline | Done |
| 5 | Evaluation dataset, metrics, recommendation, reports | Done |
| 6 | Corrections, extractive + optional Ollama answers, Streamlit app, docs | Done |
| 7 | FastAPI backend, HTML/CSS/JS dashboard, tests, documentation | Done |
| 8 | Week 2: retrieval pipelines (semantic, BM25, hybrid, MMR) and comparison UI | Done |
| 9 | Week 3: single AI agent with five tools, selection modes, API and UI | Done |

## Week 2: Data retrieval pipelines

### Objective

Create data retrieval pipelines with different retrieval methods. The app
keeps the Week 1 features and adds four working retrieval methods. Users can
pick one method in Document Chat or compare all four methods on one query in
the new Retrieval Comparison section.

### The four retrieval methods

| Method | How it works | Score scale | Settings | File |
|--------|--------------|-------------|----------|------|
| Semantic | Existing ONNX query embedding and FAISS (or NumPy) cosine search | Cosine similarity, -1 to 1 | Default method | `pipeline.py`, `vectorstore/` |
| BM25 | Keyword ranking over the indexed chunks with Python and NumPy | BM25 score, unbounded | `k1=1.5`, `b=0.75` | `retrieval/bm25.py` |
| Hybrid | Reciprocal Rank Fusion of the semantic and BM25 rankings | RRF score, sum of `1/(60 + rank)` | Equal weights, `k=60` | `retrieval/hybrid.py` |
| MMR | Re-ranks a semantic candidate pool with existing chunk vectors | MMR objective value | `mmr_lambda=0.5` | `retrieval/mmr.py` |

- **Semantic** reuses the existing ONNX embeddings and the existing FAISS
  `IndexFlatIP` search. It is the default method, so old code and the
  evaluation keep their behavior.
- **BM25** builds a small keyword index from the chunks of one chunking
  strategy. It is built once per strategy and cached in the pipeline. An
  empty query, missing query terms or an empty index return no results
  (or zero scores), never an error.
- **Hybrid** combines rankings, not raw scores. The semantic ranking and the
  BM25 ranking each add `1/(60 + rank)` to a chunk with equal weight.
- **MMR** takes a semantic candidate pool, then selects chunks one by one:
  `lambda * relevance - (1 - lambda) * max similarity to selected chunks`.
  `lambda=1` is pure relevance, `lambda=0` is pure diversity after the first
  pick, and `lambda=0.5` balances both.

Score labels are part of every API response and every UI result. Raw scores
from different methods do not have the same meaning and are not compared as
if they did. The cosine `min_similarity` threshold applies to semantic
retrieval only. It is not applied to BM25, RRF or MMR ranking scores.

### Retrieval architecture and workflow

```
query + chunking strategy
        |
        v
 existing chunk index (chunks + normalized vectors + FAISS/NumPy store)
        |
        +--> semantic : embed query -> store.search (cosine) -----------+
        |                                                               |
        +--> bm25     : cached BM25Index -> ranked chunks (no embedding)|
        |                                                               |
        +--> hybrid   : semantic ranking + BM25 ranking -> RRF (k=60) --+
        |                                                               |
        +--> mmr      : semantic candidates -> greedy MMR on vectors ---+
                                                                        |
                                                                        v
                         ranked chunks with rank, score, score label and timings
```

- One `RAGPipeline` still keeps one index per chunking strategy. Retrieval
  methods reuse those chunks and vectors. No vector index is rebuilt per
  query and no duplicate index is created.
- BM25 needs no query embedding. Semantic, hybrid and MMR reuse the existing
  query embedder.
- `documind/generation/qa.py` passes the selected method to the pipeline and
  labels the response with the method name and score label.
- `POST /api/retrieval/search` returns ranked chunks without generating an
  answer. The response contains the method name, method label, score label,
  chunk text, source, page number, citation, chunk ID, rank, score, query
  embedding time, search time and total retrieval time.
- `POST /api/qa` (Document Chat) accepts `retrieval_method` and
  `mmr_lambda`, so answers use the selected retrieval method. The existing
  session cookie, per-session lock, busy guard and index invalidation rules
  are unchanged.

Example API call:

```bash
curl -X POST http://127.0.0.1:8000/api/retrieval/search \
  -H "Content-Type: application/json" \
  -d '{"query": "What is retrieval augmented generation?", "strategy": "recursive", "top_k": 5, "retrieval_method": "hybrid"}'
```

Use `retrieval_method` = `semantic`, `bm25`, `hybrid` or `mmr`, and
`mmr_lambda` = 0 to 1 for MMR. Invalid method names, invalid lambda values,
empty queries, unknown strategies and `top_k` outside 1 to 10 return HTTP
400 with a clear message. A session without processed documents returns
HTTP 409.

### Compare retrieval methods in the web app

1. Start the app (see "Run the web app" below) and open
   http://127.0.0.1:8000.
2. In **Document Ingestion**, process the sample documents or uploaded
   files. The existing indexes are reused by all four methods.
3. Open **Retrieval Comparison** in the sidebar.
4. Enter a query, choose a chunking strategy, choose top-k and optionally
   change the MMR lambda.
5. Click **Compare all methods**. The app calls `/api/retrieval/search` for
   semantic, BM25, hybrid and MMR with the same query and index.
6. Read the result cards: method name, score scale, retrieval time, query
   embedding time, search time, rank, source, citation, method-specific
   score and chunk text. The bar chart compares retrieval execution time.
7. In **Document Chat**, choose **Retrieval method** (`Semantic`, `BM25`,
   `Hybrid (RRF)` or `MMR`). The MMR lambda control appears when MMR is
   selected. The min-similarity field is enabled for semantic retrieval
   only, because the other methods use different score scales.

### Week 2 test results

- Full suite: `.venv\Scripts\python.exe -m pytest -q` -> **315 passed**
  (288 core/Streamlit, 11 FastAPI tests, 16 new retrieval tests).
- New tests in `tests/test_retrieval.py` cover BM25 keyword ranking and hand
  calculation, empty queries, missing terms and empty index, RRF rank
  fusion, MMR relevance and diversity, all four methods through the
  pipeline, API endpoint validation, Document Chat with each method,
  semantic-only threshold behavior, index reuse and the frontend controls.
- `.venv\Scripts\python.exe -m pip check` -> `No broken requirements found.`
- The FastAPI app starts with `.venv\Scripts\python.exe main.py` and serves
  the updated frontend at http://127.0.0.1:8000.
- Two existing tests assumed that Sentence Transformers was blocked on this
  machine. That backend is now available here, so those tests were made
  independent of that machine state: the semantic chunking regression test
  forces ONNX with `backend="onnx"`, and the auto-backend test checks the
  documented order (Sentence Transformers first, ONNX otherwise).

## Week 3: Single agent with tools

### Objective

Turn DocuMind AI into an agentic RAG application with one single agent. The
agent chooses one tool per request, validates the tool arguments, runs the
tool and returns a final answer with clear labels. There is no multi-agent
logic and no autonomous loop. All Week 1 and Week 2 behavior is preserved.

### Single-agent architecture

New package `documind/agent/`:

| File | Purpose |
|------|---------|
| `base.py` | Tool names, labels, mode and selection constants, `ToolSpec`, `ToolResult`, `ToolError`, `MissingDocumentsError` |
| `registry.py` | Fixed registry of five tools, tool list, strict argument validation, document check and execution |
| `selector.py` | LLM JSON prompt selection, deterministic offline rules and manual selection |
| `agent.py` | `run_agent()`: validate input, select one tool, run it, collect timings, sources and passages |
| `tools/calculator.py` | Safe calculator with `ast.parse` and a strict allowlist |
| `tools/datetime_tool.py` | Current date, time, weekday and timezone (local or UTC) |
| `tools/document_search.py` | Grounded document search with semantic, BM25, hybrid and MMR |
| `tools/summarize.py` | Offline extractive summary from existing chunks |
| `tools/retrieval_selection.py` | Heuristic retrieval method recommendation and valid chunking evaluation reuse |

Workflow: `User Query -> Tool Selection -> Tool Execution -> Final Answer`.
One tool runs per request. The agent reuses the session `RAGPipeline` and its
existing chunks, indexes and embeddings. It never rebuilds an index.

### The five tools

| Tool | Name | What it does | Needs documents |
|------|------|--------------|-----------------|
| Document Search | `document_search` | Calls the existing `RAGPipeline.search()` with semantic, BM25, hybrid (RRF) or MMR retrieval. Returns an extractive grounded answer with citations, retrieved passages, method-specific scores and score labels, and timings. | Yes |
| Calculator | `calculator` | Parses arithmetic with `ast.parse` and evaluates only an allowlisted AST: numbers, `+ - * / // % **`, parentheses, unary signs and `abs, ceil, cos, exp, floor, log, log10, log2, round, sin, sqrt, tan`. `^` is treated as power for convenience. Length (200 chars), AST nodes (60), nesting (16), exponent (100), intermediate magnitude and result size (`1e12`) limits are checked before expensive work. Never uses unrestricted `eval()` or `exec()`. | No |
| Date and Time | `datetime` | Returns current date, time, weekday, timezone name, UTC offset and ISO timestamp from the local machine clock or UTC. | No |
| Document Summarization | `summarize` | Offline extractive summary from existing chunks with the existing sentence splitter. Removes duplicate sentences, keeps document order, supports a source filter and a sentence limit (1-20), and returns citations. Clearly labeled as not LLM-generated. | Yes |
| Retrieval Selection | `retrieval_selection` | Recommends semantic, BM25, hybrid or MMR from query wording with a clear heuristic label and reason. For chunking strategy recommendations it reuses an existing evaluation only when the evaluation matches the current documents and the recommended strategy is indexed. Does not compare raw scores across retrieval methods. | No (chunking reuse needs an evaluation) |

The calculator rejects malicious input such as names, attributes, calls to
functions not in the allowlist, lists, strings, lambdas, oversized exponents
and oversized results. Division and modulo by zero return clear errors.

### Tool selection and operating modes

| Mode | `selection_source` | `agent_mode` | How it works |
|------|--------------------|--------------|--------------|
| LLM-driven | `llm` | `llm_agent` | The optional local Ollama model receives a prompt with the user request and tool descriptions and returns one JSON object `{"tool": ..., "arguments": {...}}`. The JSON, tool name and arguments are strictly validated against the registry. The prompt contains no document contents. This is JSON-prompt selection, not native Ollama function calling. |
| Offline rule-based fallback | `rule_based` | `rule_based_fallback` | Deterministic keyword rules choose the tool when Ollama is unavailable, times out, has no local model or returns invalid JSON, an unknown tool or invalid arguments. Rules check calculator expressions, retrieval selection phrases, summary requests, date/time requests and default to document search. Document questions with numbers or date words stay document search. |
| Manual | `manual` | `manual_tool` | The user chooses one of the five tools in the UI or API. |

Clear labels:

- An LLM response says `LLM-driven selection (JSON prompt)` and the selection
  note says it is not native Ollama function calling.
- A rule-based response says `Rule-based selection (offline, no LLM)` and
  the note says no LLM was used. It is never labeled as LLM-generated.
- A manual response says `Manual tool selection`.
- `fallback_reason` explains why automatic selection used rules instead of
  the LLM. `llm_model` is set only when a mocked or real local model made
  the selection.

Example queries:

| Query | Auto-selected tool |
|-------|--------------------|
| `What is retrieval augmented generation?` | Document Search |
| `Calculate (12 + 8) * 3 / 5` | Calculator |
| `What is the current date and time in UTC?` | Date and Time |
| `Summarize python_basics.txt in 3 sentences.` | Document Summarization (source filter `python_basics.txt`) |
| `Which retrieval method should I use for exact keyword lookup?` | Retrieval Selection (heuristic: BM25) |
| `What does the document say about the date of Python's release?` | Document Search (not Date and Time) |

### Agent API

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/agent/tools` | Tool metadata, mode labels, Ollama status and history limit |
| POST | `/api/agent/run` | Run one agent request |
| GET | `/api/agent/history` | Agent history for this session (bounded to 20 entries) |
| POST | `/api/agent/clear` | Clear agent history for this session |

`AgentRequest` fields: `message`, `tool` (`auto` or a tool name), `strategy`,
`top_k`, `retrieval_method`, `mmr_lambda`, `source`, `max_sentences` and
`timezone`. `AgentResponse` returns the query, selected tool and label,
arguments, final answer, tool result, sources, citations, passages, agent
mode, selection source, selection reason and note, LLM model, Ollama
availability, fallback reason, tool time and total time.

Example API calls:

```bash
curl -X POST http://127.0.0.1:8000/api/agent/run \
  -H "Content-Type: application/json" \
  -d '{"message": "Calculate (12 + 8) * 3 / 5"}'

curl -X POST http://127.0.0.1:8000/api/agent/run \
  -H "Content-Type: application/json" \
  -d '{"message": "What is retrieval augmented generation?", "tool": "document_search", "strategy": "recursive", "retrieval_method": "hybrid", "top_k": 3}'
```

Validation: empty messages, unknown tools, bad `top_k`, bad `max_sentences`,
unknown retrieval methods, bad MMR lambda, bad timezone, bad source names,
malicious calculator expressions and division by zero return HTTP 400 with a
clear message. Document tools without indexed documents return HTTP 409.
Calculator, Date and Time and Retrieval Selection (heuristic) work without
uploaded documents. Each session has its own locked, bounded history; it
resets when documents are processed again, when the session is cleared or on
the clear-history call.

### AI Agent in the web app

1. Open **AI Agent** in the sidebar.
2. Type a query or click an example prompt button.
3. Choose **Auto (agent chooses)** or one of the five tools manually.
4. When relevant, choose the chunking strategy, retrieval method, MMR
   lambda, top-k, document source and summary length. Irrelevant controls
   are hidden for the chosen tool.
5. Click **Run Agent**. The execution flow is shown at the top:
   User Query -> Tool Selection -> Tool Execution -> Final Answer.
6. Each answer card shows the tool badge, selection mode badge, selection
   source, tool execution time, total time, Ollama availability, final
   answer, citations, sources, expandable retrieved passages and expandable
   tool arguments and execution details. History stays in the session and
   **Clear History** removes it.

### Week 3 test results

- Full suite: `.venv\Scripts\python.exe -m pytest -q` -> **342 passed,
  4 skipped** in 332.71 s (346 tests: 303 existing + 43 new Week 3 agent
tests).
- New tests: `tests/test_agent_tools.py` (five tools), `tests/test_agent.py`
  (rule-based selection, manual selection, mocked LLM JSON selection,
  invalid LLM output fallback, missing documents, validation) and
  `tests/test_agent_api.py` (all four endpoints, all five tools, all four
  retrieval methods, summarize filtering, validation, history, bounded
  history, session isolation, Week 1/2 backward compatibility and frontend
  markers).
- `.venv\Scripts\python.exe -m pip check` -> `No broken requirements found.`
- `node --check frontend/js/app.js` -> OK.
- Real server: started `.venv/Scripts/python.exe main.py`, set ONNX +
  NumPy (FAISS is blocked by a Windows Application Control policy on this
  machine), processed sample documents, and verified all five tools through
  `/api/agent/run` and in the browser. Document Search, BM25, hybrid and MMR
  labels, calculator, local/UTC time, source-filtered summaries, heuristic
  retrieval selection, validation errors, history and clearing were checked.
  Existing ingestion, Retrieval Comparison and Document Chat still worked.
- LLM-driven selection was tested with mocked Ollama clients only. Local
  Ollama is not installed or running here (`ConnectTimeout`), so no real
  local model integration test was done. Rule-based selection was the live
  path on this machine.
- The existing `test_onnx_evaluation_on_real_dataset_if_available` test now
  skips when the optional FAISS package cannot be imported. FAISS is an
  optional dependency and its DLL is blocked on this machine; this exposes
  no Week 3 regression.

## Setup (Windows, Python 3.12)

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-optional.txt   # optional neural + FAISS
python -m scripts.fetch_onnx_model                    # ONNX model, once
```

Core install works with the lexical fallback embedder and the NumPy store.
The FastAPI interface needs only `fastapi`, `uvicorn` and `python-multipart`
(all in `requirements.txt`). The frontend uses plain HTML, CSS and
JavaScript. It needs no Node.js, npm, CDN or build step. `httpx` is in
`requirements.txt` because FastAPI `TestClient` uses it for the API tests.

NumPy note: the project uses **NumPy >= 2.0, < 3.0**. The installed versions
were checked together: NumPy 2.5.5, pyarrow 26.0.1, FAISS 1.16.1,
ONNX Runtime 1.32.0, SciPy 1.17.1, Streamlit 1.68.0. Streamlit tables and
charts use pyarrow, and pyarrow 26 requires NumPy 2. All automated tests pass
with this set.

### Embedding backends

| Backend | Name for `backend=` | Needs |
|---------|---------------------|-------|
| Sentence Transformers | `sentence_transformers` | PyTorch CPU, model download |
| ONNX Runtime | `onnx` | `onnxruntime`, `tokenizers`, local model files |
| Lexical hash fallback | `lexical` | NumPy only (not neural) |
| Automatic | `auto` (default) | tries ST, then ONNX, then lexical |

ONNX model provenance: Hugging Face `Xenova/all-MiniLM-L6-v2`, pinned commit
`751bff37182d3f1213fa05d7196b954e230abad9`, license Apache-2.0. This is the
ONNX conversion of `sentence-transformers/all-MiniLM-L6-v2`. The fetch script
pins the revision and verifies SHA-256 checksums of `onnx/model.onnx`,
`tokenizer.json` and `config.json`. Files are saved in
`models/all-MiniLM-L6-v2-onnx/` (gitignored). Inference is CPU only.

Unavailable backends are remembered per process, so the code does not try
them again for each call. Use `clear_embedder_cache()` in tests or after
installing a new backend.

### Vector store backends

| Backend | Name for `store_backend=` | Notes |
|---------|---------------------------|-------|
| FAISS CPU | `faiss` | `IndexFlatIP` on normalized vectors = cosine similarity |
| NumPy | `numpy` | Matrix product cosine similarity |
| Automatic | `auto` (default) | FAISS if it imports, else NumPy |

Indexes save `metadata.json`, `vectors.npy` (`allow_pickle=False`) and
`chunks.json`. Loading checks the store backend, dimension, embedding identity
and chunking configuration. Incompatible indexes are rejected.

## Run tests

```bash
.venv\Scripts\python -m pytest -q
```

The suite has 346 tests: 303 existing Week 1-2 tests plus 43 new Week 3
agent tests (`tests/test_agent_tools.py`, `tests/test_agent.py`,
`tests/test_agent_api.py`).

Latest full run: **342 passed, 4 skipped** in 332.71 s. Three skips are
existing optional-environment guards. The fourth is the existing ONNX
real-dataset evaluation test, which now skips because the optional FAISS
package cannot be imported on this machine. The run also prints harmless
warnings from Hugging Face cache symlinks and a renamed Sentence
Transformers method.

## Run the web app (FastAPI, primary interface)

```bash
.venv\Scripts\python.exe main.py
```

Open http://127.0.0.1:8000 in a browser. The server binds to `127.0.0.1`
only. To use another port, set the `DOCUMIND_PORT` environment variable, or run:

```bash
.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

The FastAPI backend serves the frontend from the same origin. No CORS setup
is needed. The page title is "DocuMind AI" and the subtitle is "Intelligent
Document Retrieval and Chunking Analytics".

### Dashboard sections

1. **Overview**: real runtime metrics (embedding backend, model, vector
   store, FAISS availability, Ollama availability), pipeline diagram,
   active collection, loaded documents table.
2. **Document Ingestion**: drag-and-drop or browse to upload PDF/TXT files
   (validated: type, size up to 5 MB each, up to 20 files, duplicate names,
   empty files, unreadable PDFs), sample document list, previews, chunk
   size and overlap, process-all or selected strategies, processing
   progress, chunk statistics table.
3. **Chunk Explorer**: strategy and document filters, text search,
   pagination, chunk statistics and chunk cards with source, page, offsets,
   IDs and backend labels.
4. **Evaluation Dashboard**: built-in sample evaluation, custom labeled
   evaluation JSON for the current documents, full metrics table,
   CSS/SVG quality and latency charts, direct vs paraphrased table,
   unanswerable diagnostics, JSON and CSV downloads. Sample evaluation and
   current collection statistics are kept separate. No accuracy is guessed.
5. **Intelligent Recommendation**: accuracy-first, speed-first and balanced
   modes. Shows ranking, scores, weights, normalized metrics, measured
   values, reasons, tolerance details and limitations from the measured
   report only.
6. **Retrieval Comparison**: enter one query, choose a chunking strategy,
   top-k and MMR lambda, then click **Compare all methods**. Shows four
   responsive cards (semantic, BM25, hybrid RRF, MMR) with method-specific
   scores, score labels, sources, citations, chunk text, query embedding
   time, search time and total retrieval time, plus a CSS bar chart that
   compares retrieval execution time.
7. **Document Chat**: strategy selector (with the validated recommended
   strategy when available), retrieval method selector (semantic, BM25,
   hybrid RRF, MMR), MMR lambda control when MMR is selected, top-k,
   extractive or optional generative mode, min-similarity threshold for
   semantic retrieval only, suggestion chips, chat bubbles, source
   citations, retrieved passages with method-specific score labels,
   timings, insufficient-evidence messages and clear chat.
8. **AI Agent**: single agent section with query input, automatic and
   manual tool selection (all five tools), example prompts, retrieval
   method, chunking strategy, top-k, MMR lambda, summary length and source
   controls, Run Agent, Clear History, execution flow, conversation
   history, tool and selection-mode badges, tool and total times, final
   answer, citations, sources, expandable passages, expandable tool
   arguments and execution details, plus loading, empty and error states.

### FastAPI endpoints

| Method | Path | Purpose |
|--------|------|---------|
| GET | `/api/health` | Health and runtime check |
| GET | `/api/overview` | Runtime, collection, pending uploads, evaluation summary |
| GET/POST | `/api/settings` | Read or change embedding and store backends |
| GET | `/api/ollama/status` | Cached local Ollama status (never downloads) |
| GET | `/api/documents/sample` | Sample document list and previews |
| POST | `/api/documents/upload` | Validate and preview uploaded PDF/TXT files |
| POST | `/api/documents/process` | Build indexes for sample or pending uploads |
| GET | `/api/chunks` | Chunk statistics and paginated chunks |
| GET | `/api/evaluation/sample-info` | Sample dataset summary |
| POST | `/api/evaluation/sample` | Run the labeled sample evaluation |
| POST | `/api/evaluation/custom` | Run a custom labeled evaluation |
| GET | `/api/evaluation/results` | Stored evaluation results |
| GET | `/api/evaluation/report.json` | Download the JSON report |
| GET | `/api/evaluation/report.csv` | Download the CSV comparison |
| GET | `/api/recommendation?mode=` | Recommendation for one mode |
| POST | `/api/retrieval/search` | Ranked chunks for one retrieval method (no answer) |
| GET | `/api/agent/tools` | AI agent tool metadata, mode labels and Ollama status |
| POST | `/api/agent/run` | Run one AI agent request (one tool per request) |
| GET | `/api/agent/history` | AI agent history for this session (max 20 entries) |
| POST | `/api/agent/clear` | Clear AI agent history for this session |
| GET/POST | `/api/qa` | Chat history or one question (`retrieval_method`, `mmr_lambda`) |
| POST | `/api/qa/clear` | Clear chat history |
| POST | `/api/session/clear` | Clear all state for this session |

Sessions: each browser gets an `HttpOnly` cookie `documind_session`. Its
state (pending uploads, documents, indexes, evaluation, chat history, bounded
agent history) stays in server memory for that session only. Another browser session sees none
of it. A busy session refuses a second heavy task with HTTP 409, so double
clicks cannot start duplicate processing. Old sessions are evicted when
the session limit is reached. Uploads are loaded from a temporary folder
that is removed at once; no uploaded file is saved in the project folder.

Changing the embedding backend, vector store backend or document
collection invalidates old indexes and results, and the UI asks you to
process again.

### Streamlit backup interface (Phase 6)

```bash
.venv\Scripts\streamlit.exe run app.py
```

Open http://127.0.0.1:8501 in a browser. `.streamlit/config.toml` sets the
dark navy/blue/purple theme and headless mode. Use `--server.port` to change
the port. The Streamlit app still passes its own tests (`tests/test_app.py`).

### Streamlit app sections (backup, sidebar navigation)

1. **Overview**: active embedding backend, vector store backend, FAISS
   availability, Ollama availability, document count, chunk count, quick
   start guide.
2. **Document Ingestion**: upload PDF/TXT files (validated: type, size up to
   5 MB each, up to 20 files, duplicate names, empty files) or use the four
   sample files. Set chunk size and overlap. Builds indexes for fixed,
   recursive and semantic chunking. Documents and indexes stay in memory for
   the session only.
3. **Chunk Explorer**: pick a strategy and a document filter. Shows chunk
   count, size statistics, timing, a table of chunks and expandable chunk
   text with character offsets.
4. **Evaluation Dashboard**: run the labeled sample evaluation (30 answerable
   questions, 5 unanswerable diagnostic questions) with the current
   documents. Shows the comparison table, charts, direct vs paraphrased
   results, downloaded JSON and CSV reports. User-uploaded documents cannot
   run the sample evaluation: accuracy numbers require evidence labels that
   match the actual documents. The app shows a clear message instead of
   reporting invalid metrics.
5. **Intelligent Recommendation**: accuracy-first, speed-first and balanced
   modes. Shows ranking, scores, weights used, normalized metrics,
   contributions and limitations. The recommended strategy is passed to
   Q&A only when the evaluation matches the current document collection.
6. **Document Q&A**: choose a strategy (a validated recommended strategy
   appears as an option) or another indexed strategy. Ask a question. Shows
   the answer with source citations, the answer mode label, retrieved
   passages with scores, timings, a confidence note and chat history.
   Session isolation: documents, indexes, reports and chat history are kept
   in Streamlit session state for one browser session only. No files from
   uploads are saved in the project folder; uploaded bytes are loaded from a
   temporary folder that is removed at once. Changing the embedding backend,
   vector store backend, chunk settings or document collection invalidates
   old indexes and results, and the app asks you to process again.

## Usage (library)

```python
from documind.config import SAMPLE_DOCS_DIR
from documind.embeddings import EmbeddingModel
from documind.ingestion.loaders import load_directory
from documind.pipeline import RAGPipeline

docs = load_directory(SAMPLE_DOCS_DIR, skip_errors=False)
model = EmbeddingModel(backend="auto")
pipeline = RAGPipeline(embedding_model=model, store_backend="auto")
for strategy in ("fixed", "recursive", "semantic"):
    pipeline.index_documents(docs, strategy=strategy, persist_dir="outputs/indexes")

response = pipeline.search("What is retrieval augmented generation?", "recursive", top_k=3)
for result in response.results:
    print(result.rank, round(result.score, 4), result.chunk.citation)

# Week 2 retrieval methods (default stays "semantic")
hybrid = pipeline.search("What is retrieval augmented generation?", "recursive", top_k=3, method="hybrid")
mmr = pipeline.search("What is retrieval augmented generation?", "recursive", top_k=3, method="mmr", mmr_lambda=0.5)
print(hybrid.retrieval_method, hybrid.score_label)
print(mmr.retrieval_method, mmr.score_label, mmr.mmr_lambda)

# Week 3 single agent (offline rule-based selection when Ollama is absent)
from documind.agent import run_agent

result = run_agent("Calculate (12 + 8) * 3 / 5", ollama_status={"available": False})
print(result.tool, result.answer_text, result.selection_source)
result = run_agent("What is retrieval augmented generation?", pipeline=pipeline,
                   ollama_status={"available": False})
print(result.tool, result.answer_text, len(result.passages), result.citations)
```

## Phase 5: evaluation and recommendation

Run the complete evaluation on the sample documents:

```bash
.venv\Scripts\python -m scripts.run_evaluation
```

Useful options:

```bash
# Reuse indexes saved by an earlier run (indexing timings become n/a)
.venv\Scripts\python -m scripts.run_evaluation --reuse-indexes

# Other settings
.venv\Scripts\python -m scripts.run_evaluation --chunk-size 500 --overlap 100 \
    --timing-runs 3 --query-runs 3 --backend auto --store-backend auto
```

The script writes reports to `outputs/evaluation/`:

- `evaluation_report.json`: metadata, dataset summary, all metrics, per-question
  results, unanswerable diagnostics, recommendation input and recommendations.
- `metrics_comparison.csv`: one row per strategy with metrics, timings,
  storage size, embedding backend and vector store backend.
- `indexes/<strategy>/`: saved vector indexes (safe format).

### Evaluation dataset (`data/eval/eval_questions.json`, version 1.0)

- 30 answerable questions: Python 8, Artificial Intelligence 7,
  Machine Learning 7, Retrieval-Augmented Generation 8.
- Question types: factual 10, conceptual 7, explanatory 6, paraphrased 7.
- 5 unanswerable questions in a separate list. They are reported as a
  diagnostic only and are never part of the retrieval metrics.
- Every answerable question has: id, question, expected answer, category,
  question type, source file, page number (for PDFs) and a verified evidence
  passage copied from the document. The evaluator checks that each evidence
  passage exists in the loaded document text.

### Evidence-level relevance and metrics

Labels use the verified evidence passage, not the file name. The evaluator
finds the exact character span of the evidence in the original document. A
retrieved chunk is relevant when it comes from the same source and page and
covers at least 50% of the evidence span. This rule is the same for every
chunking strategy.

For one question with `total_evidence` evidence passages:

| Metric | Definition |
|--------|------------|
| Hit@k | 1 if any relevant evidence appears in ranks 1..k, else 0. Average over questions. |
| Recall@k | Distinct evidence passages matched in ranks 1..k divided by `total_evidence`. |
| Precision@k | Distinct evidence passages matched in ranks 1..k divided by k. |
| Reciprocal rank | 1 divided by the rank of the first relevant chunk (0 if none). |
| MRR | Mean reciprocal rank over questions. |
| Average similarity | Mean cosine score of returned chunks. Diagnostic only. Not accuracy. |

Distinct evidence passages are counted with sets. Two overlapping chunks that
contain the same evidence passage count once. This stops duplicate chunks
from inflating recall or precision.

Metrics are reported for all answerable questions, for direct questions
(non-paraphrased) and for paraphrased questions. Cosine similarity is never
treated as retrieval accuracy or answer correctness.

### Performance metrics

- Chunk count, average/minimum/maximum chunk size.
- Chunking time, chunk embedding time and index creation time: median of
  repeated timing runs (default 3). Model initialization time is measured
  once and reported separately.
- Average and median retrieval latency per question: measured query
  embedding time + one vector store search. Query embeddings are cached per
  unique question and shared by all strategies.
- Index storage size: size of the saved index files in bytes.

### Recommendation engine

`documind/recommendation/recommender.py` uses transparent weighted scores.
Metrics are min-max normalized across strategies to [0, 1]. Quality metrics
use "higher is better"; time and storage metrics use "lower is better".
If all strategies have the same value for a metric, each gets 1.0. A metric
missing for any strategy is skipped, the remaining weights are rescaled to 1,
and a limitation is recorded.

Tolerance: time and storage metrics have a default relative tolerance of 5%
(`mrr` and other quality metrics: 0%). When the spread between strategies is
smaller than the tolerance, all strategies get 1.0 for that metric and the
reason text says so. This stops tiny timing noise (for example 8.41 ms vs
8.46 ms) from picking a winner.

| Mode | Default weights |
|------|-----------------|
| `accuracy_first` | MRR 0.40, Hit@1 0.30, Hit@5 0.30 |
| `speed_first` | average retrieval latency 0.50, embedding time 0.20, chunking time 0.10, MRR 0.20 |
| `balanced` | MRR 0.25, Hit@5 0.15, average retrieval latency 0.25, embedding time 0.12, chunking time 0.08, index storage 0.15 |

Each result contains the recommended strategy, the full ranking, actual
scores, the weights used, normalized metrics, reasons (including weighted
contributions) and limitations. Ties are broken by a fixed strategy order
(`fixed`, `recursive`, `semantic`) and the tie is reported. Reasons name the
real leader of each metric; they never say "fastest" or "best" in a general
sense. Average similarity is diagnostic only and is rejected as a
recommendation weight. The engine never assumes that semantic chunking is
the best strategy.

Actual result of the latest run (ONNX MiniLM, FAISS, chunk size 500, overlap
100, 30 answerable questions):

| Strategy | Chunks | Hit@1 | MRR | Hit@5 |
|----------|--------|-------|-----|-------|
| fixed | 29 | 0.800 | 0.894 | 1.000 |
| recursive | 32 | 0.867 | 0.915 | 1.000 |
| semantic | 35 | 0.800 | 0.863 | 0.967 |

- `accuracy_first` recommends **recursive** (weighted score 1.0000).
- Timing-dependent modes can change between runs because they use measured
  timings and index storage. In earlier runs `speed_first` recommended
  **fixed** (0.9204) and `balanced` recommended **fixed** (0.9005). A later
  run through the FastAPI interface gave `balanced` -> **recursive** (0.938)
  with the same retrieval metrics. The app always shows the scores, weights
  and timings of the run in front of you.

These values describe this small sample collection only.

## Phase 6: answer modes

### Extractive mode (default, works on this machine)

`documind/generation/extractive.py` selects up to 3 sentences from the
retrieved chunks that share words with the question. It returns the sentences
with numbered citations. It does not generate text and it is labeled
"Extractive response ... not LLM-generated text".

Evidence gate (insufficient-evidence flow):

- No retrieved chunks: returns an insufficient-evidence message.
- Top similarity score below `min_similarity` (default **0.20**): returns an
  insufficient-evidence message.
- No retrieved sentence shares a question term: returns an insufficient
  evidence message.

`min_similarity = 0.20` is a **heuristic**. It was chosen before looking at
individual questions, is not a calibrated probability that an answer exists,
and was not tuned on the 5 unanswerable questions. The 5 unanswerable
questions are not used to fit the threshold; see "Known limitations".

### Generative mode (optional local Ollama, unavailable here)

`documind/generation/rag.py` builds a grounding prompt that tells the model
to use only the supplied evidence passages, to cite passage numbers like [1],
to say when the evidence is not enough, and to treat text inside `<passage>`
tags as untrusted data (never as instructions). `ollama_client.py` talks to
a local Ollama server at `http://127.0.0.1:11434` with short timeouts. It
never downloads a model and never installs Ollama.

When Ollama is not reachable, has no local model, times out or returns an
error, the answer automatically falls back to extractive mode and says why.
The app never shows an LLM answer when no LLM was used. Generative mode was
tested with mocked HTTP responses and a fake client only, because Ollama is
not installed and not running on this machine. To use it later, install
Ollama yourself, start it, pull one lightweight model (for example
`ollama pull llama3.2:1b`), and choose Generative in the Q&A section.

### Q&A code example

```python
from documind.embeddings import EmbeddingModel
from documind.generation import ask_question
from documind.pipeline import RAGPipeline

pipeline = RAGPipeline(embedding_model=EmbeddingModel(backend="onnx"), store_backend="faiss")
pipeline.index_documents(docs, strategy="recursive", chunk_size=500, overlap=100)

result = ask_question(pipeline, "What is retrieval augmented generation?", strategy="recursive")
print(result.answer.mode)          # extractive
print(result.answer.answer_text)   # numbered sentences with [1] markers
print(result.answer.sources)       # citation, chunk id, similarity, offsets
print(result.to_dict())            # question, passages, timings, mode label
```

## Known limitations

- **py-08 question**: the semantic chunker splits the Python evidence for
  question py-08 into overlapping chunk `semantic:python_basics.txt:p0:c4`
  (chars 1044-1382). That chunk covers the evidence (overlap 1.0) but ranks 6
  with similarity 0.3205, behind five other chunks. This is a normal
  chunk-boundary and retrieval ranking limitation in a small collection. No
  code defect was found, and the evaluation label was not changed.
- **Ollama**: not installed and not running here. Generative mode is
  implemented but only verified with mocked tests. CPU generation speed for
  a real local model was not measured on this machine. Week 3 LLM-driven
  tool selection also uses the optional local Ollama model and was tested
  with mocked clients only. It uses a JSON prompt with strict validation,
  not native Ollama function calling, and falls back to offline rules when
  the model is unavailable, times out or returns invalid output.
- **Single agent (Week 3)**: one tool runs per request. There is no
  multi-step planning, tool chaining or autonomous loop. Offline rule-based
  selection uses keyword rules and can misclassify unusual requests; manual
  tool choice removes that ambiguity. The calculator uses floating-point
  arithmetic with fixed length, AST, exponent and result limits. Document
  summarization is extractive only (no abstractive summary without an LLM).
  Retrieval Selection is a query-wording heuristic; it does not compare raw
  scores across retrieval methods, and chunking reuse needs a valid
  evaluation that matches the current documents. Agent history stays in
  session memory and is bounded to 20 entries.
- **FAISS on this machine**: Windows Application Control currently blocks
  the optional FAISS DLL (`_swigfaiss`). The app used ONNX embeddings with
  the NumPy vector store for the Week 3 verification, and the
  `test_onnx_evaluation_on_real_dataset_if_available` test now skips when
  FAISS cannot be imported. No Week 1-3 code depends on FAISS being present.
- **Extractive threshold**: `min_similarity = 0.20` is heuristic, not
  calibrated. In a diagnostic on the 5 unanswerable questions, 4 of 5 top
  scores were below 0.20 (highest was 0.366 for the Rust question). A high
  score alone is not proof that an answer exists.
- **Uploaded documents**: accuracy metrics and recommendations need
  evidence-labeled questions that match the collection. The sample dataset
  applies to the sample documents only, so uploaded documents can use
  chunking, exploration and Q&A, but not the sample evaluation.
- PyTorch and Sentence Transformers can be blocked by Windows Smart App
  Control or an organization policy. The project does not change security
  settings. ONNX Runtime and the lexical fallback work without PyTorch.
- The sentence splitter uses rules. A dotted acronym followed by a name
  (for example "U.S. Army") stays joined. An acronym before a common
  sentence starter ("U.S. Next year") ends the sentence. The same rule
  covers "Ph.D.", "a.m." and "p.m.". Rare ambiguous cases (for example a
  capitalized noun after "p.m.") stay joined.
- The evaluation uses a small sample dataset (30 questions, 6 document
  pages). Results and recommendations describe this collection only. They
  are not proof that a strategy is best for every document set.
- Recommendation scores depend on the default weights, on min-max
  normalization and on the 5% tolerance for time and storage metrics.
- **Retrieval methods**: semantic search (cosine similarity), BM25 keyword
  search, hybrid RRF and MMR are available. Their scores use different
  scales. They are not comparable across methods, and the cosine
  `min_similarity` threshold applies to semantic retrieval only. BM25 sees
  exact word forms only (no stemming or synonyms), so a query must share
  words with a chunk to match. The default `lambda=0.5` for MMR and
  `k=60` for RRF are common starting values, not tuned results for every
  collection.
- The average similarity metric is a diagnostic value only.
- Web interface state lives in server memory, keyed by an `HttpOnly` cookie.
  A new browser session starts with no documents and no evaluation. A server
  restart clears all sessions. The app is designed for one local Uvicorn
  worker process.
- The FastAPI interface was checked with automated API tests and HTTP checks
  against a running server. A full manual visual review in a desktop browser
  was not done in this environment; check the layout and controls in your
  browser on first run.
- The bundled NumPy 2 dependency is needed by pyarrow (Streamlit tables and
  charts). Older NumPy 1.26 breaks `st.dataframe` and charts in Streamlit
  1.68. The FastAPI frontend does not use pandas or pyarrow; it draws charts
  with CSS and SVG.

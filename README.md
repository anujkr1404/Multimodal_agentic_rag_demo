# AGENTIC RAG DEMO

AGENTIC RAG DEMO is a multimodal, hybrid document RAG app built with Streamlit and LangGraph. Load the built-in [Harbor Energy sample](samples/harbor-energy.pdf) in one click or upload your own text-based PDF/TXT in the sidebar, ask questions in a ChatGPT-style chat workspace, and click any citation chip to inspect the exact source page.

## Two-minute walkthrough

1. Click **Try sample PDF (Harbor Energy)** on the welcome screen (or upload a PDF/TXT in the left sidebar).
2. **Why did the electrification pilot begin?** Look for the citation chip to page 1.
3. **Compare South Pier shore power in the table with the June chart peak.** Open the table and chart citations on pages 2 and 3, then expand **Execution trace**.
4. **Who owns the harbor's offshore wind turbines?** The app states specifically what is not mentioned in the document instead of hallucinating.

```mermaid
flowchart LR
    Upload[PDF or UTF-8 text] --> Worker[Sandboxed PDF Worker]
    Worker --> Session[Private session index]
    Session --> Cache{Session query cache}
    Cache -->|Hit| Answer[Instant cached answer]
    Cache -->|Miss| Graph[LangGraph routing + multi-query plan]
    Graph --> Keyword[BM25+ keyword search]
    Graph --> Semantic[Cohere embed-v3 or BGE Small]
    Keyword --> Fusion[Reciprocal rank fusion]
    Semantic --> Fusion
    Fusion --> Rerank[Cohere rerank-v3.5 or RRF top 5]
    Rerank --> Answer[Cited answer and page preview]
    Graph -. optional plan .-> LLM[NVIDIA Nemotron / Groq Qwen]
    Rerank -. grounded synthesis + optional page PNG .-> LLM
```

## Project structure

- `app.py` — Streamlit UI (ChatGPT-style sidebar, scrollable chat thread, session-scoped query cache, citation chips, and sticky source preview).
- `ui.css` — Custom theme, right-aligned user bubbles, compact citation pills, and responsive layout.
- `retrieval.py` — Upload validation, document chunking/metadata enrichment, LangGraph workflow (`route -> text / structured -> answer`), and visual page selection.
- `hybrid.py` — Per-session `BM25Plus` + dense vector index (`CohereEncoder` for `embed-english-v3.0` + `rerank-v3.5`, with local `BAAI/bge-small-en-v1.5` fallback) and multi-query RRF fusion.
- `groq_agent.py` — Bounded LLM client supporting NVIDIA NIM (`nvidia/nemotron-3.5-lightning-30b-a3b`) and Groq (`qwen/qwen3.8-27b`), rate/daily budget (`8/min`, `80/day`), and citation validation.
- `pdf_ingest.py` / `pdf_worker.py` — Fresh resource-limited subprocess for untrusted PDFs (text, tables, chart captions, and PNG previews).
- `chunking.py` — Shared `800`-character / `200`-overlap passage chunker.
- `samples/` — Precomputed synthetic sample PDFs (`harbor-energy.pdf`, `orchard-water.pdf`), PNGs, and JSON manifests.
- `tests/` — Offline unit, Streamlit `AppTest`, hybrid/API mock, and PDF worker tests.

## Run locally

Use Python 3.12. Installation and the first local BGE Small download require network access (unless `COHERE_API_KEY` or `DEMO_DISABLE_BGE=1` is set).

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Environment flags (for deployment & operations)
- `DEMO_PAUSE_UPLOADS=1` — Pauses new uploads cleanly without code changes.
- `DEMO_DISABLE_PDF_UPLOADS=1` — Disables personal PDF uploads while keeping `.txt` uploads and the bundled sample PDFs active.
- `DEMO_DISABLE_BGE=1` — Skips loading the local BGE Small model (uses Cohere if configured, otherwise `BM25Plus`).

### Personal PDF uploads & isolation

The app accepts one unlocked, text-based PDF up to **5 MB** and **20 pages**. A fresh worker extracts text, detectable tables (`<= 4` per page, `<= 25` rows each), and chart captions, and renders bounded PNG previews. Scanned/image-only PDFs require OCR and are rejected cleanly.

The worker runs without app secrets and applies:
- **Linux (`libseccomp2` from `packages.txt`):** strict syscall allowlist, `1536 MiB` address-space ceiling, `20–22s` CPU limit, `6 MB` output limit.
- **macOS:** native `sandbox_init` profile, `20–22s` CPU limit, `6 MB` output limit.
- **Both platforms:** single-upload semaphore (`BoundedSemaphore(1)`), `25s` wall timeout, and a `psutil` `512 MiB` resident-memory watchdog.

### Configure AI & Cohere keys

Add keys to **Streamlit Cloud Secrets** or local `.streamlit/secrets.toml` (git-ignored):

```toml
# LLM (NVIDIA NIM preferred when set; falls back to Groq)
NVIDIA_API_KEY = "nvapi-..."
GROQ_API_KEY = "gsk_..."

# Optional Cohere embeddings + reranking (falls back to local BGE Small / BM25+)
COHERE_API_KEY = "..."
```

- **LLM:** Uses `nvidia/nemotron-3.5-lightning-30b-a3b` when `NVIDIA_API_KEY` is configured (or `qwen/qwen3.8-27b` with `GROQ_API_KEY`). One call plans multi-query retrieval (`1–3` query variants) and a second synthesizes a strictly grounded answer at `temperature = 0.0` (optionally with one rendered PDF page PNG). Repeat questions in the same session are served from `state.answer_cache` with **0 LLM calls**.
- **Embedder & Reranker:** Uses Cohere `embed-english-v3.0` (1024-dim) + `rerank-v3.5` when `COHERE_API_KEY` is configured, automatically falling back to local `BAAI/bge-small-en-v1.5` (384-dim) and/or `BM25Plus` + RRF on missing key or API failure.

## Offline evaluation & CI

After installing `requirements-dev.txt`, run the full suite without API keys or network access:

```sh
pytest -q
```

| Suite | Scope | Count |
| --- | --- | --- |
| [tests/test_demo_eval.py](tests/test_demo_eval.py) | Retrieval, routing, prompt-injection defense, upload limits, chunking, title/skills extraction | 31 passed |
| [tests/test_app.py](tests/test_app.py) | Streamlit `AppTest` walkthrough, visual page citations, session isolation/expiry, query cache, fallbacks | 9 passed |
| [tests/test_hybrid.py](tests/test_hybrid.py) | Hybrid RRF, multi-query fusion, Cohere embed/rerank, NVIDIA/Groq payload validation & HTTP 429 cooldown | 10 passed |
| [tests/test_pdf_upload.py](tests/test_pdf_upload.py) | Personal PDF worker sandbox, limits, timeouts, and watchdogs | 10 total (2 passed in nested sandbox; all 10 run on Ubuntu CI with `libseccomp2`) |

GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs the full 60-test suite on `ubuntu-latest` with `libseccomp2` (`REQUIRE_PDF_SANDBOX=1`) on every push to `main`.

See [the demo and release plan](DEMO_PLAN.md) for deployment rehearsal and security checks.

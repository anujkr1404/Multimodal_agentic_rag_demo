# AGENTIC RAG DEMO

AGENTIC RAG DEMO is a hybrid document RAG demo. Upload your own text-based PDF or the [Harbor Energy sample](samples/harbor-energy.pdf), then follow the citations from the conversation to the original pages. Once a Groq Free plan key is configured, questions automatically use the model.

## Two-minute walkthrough

1. **Why did the electrification pilot begin?** Look for the citation to the operational overview on page 1.
2. **Compare South Pier shore power in the table with the June chart peak.** Open the table and chart citations on pages 2 and 3, then expand the execution trace.
3. **Who owns the harbor's offshore wind turbines?** The app reports that it cannot find supporting evidence.

```mermaid
flowchart LR
    Upload[PDF or UTF-8 text] --> Session[Private tab state]
    Session --> Graph[LangGraph rule-based routing]
    Graph --> Keyword[BM25 keyword search]
    Graph --> Semantic[BGE Small semantic search]
    Keyword --> Fusion[Reciprocal rank fusion]
    Semantic --> Fusion
    Fusion --> Evidence[Cited excerpts and source preview]
    Graph -. optional plan .-> Groq[Groq Qwen 3.8 27B]
    Evidence -. optional synthesis .-> Groq
```

## Run locally

Use Python 3.12. Installation and the first BGE Small model download require network access. BGE runs on the app CPU through FastEmbed and shares one model instance across tabs. Document vectors stay in the owning tab. If the encoder is unavailable, the app uses BM25.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For Community Cloud, use `app.py` as the entry point and Python 3.12. Set the server environment variable `DEMO_PAUSE_UPLOADS=1` and restart the app to pause new uploads. Unset it and restart to resume.

### Personal PDF uploads

The app accepts one unlocked, text-based PDF up to 5 MB and 20 pages. A fresh worker extracts text, detectable tables, and readable chart captions, and renders bounded PNG previews. Scanned PDFs require OCR and are outside this release.

The worker runs without the app's keys. It applies a macOS sandbox or a Linux seccomp allowlist before reading the PDF, allows one upload job at a time across the app, and stops after nine seconds of wall time. Linux enforces a 512 MiB address-space limit. A parent watchdog samples resident memory on both platforms and terminates the worker above 512 MiB. The temporary worker output is capped and discarded after the request. Previews are shown inline in the owner's session.

Community Cloud installs `libseccomp2` from `packages.txt`. Verify a personal PDF upload on the deployed instance before sharing the URL. If worker confinement is unavailable, the app rejects personal PDFs and the bundled sample and TXT paths remain available.

### Enable Groq AI answers

1. Create a Groq API key on the **Free** plan. Leave billing upgrades off for this demo.
2. Add `GROQ_API_KEY` to Streamlit Cloud Secrets. For local development, use the environment or the ignored `.streamlit/secrets.toml` file. Keep the key out of Git.
3. Ask a question. Groq automatically receives the question and every full chunk selected for the answer. For a visual question, mention a PDF page number or choose **PDF page for visual questions**. The app can also find a chart page from its retrieved caption. The upload panel describes this processing and asks visitors to use non-sensitive documents.

One Qwen 3.8 27B call can plan retrieval and a second generates the answer. The answer call can include one rendered PDF page alongside the retrieved text. The page image receives its own citation ID. The app validates tool names and citation IDs. An in-process budget of eight calls per minute and 80 calls per rolling day protects the shared quota. When the app cannot get a model answer, the chat shows **llm limit crossed or not reachable**. Successful answers show clickable citations and the **Execution trace** when available.

## Offline evaluation

After installing `requirements-dev.txt`, run the evaluation without an API key or network access.

```sh
python -m pytest -q tests/test_demo_eval.py
```

| Checks | Local result |
| --- | --- |
| Retrieval, routing, and expected source pages across two synthetic reports | 14 passed |
| Document instructions treated as source content | 1 passed |
| Invalid uploads and document isolation | 7 passed |
| Streamlit upload, citation clicks, reset, expiry, session isolation, and mocked AI fallback | 3 passed |
| Hybrid fusion, HTTP 429 cooldown, and generated citation validation | 3 passed |
| Personal PDF ingestion, citation preview, policy limits, and worker termination | 4 passed on macOS |

Run `python -m pytest -q` to include the Streamlit tests. The second evaluation document is the [Orchard Water sample](samples/orchard-water.pdf).

## Demo scope

- Public uploads support UTF-8 text and personal text-based PDFs where worker isolation is available. The precomputed sample assets keep the recruiter walkthrough usable even if the worker is unavailable.
- Hybrid retrieval combines BM25+ and BGE Small with reciprocal rank fusion. The chart path uses the chart's published caption and labels.
- Chat and document state live in the tab session with a 30-minute deadline. Disconnect cleanup is best effort. Published previews for the synthetic fixtures contain only public sample data.
- The original project used Qdrant hybrid search, Cohere reranking, vision-assisted ingestion, FastAPI, Redis, Docker, and LangSmith evaluations. Its reported metrics apply to that project. The live demo metrics above come from the fixtures in this repository.

See [the demo and release plan](DEMO_PLAN.md) for Community Cloud rehearsal and security checks.

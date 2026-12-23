# Multimodal Agentic RAG recruiter demo

**Demo goal:** In two minutes, show that the system can ingest a complex PDF, choose a retrieval tool, cite verifiable evidence, and decline a question the document cannot answer. Budget $0 using Streamlit Community Cloud, Groq Free, and a public GitHub repository. Live chat requires a configured API key.

**Current implementation:** Hybrid retrieval combines BM25+ with Cohere `embed-english-v3.0` + `rerank-v3.5` (when `COHERE_API_KEY` is configured) or one shared CPU instance of `BAAI/bge-small-en-v1.5` with session-local vectors and RRF fusion. The trace displays the active embedder, rewritten query, and keyword/semantic/hybrid rankings. When `NVIDIA_API_KEY` (`nvidia/nemotron-3.5-lightning-30b-a3b`) or `GROQ_API_KEY` (`qwen/qwen3.8-27b`) is configured, the LLM uses at most two calls per uncached question (multi-query planning + grounded synthesis, with session-scoped query caching for repeats). The answer request can include one rendered PDF page for visual interpretation.

**Personal PDFs:** The worker accepts unlocked, text-based PDFs up to 5 MB and 20 pages. On macOS it applies the native sandbox. On Linux it requires `libseccomp2` and applies a `1536 MiB` address-space ceiling and `20–22s` CPU limit. The parent monitors resident memory and kills a job if it exceeds `512 MiB` RSS or `25s` wall time. Personal PDF text and raster previews use the same session-local search and citation path, verified on both macOS and Ubuntu CI (`REQUIRE_PDF_SANDBOX=1`).

## Two-minute walkthrough

Create a downloadable three-page sample PDF with original text, a structured table, and a simple chart. Use public or synthetic data. Visitors upload it like any other document.

| Time | Recruiter sees |
| --- | --- |
| 0:00–0:25 | Upload the sample. Show the pages and detected content types. |
| 0:25–0:55 | Ask a question answered in prose. Show the retrieved excerpt and page citation. |
| 0:55–1:35 | Ask a question that requires a table and a chart. Show which retrieval tools ran, the relevant table row, and the chart page. |
| 1:35–2:00 | Ask a question with no supporting evidence. Show the insufficient-evidence response. |

## Build order

1. **Ingest and cite.** Extract page text and bounded tables from text-based PDFs. Preserve page numbers and content types. For the sample chart, use a caption or labeled data printed on the chart page and display the chart as source evidence. In the free path, explain that charts with no readable caption or labels require vision for interpretation.
2. **Route and retrieve.** Use a bounded LangGraph workflow for text and structured-evidence retrieval. Label the zero-key mode **Rule-based routing**. Allow both tools when the question needs both kinds of evidence, and stop when evidence is insufficient. Display an expandable trace with the tools actually called, source pages, and elapsed time.
3. **Answer from evidence.** Display a generated answer with clickable citations that open a session-scoped PDF page preview. Allow one planning call and one answer call. Treat uploaded content as evidence and keep it separate from workflow instructions.
4. **Add enhancements only after rehearsal.** Try vision on one selected page and hybrid retrieval with reranking if free quota, latency, and session cleanup permit. Keep Qdrant, Cohere, FastAPI, Docker, Redis, and LangSmith in the full-project architecture. Document which components actually run in the public demo.

## Recruiter handoff

- Put the live demo link, downloadable sample, three walkthrough prompts, and a small architecture diagram at the top of the GitHub README.
- Publish two sample PDFs and 12–20 evaluation questions covering prose, tables, chart labels, and unanswerable questions. Provide one command in the README, `python -m pytest -q tests/test_demo_eval.py`, to run after installing the pinned dependencies. The suite runs locally without network access or API keys and exercises the same zero-key workflow as the app.
- Grade expected tool calls, source pages, and insufficient-evidence outcomes with deterministic checks. Include a PDF fixture with an instruction to ignore the visitor’s question. Verify the workflow treats it as document content, stays within its retrieval tools, and returns the expected evidence-backed answer. Repeat that fixture as a separate smoke test if hosted AI is enabled.
- Publish observed pass counts, the retrieval mode, the query count, and a documented limitation or failure case.
- Present the 500+ PDFs, ~10k pages, ~64% to ~92% precision, and 150+ evaluation queries as results from the original project. Use percentage points for the precision change. Link supporting results if you can share them.
- Show the public demo trace locally in the visitor’s tab. Use LangSmith only for offline evaluation with shareable fixtures.

## Scope

- Deploy from a public GitHub repository to Streamlit Community Cloud. Anyone with the `streamlit.app` URL can use the demo without signing in.
- Target 10 simultaneous visitors, including a burst where all 10 submit work together. Allow brief waits and show a busy message when capacity is full.
- Accept one `.txt` or text-based PDF per session, up to 5 MB. Reject scanned PDFs with a clear message. Cap extracted text, indexed chunks, and parsing work as well as uploaded bytes.

## Retrieval and free-tier answers

- Build keyword and dense embedding indexes in memory for each document. Index prose, table rows, and readable chart captions with their page references. Fuse the rankings and return relevant excerpts or table rows. Provide a clear message when retrieval finds insufficient evidence.
- Generate answers through Groq’s free plan when a key is configured. Check model availability and account limits before deploying. Send the question and retrieval tool names for planning, then the question and every full retrieved chunk selected for synthesis. Tell visitors in the upload panel that selected passages go to Groq and that they should use non-sensitive documents.
- Show **llm limit crossed or not reachable** when the key is missing, requests time out, or the provider quota is exhausted. Keep the provider account on the free plan.
- Start with one in-flight request per session and three simultaneous AI calls across the app. Add a bounded app-wide request budget and cap prompt and output tokens. Bound concurrent parsing separately so ten simultaneous uploads cannot overwhelm memory. Keep the last 10 exchanges per tab and tune these limits after the load rehearsal.

## Isolation and deletion

- Assign each tab an opaque server-generated session ID. Keep uploads, chunks, private indexes, and chat in `st.session_state`. Share only thread-safe clients and data-free coordination resources. Keep prompts, filenames, and excerpts out of application logs.
- Use a fixed 30-minute deadline and a visible sidebar countdown. Check the deadline before starting work and before applying a result. At expiration, notify the visitor, clear the session data, and issue a fresh ID.
- Make **Clear Chat & Files** use the same reset path. Clear the uploader and document index as well as the conversation. Drop late results from the previous session ID.
- Keep uploads in memory and avoid external vector stores. If parsing requires scratch files, scope the directory by session ID and remove it when parsing finishes. If artifacts ever need to survive a request, track their session IDs and deadlines in a lightweight registry and sweep expired artifacts on session start or request entry. Give any external artifacts independent expiry.
- Configure and test a short `server.disconnectedSessionTTL`. Tab closure cleanup depends on when Streamlit detects the disconnect and reclaims the session. Measure the delay on the deployed app and describe it as best effort. The 30-minute deadline and the manual reset apply to app-held data. Groq handles any excerpts it receives under its own data controls.

## Public launch security

- AI answers run automatically when an operator configures a Groq Free plan key. Give LangGraph access only to retrieval tools for the current document. Validate model plans and citation IDs in application code. Treat uploaded content as evidence. Exclude shell access, arbitrary URL fetching, and credentials from model inputs and tool permissions.
- Validate file type and size on the server. Accept one text-based PDF or one UTF-8 text file up to 5 MB. Set separate limits for page count, extracted text, indexed chunks, preview pixel count, processing time, and concurrent parsing. Parse and render arbitrary PDFs in a restricted worker with enforced CPU, memory, and time limits.
- If those PDF worker limits cannot be enforced on Community Cloud, launch with public TXT uploads and the bundled sample PDF. Precompute previews and extracted evidence for the bundled PDF so its walkthrough does not depend on the PDF worker. Enable arbitrary PDF uploads once worker restrictions are verified.
- Serve generated page previews within the owning session. Resolve citations against the current session's document and avoid publishing original uploads through public URLs. Invalidate old preview access and discard pending results when a session is cleared or expires.
- Allow one active job per tab, cap concurrent jobs across the app, and keep any pending queue bounded. Show a busy message when capacity is full. Provide an operator-controlled switch to pause new uploads during abuse.

## Deployment

- Keep `app.py`, pinned `requirements.txt`, `.streamlit/config.toml`, and `.gitignore` in the public repo. Add `packages.txt` only if required. Keep secrets, model weights, and raw datasets outside Git.
- Select the repository, branch, entrypoint, and tested Python version in Community Cloud. Set upload and disconnect limits in `.streamlit/config.toml` and enter the optional provider key through Cloud secrets.
- Open the URL before the demo and run one upload and question. Community Cloud can hibernate after 12 hours without traffic.

## Release checks

- Use two browser contexts with distinct documents. Verify that neither can retrieve the other’s text and that clearing one session leaves the other intact.
- Test manual reset, the 30-minute deadline with a shortened test setting, and closing a tab early. Measure disconnect cleanup and confirm that late results cannot reappear after reset.
- Try empty prompts, repeat clicks, oversized or unsupported uploads, missing credentials, provider timeouts, and exhausted quota. Verify that failed model responses show the specified status without displaying raw excerpts.
- Run 10 sessions with overlapping uploads and questions. Check peak memory, response time, busy responses, quota errors, and cleanup after the burst. Repeat with AI disabled to verify the unavailable status.
- Run the entire recruiter walkthrough in a fresh browser with no provider key. Confirm the table and chart answer shows both sources, the unsupported question returns insufficient evidence, and the visible trace matches the tools actually called.
- Click both citations in the table-and-chart answer and verify that each opens the correct page. Clear the session and confirm the previous previews are no longer accessible.
- Run the one-command evaluation without credentials or network access and confirm it includes the document-instruction fixture.
- Confirm malformed files and files over the configured limits are rejected cleanly. Verify that PDF worker resource limits are enforced on the deployed app before enabling arbitrary PDF uploads.
- In two browser contexts, verify each visitor can open only their own previews and that clear and expiry invalidate the previous previews.
- During the 10-user burst, confirm excess work gets a busy message and the app remains responsive. Verify the operator can pause and resume uploads.

## References

- [Streamlit session state](https://docs.streamlit.io/develop/concepts/architecture/session-state)
- [Streamlit server configuration](https://docs.streamlit.io/develop/api-reference/configuration/config.toml)
- [Community Cloud deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
- [Community Cloud resource limits and hibernation](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)
- [Groq rate limits](https://console.groq.com/docs/rate-limits)
- [Groq data controls](https://console.groq.com/docs/your-data)
- [OWASP File Upload Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html)
- [OWASP Prompt Injection guidance](https://genai.owasp.org/llm2026/llm012026-prompt-injection/)
- [OWASP Denial of Service Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Denial_of_Service_Cheat_Sheet.html)

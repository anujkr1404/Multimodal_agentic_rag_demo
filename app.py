"""Streamlit entry point for the public, credential-free demo."""

import hashlib
import os
from pathlib import Path
from threading import BoundedSemaphore
from time import monotonic, perf_counter
from uuid import uuid4

from langsmith import tracing_context
import streamlit as st

from groq_agent import GroqAgent, RequestBudget
from hybrid import CohereEncoder, Encoder, HybridIndex
from retrieval import SAMPLES, build_graph, load_upload, tokens

SESSION_SECONDS = 30 * 60
LLM_UNAVAILABLE = "llm limit crossed or not reachable"
PROMPTS = (
    "Why did the electrification pilot begin?",
    "Compare South Pier shore power in the table with the June chart peak.",
    "Who owns the harbor's offshore wind turbines?",
)

st.set_page_config(page_title="AGENTIC RAG DEMO | Document RAG", page_icon=":material/description:",
                   layout="wide", initial_sidebar_state="expanded")

st.html(Path(__file__).with_name("ui.css"))

state = st.session_state


@st.cache_resource
def runtime():
    return BoundedSemaphore(3), RequestBudget()


@st.cache_resource(show_spinner=False)
def shared_encoder():
    return Encoder()


@st.cache_resource
def upload_capacity():
    return BoundedSemaphore(1)


def provider_key():
    if key := os.environ.get("GROQ_API_KEY"):
        return key
    try:
        return st.secrets.get("GROQ_API_KEY")
    except FileNotFoundError:
        return None


def nvidia_key():
    if key := os.environ.get("NVIDIA_API_KEY"):
        return key
    try:
        return st.secrets.get("NVIDIA_API_KEY")
    except FileNotFoundError:
        return None


def cohere_key():
    if key := os.environ.get("COHERE_API_KEY"):
        return key
    try:
        return st.secrets.get("COHERE_API_KEY")
    except FileNotFoundError:
        return None


def reset(message=None):
    state.clear()
    state.update(session_id=uuid4().hex, deadline=monotonic() + SESSION_SECONDS,
                 document=None, history=[], answer_cache={}, source=None, upload_key=None, upload_error=None,
                 notice=message, index=None, encoder=None, in_flight=False)


def current(session_id):
    return state.session_id == session_id and monotonic() < state.deadline


def enforce_deadline():
    if monotonic() >= state.deadline:
        reset("Your 30-minute session ended. You can upload a document to start again.")
        st.rerun()


if "session_id" not in state:
    reset()
enforce_deadline()


@st.fragment(run_every="5s")
def session_clock():
    enforce_deadline()
    remaining = max(0, int(state.deadline - monotonic() + 0.999))
    minutes, seconds = divmod(remaining, 60)
    st.caption(f"Session time remaining · {minutes:02d}:{seconds:02d}")


def ask(question):
    question = question.strip()
    if not question or not state.document or state.get("in_flight"):
        return
    session_id = state.session_id
    enforce_deadline()
    visual_page = state.get(f"visual-page-{state.session_id}")
    cache_key = (" ".join(question.split()).casefold(), visual_page)
    cache = state.setdefault("answer_cache", {})
    if cached := cache.get(cache_key):
        turn = (question, cached[1], cached[2], 0.0, cached[4], cached[5], cached[6])
        state.history = (state.history + [turn])[-10:]
        return
    capacity, budget = runtime()
    if not capacity.acquire(timeout=2.0):
        state.notice = "Server is busy. Please try again in a moment."
        return
    state.in_flight = True
    try:
        started = perf_counter()
        with tracing_context(enabled=False):
            inputs = {"query": question, "document": state.document, "index": state.index,
                      "visual_page": visual_page}
            if state.index.vectors is not None:
                inputs["encoder"] = state.get("encoder") or shared_encoder()
            if nvidia:
                inputs["agent"] = GroqAgent(nvidia, budget, provider="nvidia")
            elif key:
                inputs["agent"] = GroqAgent(key, budget)
            result = build_graph().invoke(inputs, config={"recursion_limit": 8})
        elapsed = round((perf_counter() - started) * 1000, 1)
    finally:
        state.in_flight = False
        capacity.release()
    if current(session_id):
        turn = (question, result["evidence"], result["trace"], elapsed,
                result.get("answer"), result.get("notice"), result.get("rewritten"))
        if result.get("answer"):
            cache[cache_key] = turn
        state.history = (state.history + [turn])[-10:]
    enforce_deadline()


paused = os.environ.get("DEMO_PAUSE_UPLOADS") == "1"
nvidia = nvidia_key()
key = provider_key()
cohere = cohere_key()
if state.notice:
    st.toast(state.notice)
    state.notice = None

def load_and_index(name, data, upload_key):
    state.pop(f"visual-page-{state.session_id}", None)
    state.update(document=None, index=None, encoder=None, history=[], answer_cache={}, source=None, upload_key=None, upload_error=None)
    capacity = upload_capacity()
    if not capacity.acquire(blocking=False):
        st.warning("Upload capacity is full. Try again in a moment.")
        st.button("Retry upload")
        return
    try:
        session = state.session_id
        try:
            document = load_upload(name, data)
            error = None
        except ValueError as exc:
            document, error = None, str(exc)
        index = None
        active_encoder = None
        if document:
            with st.spinner("Indexing document…"):
                if cohere:
                    try:
                        active_encoder = CohereEncoder(cohere)
                        index = HybridIndex.build(document.evidence, tokens, active_encoder)
                    except Exception:
                        active_encoder = None
                        index = None
                if index is None:
                    try:
                        active_encoder = None if os.environ.get("DEMO_DISABLE_BGE") == "1" else shared_encoder()
                        index = HybridIndex.build(document.evidence, tokens, active_encoder)
                    except Exception:
                        # A model download or local inference failure keeps BM25 available.
                        active_encoder = None
                        index = HybridIndex.build(document.evidence, tokens, None)
        if current(session):
            state.update(document=document, index=index, encoder=active_encoder, history=[], answer_cache={}, source=None,
                         upload_key=upload_key, upload_error=error)
    finally:
        capacity.release()
    enforce_deadline()


with st.sidebar:
    st.html('<div class="sidebar-brand"><span>AGENTIC RAG DEMO</span><small>Hybrid Document Assistant</small></div>')
    uploaded = st.file_uploader("Upload a document", type=["txt", "pdf"],
                                key=f"upload-{state.session_id}", disabled=paused)
    sample = SAMPLES / "harbor-energy.pdf"
    st.download_button("Download sample PDF", sample.read_bytes(), sample.name,
                       mime="application/pdf", icon=":material/download:", width="stretch")
    st.button("Clear Chat & Files", icon=":material/delete_outline:", width="stretch",
              on_click=reset, args=("Chat and files cleared.",))
    st.caption("PDFs must have selectable text and at most 20 pages.")
    if nvidia or key or cohere:
        llm_name = "NVIDIA" if nvidia else "Groq" if key else None
        providers = " and ".join(name for name in (llm_name, "Cohere" if cohere else None) if name)
        st.caption(f"Use non-sensitive files. Questions and relevant passages or page images are sent to {providers}.")
    if paused:
        st.warning("New uploads are paused.")
    if uploaded is None and state.upload_key not in (None, "sample") and not paused:
        state.pop(f"visual-page-{state.session_id}", None)
        state.update(document=None, index=None, encoder=None, history=[], answer_cache={}, source=None, upload_key=None, upload_error=None)
    if uploaded is not None and not paused:
        data = uploaded.getvalue()
        upload_key = (uploaded.name, hashlib.sha256(data).digest())
        if upload_key != state.upload_key:
            load_and_index(uploaded.name, data, upload_key)
    if state.upload_error:
        st.error(state.upload_error)
    if state.document and state.document.pages:
        st.divider()
        st.selectbox(
            "PDF page for visual questions",
            [None, *range(1, state.document.pages + 1)],
            format_func=lambda page: "Auto" if page is None else f"Page {page}",
            key=f"visual-page-{state.session_id}",
            help="Choose a page if the figure has no searchable caption.",
        )
    st.divider()
    session_clock()
    st.caption("Your chat and uploads are cleared when this session expires.")

doc_badge = f"Active: {state.document.name}" if state.document else "Upload a PDF or TXT in the sidebar to begin"
st.html(f"""
<header class="desk-hero">
  <h1>AGENTIC RAG DEMO</h1>
  <span>{doc_badge}</span>
</header>
""")

main, side = st.columns([1.75, 1], gap="medium")

with main:
    with st.container(border=True, key="chat_panel"):
        if not nvidia and not key:
            st.caption("LLM API key is unavailable.")
        if not state.document:
            st.html("""
            <div class="welcome-box">
              <h2>Chat with your document in seconds</h2>
              <p>Upload your own PDF or TXT in the left sidebar, or try the built-in sample right away.</p>
              <div class="welcome-grid">
                <div class="welcome-step"><strong>1. Upload</strong><span>PDF or UTF-8 TXT (up to 20 pages)</span></div>
                <div class="welcome-step"><strong>2. Ask</strong><span>Text, tables, charts, or page images</span></div>
                <div class="welcome-step"><strong>3. Verify</strong><span>Click any source chip to view the page</span></div>
              </div>
            </div>
            """)
            if st.button("Try sample PDF (Harbor Energy)", type="primary", icon=":material/play_arrow:"):
                load_and_index(sample.name, sample.read_bytes(), "sample")
                st.rerun()
        elif state.document.sample != "harbor-energy":
            st.caption("Ask about the text, or mention a page to ask about a figure.")
        if state.document and state.index.vectors is None:
            st.caption("Semantic search temporarily unavailable.")
        pending = None
        if state.document and state.document.sample == "harbor-energy":
            with st.expander("Try a sample question", expanded=not state.history):
                for i, prompt in enumerate(PROMPTS):
                    if st.button(prompt, key=f"prompt-{i}", width="stretch"):
                        pending = prompt
        thread = st.container(height=440, border=False) if state.document else st.container()
        if question := st.chat_input("Ask anything about your document…", disabled=state.document is None,
                                     max_chars=500, key=f"chat-{state.session_id}"):
            pending = question
        with thread:
            for turn, (question, evidence, trace, elapsed, answer, _notice, rewritten) in enumerate(state.history):
                with st.chat_message("user", avatar=":material/person:"):
                    st.text(question)
                with st.chat_message("assistant", avatar=":material/auto_awesome:"):
                    if not answer:
                        st.text(LLM_UNAVAILABLE)
                        continue
                    st.text(answer)
                    if evidence:
                        with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                            for index, item in enumerate(evidence):
                                label = "Page" if state.document.pages else "Passage"
                                if st.button(f"{label} {item.page} · {item.kind}",
                                             key=f"cite-{turn}-{index}", icon=":material/open_in_new:"):
                                    state.source = item
                    with st.expander(f"Execution trace · {elapsed:g} ms"):
                        embedder = ("Cohere (embed-english-v3.0)" if isinstance(state.get("encoder"), CohereEncoder)
                                    else "BGE Small" if state.index and state.index.vectors is not None
                                    else "BM25 only")
                        cache_note = " · Cached (0 LLM calls)" if elapsed == 0 else ""
                        st.caption(f"Embedder: {embedder}{cache_note}")
                        if rewritten:
                            st.text(f"AI search query: {rewritten}")
                        for step in trace:
                            sources = ", ".join(map(str, step["sources"])) or "No matches"
                            st.text(f"{step['tool']} · {sources} · {step['ms']:g} ms")
                            if step["rankings"]:
                                columns = st.columns(3)
                                for column, (method, items) in zip(columns, step["rankings"].items()):
                                    with column:
                                        st.markdown(f"**{method}**")
                                        if not items:
                                            st.caption("No results")
                                        for item in items:
                                            locator = "Page" if state.document.pages else "Passage"
                                            st.caption(f"{locator} {item.page} · {item.kind}")
                                            st.text(item.text[:130])
            if pending:
                with st.chat_message("user", avatar=":material/person:"):
                    st.text(pending)
                with st.chat_message("assistant", avatar=":material/auto_awesome:"):
                    with st.spinner("Thinking…"):
                        ask(pending)
                st.rerun()

with side:
    with st.container(border=True, key="source_panel"):
        st.subheader("Source preview")
        if state.document is None or state.source is None:
            st.info("Click a citation to open its source page.", icon=":material/description:")
        elif state.document.sample:
            page = state.source.page
            st.caption(f"{state.document.name} · Page {page}")
            st.image(str(SAMPLES / f"{state.document.sample}-{page}.png"), width="stretch")
        elif state.document.previews:
            page = state.source.page
            st.caption(f"{state.document.name} · Page {page}")
            preview = state.document.previews[page - 1]
            # Inline, session-scoped PNG rather than an address in Streamlit's media store.
            st.html(f'<img src="data:image/png;base64,{preview}" alt="PDF page {page}" '
                    'style="display:block;width:100%;height:auto">')
        else:
            st.caption(f"{state.document.name} · Passage {state.source.page}")
            st.text(state.source.text)

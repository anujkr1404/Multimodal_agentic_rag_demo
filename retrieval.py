"""Local document indexing and a bounded, read-only LangGraph workflow."""

import base64
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from time import perf_counter
from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from chunking import chunk_text
from groq_agent import INSUFFICIENT_EVIDENCE
from pdf_ingest import parse_pdf

SAMPLES = Path(__file__).resolve().parent / "samples"
MAX_BYTES = 5_000_000
MAX_CHARACTERS = 100_000
MAX_CHUNKS = 160
STOP = set(
    "a an the is are was were do does did to in on of for by with as and or from "
    "what which when where who how why can could would you me tell show about "
    "document report please give it this says say according list all".split()
)
STRUCTURED = {"chart", "graph", "table", "row", "trend", "compare", "peak"}
VISUAL = {"chart", "graph", "figure", "image", "diagram", "plot", "picture", "illustration"}
PAGE_REFERENCE = re.compile(r"\bpage\s+(\d{1,3})\b", re.IGNORECASE)
FIGURE_REFERENCE = re.compile(r"\b(?:figure|fig\.|chart|diagram)\s+(\d+)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Evidence:
    page: int
    kind: str
    text: str
    section: str | None = None

    @property
    def searchable_text(self) -> str:
        if self.section == "Document title":
            return f"Document title / Candidate name: {self.text}"
        return f"{self.section}: {self.text}" if self.section else self.text


@dataclass(frozen=True)
class Document:
    name: str
    evidence: tuple[Evidence, ...]
    pages: int
    sample: str | None = None
    previews: tuple[str, ...] = ()
    title: str | None = None

    def page_image(self, page: int) -> str | None:
        if not 1 <= page <= self.pages:
            return None
        if self.sample:
            return base64.b64encode((SAMPLES / f"{self.sample}-{page}.png").read_bytes()).decode("ascii")
        return self.previews[page - 1] if page <= len(self.previews) else None


def load_upload(name: str, data: bytes) -> Document:
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Upload a nonempty file up to 5 MB.")
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        # The bundled samples can skip the worker and use their generated assets.
        for pdf in sorted(SAMPLES.glob("*.pdf")):
            if data == pdf.read_bytes():
                manifest = json.loads(pdf.with_suffix(".json").read_text(encoding="utf-8"))
                items = [Evidence(**item) for item in manifest["evidence"]]
                if (title := manifest.get("title")) and not any(item.section == "Document title" for item in items):
                    items.insert(0, Evidence(1, "Text", title, "Document title"))
                return Document(
                    pdf.name, tuple(items),
                    manifest["pages"], pdf.stem, title=title,
                )
        if os.environ.get("DEMO_DISABLE_PDF_UPLOADS") == "1":
            raise ValueError("Personal PDF uploads are temporarily disabled. Try the sample PDF or a .txt file.")
        payload = parse_pdf(data)
        return Document(
            name[:100], tuple(Evidence(**item) for item in payload["evidence"]),
            len(payload["previews"]), previews=tuple(payload["previews"]),
        )
    if suffix != ".txt":
        raise ValueError("Choose a text-based PDF or a UTF-8 text file.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("Save the text file as UTF-8 and try again.") from error
    if len(text) > MAX_CHARACTERS or any(ord(c) < 32 and c not in "\n\r\t" for c in text):
        raise ValueError("Use plain text with at most 100,000 characters.")
    chunks = list(chunk_text(text))
    if not chunks or len(chunks) > MAX_CHUNKS:
        raise ValueError("Use a text file with 1–160 nonempty passages.")
    return Document(name[:100], tuple(Evidence(i, "Text", item) for i, item in enumerate(chunks, 1)), 0)


def tokens(text: str) -> set[str]:
    words = set(re.findall(r"[^\W_]+", text.casefold())) - STOP
    return {
        w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")) else w
        for w in words
    }


def is_skills_overview(question: str) -> bool:
    terms = tokens(question)
    return bool(terms & {"skill", "skills"}) and terms <= {
        "skill", "skills", "technical", "core", "key", "relevant", "professional",
        "candidate", "applicant", "person", "his", "her", "their", "my",
        "listed", "name", "identify", "enumerate", "mentioned", "present",
        "extract", "find", "get", "section", "only", "resume", "cv", "doc", "pdf",
    }


def resume_section(question: str) -> str | None:
    """Identify broad resume requests without treating a specific project query as a list."""
    words = tokens(question)
    categories = {"project": "project", "experience": "experience", "experince": "experience",
                  "skill": "skill"}
    subjects = words & categories.keys()
    modifiers = {"list", "name", "all", "every", "each", "describe", "summarize", "summary",
                 "detail", "work", "professional", "technical", "personal", "academic",
                 "candidate", "resume", "cv", "pdf", "doc", "his", "her", "their", "my",
                 "mentioned", "listed", "present", "include", "including", "provide", "extract"}
    if len(subjects) == 1 and words <= modifiers | categories.keys():
        return categories[next(iter(subjects))]
    return None


def is_summary_question(question: str) -> bool:
    terms = tokens(question)
    if terms <= {"doc", "pdf", "paper", "article", "file", "describe"} and re.search(
        r"\b(?:about|describe)\b", question, re.IGNORECASE,
    ):
        return True
    return bool(terms & {"summary", "summery", "summarize", "summarise", "overview"}) and terms <= {
        "summary", "summery", "summarize", "summarise", "overview", "short", "quick", "brief",
        "file", "pdf", "doc", "paper", "article", "whole", "entire", "provide", "write", "it",
    }


def is_greeting(question: str) -> bool:
    return question.strip().rstrip("!?.").casefold() in {
        "hi", "hello", "hey", "hi there", "hello there", "hey there",
    }


def summary_evidence(document: Document) -> list[Evidence]:
    sections: dict[int, list[Evidence]] = {}
    for item in document.evidence:
        if item.section == "Document title" or re.match(r"(?i)^(references\b|\[\d+\])", item.text):
            continue
        sections.setdefault(item.page, []).append(item)
    if not sections:
        return []
    groups = list(sections.values())
    count = min(6, len(groups))
    positions = [round(i * (len(groups) - 1) / (count - 1)) for i in range(count)] if count > 1 else [0]
    selected = [groups[i][0] for i in positions]
    if len(groups) <= 6:
        for depth in range(1, 6):
            selected.extend(group[depth] for group in groups if len(group) > depth)
            if len(selected) >= 6:
                break
    return selected[:6]


class Run(TypedDict, total=False):
    query: str
    document: Document
    evidence: list[Evidence]
    trace: list[dict]
    structured_first: bool
    index: object
    encoder: object
    agent: object
    plan: list[str]
    rewritten: str
    queries: list[str]
    notice: str
    answer: str
    visual_page: int | None
    direct_answer: bool


def route(state: Run) -> dict:
    changes = {"structured_first": bool(tokens(state["query"]) & STRUCTURED), "trace": [], "evidence": []}
    if is_greeting(state["query"]):
        changes["direct_answer"] = True
        return changes
    document = state["document"]
    started = perf_counter()
    if is_summary_question(state["query"]):
        evidence = summary_evidence(document)
        tool = "Document overview"
        changes["evidence"] = evidence
        changes["direct_answer"] = True
        changes["trace"] = [{
            "tool": tool, "sources": list(dict.fromkeys(item.page for item in evidence)),
            "ms": round((perf_counter() - started) * 1000, 2), "rankings": {},
        }]
        return changes
    if state.get("agent"):
        try:
            planned = state["agent"].plan(
                state["query"], any(item.kind != "Text" for item in state["document"].evidence),
            )
            if len(planned) == 3:
                query, queries, plan = planned
            else:
                query, plan = planned
                queries = [query]
            if is_skills_overview(state["query"]) and "text" not in plan:
                plan = ["text", *plan]
            changes.update(rewritten=query, queries=queries, plan=plan)
        except ConnectionError as error:
            changes["notice"] = str(error)
    return changes


def retrieve(state: Run, structured: bool) -> dict:
    started = perf_counter()
    terms = tokens(state.get("rewritten", state["query"]))
    requested_terms = terms | tokens(state["query"])
    query = terms - STRUCTURED
    requested = set()
    if requested_terms & {"table", "row"}:
        requested.add("Table")
    if requested_terms & {"chart", "graph", "trend", "peak"}:
        requested.add("Chart")
    minimum = 2 if len(query) >= 3 else 1
    passages = state["document"].evidence
    eligible = []
    for index, item in enumerate(passages):
        if (item.kind != "Text") != structured:
            continue
        if structured and requested and item.kind not in requested:
            continue
        eligible.append(index)
    query_texts = list(dict.fromkeys([state["query"], *(state.get("queries") or
                                      [state.get("rewritten", state["query"])] )]))[:4]
    query_specs = []
    for text in query_texts:
        q_tokens = tokens(text) - STRUCTURED
        q_min = 2 if len(q_tokens) >= 3 else 1
        query_specs.append((q_tokens, text, q_min))
    trace = {}
    if search_index := state.get("index"):
        encoder = state.get("encoder")
        keyword, semantic, fused = search_index.search_multi(
            query_specs, eligible, encoder,
        )
        if not structured and any(passages[i].section == "Document title" for i in fused):
            opener = next(
                (i for i in eligible if passages[i].page == 1 and passages[i].section is None),
                None,
            )
            if opener is not None and opener not in fused:
                fused = [*fused, opener]
        if len(fused) > 1 and encoder is not None and hasattr(encoder, "rerank"):
            candidates = fused[:15]
            if reranked := encoder.rerank(state["query"], [passages[i].searchable_text for i in candidates], top_n=5):
                fused = [candidates[j] for j in reranked]
        trace = {name: [passages[i] for i in ranking[:3]] for name, ranking in
                 (("Keyword", keyword), ("Semantic", semantic), ("Hybrid", fused))}
        ranked = [(0, passages[i]) for i in fused]
    else:
        ranked = [(len(query & tokens(passages[i].searchable_text)), passages[i]) for i in eligible]
        ranked = sorted((pair for pair in ranked if pair[0] >= minimum), key=lambda pair: -pair[0])
    if len(requested) == 2 and structured:
        matches = []
        for kind in ("Table", "Chart"):
            match = next((item for _, item in ranked if item.kind == kind), None)
            if match:
                matches.append(match)
    else:
        matches = [item for score, item in ranked if score == ranked[0][0]][:5] if ranked else []
        if not structured and any(item.section == "Document title" for item in matches):
            opener = next(
                (item for item in passages if item.page == 1 and item.kind == "Text" and item.section is None),
                None,
            )
            if opener is not None and opener not in matches and len(matches) < 5:
                matches.append(opener)
    return {
        "evidence": state["evidence"] + matches,
        "trace": state["trace"] + [{
            "tool": "Structured evidence" if structured else "Text retrieval",
            "sources": list(dict.fromkeys(item.page for item in matches)),
            "ms": round((perf_counter() - started) * 1000, 2),
            "rankings": trace,
        }],
    }


def text_tool(state: Run) -> dict:
    return retrieve(state, structured=False)


def structured_tool(state: Run) -> dict:
    return retrieve(state, structured=True)


def next_tool(state: Run) -> str:
    if state.get("direct_answer"):
        return "answer"
    ran = len(state["trace"])
    if plan := state.get("plan"):
        return plan[ran] if ran < len(plan) else "answer"
    initial = "structured" if state["structured_first"] else "text"
    if not ran:
        return initial
    if ran == 1 and not state["evidence"]:
        return "text" if initial == "structured" else "structured"
    return "answer"


def synthesize(state: Run) -> dict:
    if not state.get("agent") or state.get("notice"):
        return {}
    evidence = state["evidence"]
    trace = state["trace"]
    question = state["query"]
    if section := resume_section(question):
        # Ranking alone cannot guarantee coverage for "all projects" or work history.
        section_items = [item for item in state["document"].evidence
                         if section in tokens(item.section or "")]
        candidates = list(dict.fromkeys(section_items or list(state["document"].evidence)))
        selected = []
        characters = 0
        for item in candidates:
            if len(selected) >= 24 or characters + len(item.text) > 19_200:
                break
            selected.append(item)
            characters += len(item.text)
        evidence = selected
        incomplete = len(selected) < len(candidates)
        scope = {"project": "projects only", "experience": "employment history only (roles, employers, stated dates and duties)",
                 "skill": "skills only"}[section]
        question += (f"\nList every explicitly stated item relevant to {scope}, removing overlap duplicates. "
                     "Exclude unrelated sections even when they occur in the same excerpt. "
                     "Keep project work separate from employment and do not infer dates or years of experience.")
        if incomplete:
            question += " Context is partial: explicitly say this is a partial list, not a complete document inventory."
        trace = trace + [{"tool": "Resume section coverage" + (" (partial)" if incomplete else ""),
                          "sources": list(dict.fromkeys(item.page for item in evidence)),
                          "ms": 0, "rankings": {}}]
    greeting = is_greeting(question)
    if is_summary_question(question):
        question = "Summarize the main subject and findings in the supplied document excerpts. Cite the supporting evidence."
    elif is_skills_overview(question):
        question = "List the skills explicitly stated in the supplied document excerpts. Cite the supporting evidence."
    image = None
    if not greeting and (page := select_visual_page(state)):
        if preview := state["document"].page_image(page):
            image = f"data:image/png;base64,{preview}"
            evidence = evidence + [Evidence(page, "Image", f"Attached PDF page {page} image.")]
            trace = trace + [{"tool": "PDF page image", "sources": [page], "ms": 0, "rankings": {}}]
    if not greeting and not evidence and not image:
        title = next((item for item in state["document"].evidence if item.section == "Document title"), None)
        overview = summary_evidence(state["document"])
        evidence = ([title] if title else []) + overview[:5]
        if not evidence:
            return {"answer": INSUFFICIENT_EVIDENCE, "evidence": [], "trace": trace}
    try:
        if greeting:
            answer, sources = state["agent"].answer(question, [], greeting=True)
        elif image:
            answer, sources = state["agent"].answer(question, evidence, image=image)
        else:
            answer, sources = state["agent"].answer(question, evidence)
    except ConnectionError as error:
        return {"notice": str(error)}
    if not answer:
        return {"notice": "The model found insufficient evidence to synthesize an answer."}
    return {"answer": answer, "evidence": [evidence[i - 1] for i in sources], "trace": trace}


def select_visual_page(state: Run) -> int | None:
    document = state["document"]
    if not document.pages:
        return None
    if state.get("visual_page"):
        return state["visual_page"]
    question = state["query"]
    if reference := PAGE_REFERENCE.search(question):
        return int(reference[1])
    if not tokens(question) & VISUAL:
        return None
    if figure := FIGURE_REFERENCE.search(question):
        for item in document.evidence:
            caption = FIGURE_REFERENCE.match(item.text) if item.kind == "Chart" else None
            if caption and caption[1] == figure[1]:
                return item.page
    for item in state["evidence"]:
        if item.kind == "Chart":
            return item.page
    if document.pages == 1:
        return 1
    return None


def build_graph():
    graph = StateGraph(Run)
    graph.add_node("route", route)
    graph.add_node("text", text_tool)
    graph.add_node("structured", structured_tool)
    graph.add_node("answer", synthesize)
    graph.add_edge(START, "route")
    for node in ("route", "text", "structured"):
        graph.add_conditional_edges(node, next_tool, ["text", "structured", "answer"])
    graph.add_edge("answer", END)
    return graph.compile()

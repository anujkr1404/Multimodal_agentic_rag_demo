import os

import pymupdf
import pytest
import streamlit
from streamlit.testing.v1 import AppTest

import pdf_ingest
from groq_agent import GroqAgent
from pdf_ingest import parse_pdf


@pytest.fixture(autouse=True)
def local_credentials_disabled(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(streamlit, "secrets", {})


def make_pdf(*pages):
    with pymupdf.open() as document:
        for text in pages:
            page = document.new_page()
            if text:
                page.insert_text((50, 90), text)
        return document.tobytes()


def mock_ai(monkeypatch, answer):
    monkeypatch.setenv("GROQ_API_KEY", "local-test-key")
    monkeypatch.setattr(GroqAgent, "plan", lambda _, question, __: (question, ["text"]))
    monkeypatch.setattr(GroqAgent, "answer", lambda _, question, evidence: (answer, [1]))


@pytest.fixture
def real_worker():
    try:
        parse_pdf(make_pdf("Confinement smoke test."))
    except ValueError as error:
        if "isolation could not start" in str(error) and not os.getenv("REQUIRE_PDF_SANDBOX"):
            pytest.skip("The test runner's outer sandbox disallows nested confinement.")
        raise


def test_personal_pdf_search_and_citation(real_worker, monkeypatch):
    monkeypatch.setenv("DEMO_DISABLE_BGE", "1")
    mock_ai(monkeypatch, "The budget is twelve dollars.")
    app = AppTest.from_file("app.py", default_timeout=20).run()
    data = make_pdf("Delivery starts Monday.", "The Juniper contract budget is twelve dollars.")
    app.file_uploader[0].set_value(("my-document.pdf", data, "application/pdf")).run()
    assert not app.exception
    assert app.session_state.document.pages == 2
    app.chat_input[0].set_value("What is the Juniper contract budget?").run()
    assert not app.exception
    results = app.session_state.history[-1][1]
    assert [item.page for item in results] == [2]
    next(button for button in app.button if button.label == "Page 2 · Text").click().run()
    assert app.session_state.source.page == 2
    assert any("data:image/png;base64," in item.proto.body for item in app.get("html"))
    next(button for button in app.button if button.label == "Clear Chat & Files").click().run()
    assert app.session_state.document is None
    assert all("data:image/png;base64," not in item.proto.body for item in app.get("html"))


def test_rejects_page_overflow_and_blank_scans(real_worker):
    with pytest.raises(ValueError, match="1–20 pages"):
        parse_pdf(make_pdf(*["A page"] * 21))
    with pytest.raises(ValueError, match="no extractable text"):
        parse_pdf(make_pdf(""))


@pytest.mark.parametrize("question", [
    "name all skill in this",
    "list all skills in this",
    "name of all skill from this",
    "list all skills from this",
])
def test_resume_skills_query_returns_section_body(real_worker, monkeypatch, question):
    monkeypatch.setenv("DEMO_DISABLE_BGE", "1")
    monkeypatch.setenv("GROQ_API_KEY", "local-test-key")
    monkeypatch.setattr(GroqAgent, "plan", lambda _, q, __: (q, ["text"]))

    def answer(_, prompt, evidence):
        texts = [item.text for item in evidence]
        assert "Languages: Python, SQL." in texts and "Tools: LangGraph, Docker." in texts
        return "Python, SQL, LangGraph, and Docker.", [
            i for i, item in enumerate(evidence, 1)
            if item.text in ("Languages: Python, SQL.", "Tools: LangGraph, Docker.")
        ]

    monkeypatch.setattr(GroqAgent, "answer", answer)
    with pymupdf.open() as resume:
        page = resume.new_page()
        page.insert_text((50, 80), "TECHNICAL SKILLS", fontsize=15)
        page.insert_text((50, 135), "Languages: Python, SQL.")
        page.insert_text((50, 170), "Tools: LangGraph, Docker.")
        page.insert_text((50, 220), "EXPERIENCE", fontsize=15)
        page.insert_text((50, 270), "Built analytics dashboards.")
        resume.new_page().insert_text((50, 80), "AWARDS & ACTIVITIES")
        data = resume.tobytes()
    app = AppTest.from_file("app.py", default_timeout=20).run()
    app.file_uploader[0].set_value(("resume.pdf", data, "application/pdf")).run()
    app.chat_input[0].set_value(question).run()
    assert not app.exception
    evidence = app.session_state.history[-1][1]
    assert [item.text for item in evidence] == ["Languages: Python, SQL.", "Tools: LangGraph, Docker."]
    assert all(item.page == 1 for item in evidence)
    assert any(element.value == "Python, SQL, LangGraph, and Docker." for element in app.text)


def test_many_short_pdf_blocks_fit_the_passage_budget(real_worker):
    with pymupdf.open() as paper:
        for number in range(12):
            page = paper.new_page()
            for row in range(15):
                page.insert_text((45, 45 + row * 35),
                                 f"Page {number + 1} line {row + 1} includes a research observation and supporting evidence.")
        data = paper.tobytes()
    result = parse_pdf(data)
    assert len(result["previews"]) == 12
    assert len(result["evidence"]) < 160
    assert any("Page 12 line 15" in item["text"] for item in result["evidence"])
    first, second = result["evidence"][:2]
    assert first["page"] == second["page"] == 1
    assert len(first["text"]) <= 800
    assert first["text"][-200:] == second["text"][:200]


def test_document_name_question_cites_printed_title(real_worker, monkeypatch):
    monkeypatch.setenv("DEMO_DISABLE_BGE", "1")
    monkeypatch.setenv("GROQ_API_KEY", "local-test-key")
    monkeypatch.setattr(GroqAgent, "plan", lambda _, q, __: (q, ["text"]))
    monkeypatch.setattr(GroqAgent, "answer", lambda _, question, evidence: (
        "A Study of River Currents",
        [i for i, item in enumerate(evidence, 1) if "A Study of River Currents" in item.text],
    ))
    with pymupdf.open() as paper:
        page = paper.new_page()
        page.insert_text((60, 90), "A Study of River Currents", fontsize=20)
        page.insert_text((30, 210), "Archive identifier", fontsize=26, rotate=90)
        page.insert_text((60, 135), "We compare seasonal currents.")
        paper.new_page().insert_text((60, 90), "The name field is a document attribute.")
        data = paper.tobytes()
    app = AppTest.from_file("app.py", default_timeout=20).run()
    app.file_uploader[0].set_value(("renamed.pdf", data, "application/pdf")).run()
    app.chat_input[0].set_value("name of the document?").run()
    assert not app.exception
    turn = app.session_state.history[-1]
    assert turn[4] == "A Study of River Currents"
    assert 1 in [item.page for item in turn[1]]
    assert turn[2][0]["tool"] == "Text retrieval"


def test_worker_wall_timeout(monkeypatch, tmp_path):
    stalled = tmp_path / "stalled.py"
    stalled.write_text("import time\ntime.sleep(5)\n")
    monkeypatch.setattr(pdf_ingest, "WORKER", stalled)
    monkeypatch.setattr(pdf_ingest, "WALL_TIMEOUT_SECONDS", 0.15)
    with pytest.raises(ValueError, match="took too long"):
        parse_pdf(b"%PDF-placeholder")


def test_worker_memory_watchdog(monkeypatch, tmp_path):
    allocated = tmp_path / "allocated.py"
    allocated.write_text("import time\nbuffer = bytearray(80 * 1024**2)\ntime.sleep(5)\n")
    monkeypatch.setattr(pdf_ingest, "WORKER", allocated)
    monkeypatch.setattr(pdf_ingest, "MEMORY_LIMIT", 48 * 1024**2)
    with pytest.raises(ValueError, match="memory limit"):
        parse_pdf(b"%PDF-placeholder")

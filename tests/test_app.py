from time import monotonic

import pytest
import streamlit
from streamlit.testing.v1 import AppTest

from groq_agent import GroqAgent, GroqUnavailable, INSUFFICIENT_EVIDENCE
from retrieval import SAMPLES


def button(app, label):
    return next(widget for widget in app.button if widget.label == label)


def new_app():
    return AppTest.from_file("app.py", default_timeout=20).run()


@pytest.fixture(autouse=True)
def offline_app(monkeypatch):
    monkeypatch.setenv("DEMO_DISABLE_BGE", "1")
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    monkeypatch.setattr(streamlit, "secrets", {})


def test_recruiter_walkthrough_and_reset(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "local-test-key")
    monkeypatch.setattr(GroqAgent, "plan", lambda _, question, __: (question, [
        "structured" if "chart" in question else "text",
    ]))
    monkeypatch.setattr(GroqAgent, "answer", lambda _, question, evidence, **kwargs: (
        ("No offshore wind turbines are mentioned in this document.", [])
        if "offshore wind" in question
        else ("The table and chart both say 24 MWh.", [1, 2])
    ))
    app = new_app()
    sample = SAMPLES / "harbor-energy.pdf"
    app.file_uploader[0].set_value((sample.name, sample.read_bytes(), "application/pdf")).run()
    assert not app.exception
    assert not app.toggle
    button(app, "Compare South Pier shore power in the table with the June chart peak.").click().run()
    assert not app.exception
    button(app, "Page 2 · Table").click().run()
    assert app.session_state.source.page == 2
    assert app.get("imgs")
    button(app, "Page 3 · Chart").click().run()
    assert app.session_state.source.page == 3
    button(app, "Who owns the harbor's offshore wind turbines?").click().run()
    assert not app.session_state.history[-1][1]
    assert app.session_state.history[-1][4] == "No offshore wind turbines are mentioned in this document."
    old_session = app.session_state.session_id
    button(app, "Clear Chat & Files").click().run()
    assert not app.exception
    assert app.session_state.session_id != old_session
    assert app.session_state.document is None
    assert app.session_state.source is None
    assert not app.session_state.history


def test_pdf_page_selection_sends_image_and_cites_the_page(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "local-test-key")
    monkeypatch.setattr(GroqAgent, "plan", lambda _, question, __: (question, ["text"]))

    def answer(_, question, evidence, image=None):
        assert image.startswith("data:image/png;base64,")
        assert evidence[-1].kind == "Image" and evidence[-1].page == 3
        return "The last bar is the tallest.", [len(evidence)]

    monkeypatch.setattr(GroqAgent, "answer", answer)
    app = new_app()
    sample = SAMPLES / "harbor-energy.pdf"
    app.file_uploader[0].set_value((sample.name, sample.read_bytes(), "application/pdf")).run()
    app.selectbox[0].set_value(3).run()
    app.chat_input[0].set_value("Which bar is tallest?").run()
    assert not app.exception
    assert app.session_state.history[-1][4] == "The last bar is the tallest."
    button(app, "Page 3 · Image").click().run()
    assert app.session_state.source.page == 3


def test_text_upload_isolation_and_expiry():
    first = new_app()
    second = new_app()
    first.file_uploader[0].set_value(("first.txt", b"Seahorse inventory: seven units.", "text/plain")).run()
    second.file_uploader[0].set_value(("second.txt", b"Harbor inventory: two units.", "text/plain")).run()
    first.chat_input[0].set_value("Seahorse").run()
    second.chat_input[0].set_value("Seahorse").run()
    assert first.session_state.history[-1][1]
    assert not second.session_state.history[-1][1]
    assert any(item.value == "llm limit crossed or not reachable" for item in first.text)
    assert not any(item.label.startswith("Passage ") for item in first.button)
    first.session_state.deadline = monotonic() - 1
    first.run()
    assert not first.exception
    assert first.session_state.document is None
    assert second.session_state.document is not None


def test_ai_answer_and_groq_quota_fallback(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "local-test-key")
    monkeypatch.setattr(GroqAgent, "plan", lambda *_: ("battery maintenance", ["text"]))
    monkeypatch.setattr(GroqAgent, "answer", lambda *_: ("Maintenance is reviewed every Friday.", [1]))
    app = new_app()
    sample = SAMPLES / "harbor-energy.pdf"
    app.file_uploader[0].set_value((sample.name, sample.read_bytes(), "application/pdf")).run()
    app.chat_input[0].set_value("When is battery maintenance reviewed?").run()
    assert not app.exception
    turn = app.session_state.history[-1]
    assert turn[4] == "Maintenance is reviewed every Friday."
    assert turn[6] == "battery maintenance"
    assert set(turn[2][0]["rankings"]) == {"Keyword", "Semantic", "Hybrid"}

    def quota(*_):
        raise GroqUnavailable("Quota reached")

    monkeypatch.setattr(GroqAgent, "plan", quota)
    app.chat_input[0].set_value("Who reviews battery maintenance?").run()
    turn = app.session_state.history[-1]
    assert turn[1] and turn[4] is None and turn[5] == "Quota reached"
    assert any(item.value == "llm limit crossed or not reachable" for item in app.text)


def test_provider_exception_after_reload_shows_unavailable_status(monkeypatch):
    class ReloadedProviderError(ConnectionError):
        pass

    def unavailable(*args, **kwargs):
        raise ReloadedProviderError("Groq is unavailable.")

    monkeypatch.setenv("GROQ_API_KEY", "local-test-key")
    monkeypatch.setattr(GroqAgent, "plan", lambda *_: ("battery maintenance", ["text"]))
    monkeypatch.setattr(GroqAgent, "answer", unavailable)
    app = new_app()
    app.file_uploader[0].set_value(("test.txt", b"Battery maintenance occurs on Friday.", "text/plain")).run()
    app.chat_input[0].set_value("When is battery maintenance?").run()
    assert not app.exception
    assert any(item.value == "llm limit crossed or not reachable" for item in app.text)


def test_summary_and_title_shorthand_use_document_evidence(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "local-test-key")

    def plan(_, question, __):
        if "summery" in question:
            pytest.fail("Document overview requests should not need a planning API call")
        return question, ["text"]

    def answer(_, question, evidence):
        if question.startswith("Summarize"):
            assert {item.page for item in evidence} == {1, 2, 3}
            return "The report describes the harbor's electrification pilot.", [1]
        assert any(item.text == "Harbor Energy Review" for item in evidence)
        return "Harbor Energy Review", [next(i for i, item in enumerate(evidence, 1) if item.text == "Harbor Energy Review")]

    monkeypatch.setattr(GroqAgent, "plan", plan)
    monkeypatch.setattr(GroqAgent, "answer", answer)
    app = new_app()
    sample = SAMPLES / "harbor-energy.pdf"
    app.file_uploader[0].set_value((sample.name, sample.read_bytes(), "application/pdf")).run()
    app.chat_input[0].set_value("give me summery of this?").run()
    assert app.session_state.history[-1][4] == "The report describes the harbor's electrification pilot."
    app.chat_input[0].set_value("name of this doc?").run()
    assert not app.exception
    assert app.session_state.history[-1][4] == "Harbor Energy Review"


def test_greeting_and_about_document_use_one_llm_call(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "local-test-key")
    monkeypatch.setattr(GroqAgent, "plan", lambda *_: pytest.fail("Unexpected planning call"))

    def answer(_, question, evidence, *, greeting=False):
        if greeting:
            assert question == "hi" and not evidence
            return "Hello! Ask me about your document.", []
        assert question.startswith("Summarize the main subject")
        assert {item.page for item in evidence} == {1, 2, 3}
        return "It describes shore power usage at the harbor.", [1]

    monkeypatch.setattr(GroqAgent, "answer", answer)
    app = new_app()
    sample = SAMPLES / "harbor-energy.pdf"
    app.file_uploader[0].set_value((sample.name, sample.read_bytes(), "application/pdf")).run()
    app.chat_input[0].set_value("hi").run()
    assert app.session_state.history[-1][4] == "Hello! Ask me about your document."
    app.chat_input[0].set_value("tell me about this doc?").run()
    assert not app.exception
    assert app.session_state.history[-1][4] == "It describes shore power usage at the harbor."


def test_cohere_failure_falls_back_to_existing_retrieval(monkeypatch):
    monkeypatch.setenv("COHERE_API_KEY", "cohere-test-key")
    monkeypatch.setenv("GROQ_API_KEY", "local-test-key")
    monkeypatch.setattr("hybrid.CohereEncoder.documents", lambda *_: (_ for _ in ()).throw(ConnectionError("down")))
    monkeypatch.setattr(GroqAgent, "plan", lambda _, q, __: (q, ["text"]))
    monkeypatch.setattr(GroqAgent, "answer", lambda *_: ("Seahorse inventory is seven units.", [1]))
    app = new_app()
    app.file_uploader[0].set_value(("notes.txt", b"Seahorse inventory: seven units.", "text/plain")).run()
    assert not app.exception
    app.chat_input[0].set_value("Seahorse").run()
    assert not app.exception
    assert app.session_state.history[-1][4] == "Seahorse inventory is seven units."


def test_session_query_cache_reuses_successful_answer_and_resets_on_new_upload(monkeypatch):
    calls = []

    def plan(_, q, __):
        calls.append(("plan", q))
        return q, ["text"]

    def answer(_, q, evidence):
        calls.append(("answer", q))
        return "Seahorse inventory is seven units.", [1]

    monkeypatch.setenv("GROQ_API_KEY", "local-test-key")
    monkeypatch.setattr(GroqAgent, "plan", plan)
    monkeypatch.setattr(GroqAgent, "answer", answer)
    app = new_app()
    app.file_uploader[0].set_value(("notes.txt", b"Seahorse inventory: seven units.", "text/plain")).run()
    app.chat_input[0].set_value("Seahorse").run()
    assert len(calls) == 2
    app.chat_input[0].set_value("  seahorse ").run()
    assert len(calls) == 2
    assert app.session_state.history[-1][3] == 0.0
    assert app.session_state.history[-1][4] == "Seahorse inventory is seven units."

    app.file_uploader[0].set_value(("notes2.txt", b"Seahorse inventory: nine units.", "text/plain")).run()
    app.chat_input[0].set_value("Seahorse").run()
    assert len(calls) == 4

import io
import json
from urllib.error import HTTPError

import numpy as np
import pytest

import groq_agent
from groq_agent import GroqAgent, GroqUnavailable, RequestBudget
from hybrid import HybridIndex
from retrieval import Evidence, tokens


def test_hybrid_preserves_exact_and_semantic_matches():
    class Encoder:
        def documents(self, passages):
            return np.asarray([[0.7, 0.7], [1.0, 0.0], [0.0, 1.0]])

        def query(self, text):
            assert text == "harbor electricity"
            return np.asarray([1.0, 0.0])

    passages = (
        Evidence(1, "Text", "Harbor electricity"),
        Evidence(2, "Text", "Shore power"),
        Evidence(3, "Text", "Forecast"),
    )
    encoder = Encoder()
    index = HybridIndex.build(passages, tokens, encoder)
    keyword, semantic, hybrid = index.search(tokens("harbor electricity"), "harbor electricity", [0, 1, 2], encoder, 1)
    assert keyword == [0]
    assert semantic == [1, 0]
    assert hybrid == [0, 1]


def test_http_429_stops_further_calls(monkeypatch):
    requests = []

    def reject(request, timeout):
        requests.append(request)
        raise HTTPError(request.full_url, 429, "quota", {}, io.BytesIO())

    monkeypatch.setattr(groq_agent, "urlopen", reject)
    agent = GroqAgent("local-test-key", RequestBudget())
    with pytest.raises(GroqUnavailable, match="quota reached"):
        agent.plan("harbor electricity", False)
    with pytest.raises(GroqUnavailable, match="quota is busy"):
        agent.plan("harbor electricity", False)
    assert len(requests) == 1


def test_rejects_generated_citation_outside_evidence(monkeypatch):
    monkeypatch.setattr(GroqAgent, "complete", lambda *_, **__: {"answer": "Tuesday", "sources": [4]})
    agent = GroqAgent("local-test-key", RequestBudget())
    with pytest.raises(GroqUnavailable, match="invalid citation"):
        agent.answer("When?", [Evidence(1, "Text", "Monday")])


def test_groq_receives_every_selected_chunk_without_truncation(monkeypatch):
    agent = GroqAgent("local-test-key", RequestBudget())
    selected = [Evidence(1, "Text", "a" * 799 + "X"), Evidence(2, "Text", "b" * 799 + "Y")]

    def complete(_, payload, image=None, *, fields):
        assert payload["evidence"] == [
            {"id": 1, "text": selected[0].text}, {"id": 2, "text": selected[1].text},
        ]
        return {"answer": "Both sources support the answer.", "sources": [1, 2]}

    monkeypatch.setattr(agent, "complete", complete)
    assert agent.answer("What do the sources say?", selected)[1] == [1, 2]


def test_multimodal_request_sends_qwen_text_and_image(monkeypatch):
    image = "data:image/png;base64,synthetic-test"

    def respond(request, timeout):
        payload = json.loads(request.data)
        assert payload["model"] == "qwen/qwen3.8-27b"
        content = payload["messages"][1]["content"]
        assert json.loads(content[0]["text"])["question"] == "What color is the bar?"
        assert content[1] == {"type": "image_url", "image_url": {"url": image}}
        answer = json.dumps({"answer": "Green.", "sources": [1]})
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": answer}}]}).encode())

    monkeypatch.setattr(groq_agent, "urlopen", respond)
    agent = GroqAgent("local-test-key", RequestBudget())
    assert agent.answer("What color is the bar?", [Evidence(3, "Image", "PDF page 3")], image) == ("Green.", [1])


def test_semantic_search_runs_even_when_keyword_set_is_empty():
    class Encoder:
        def documents(self, passages):
            return np.asarray([[0.9, 0.0], [0.1, 0.9]])

        def query(self, text):
            return np.asarray([1.0, 0.0])

    passages = (Evidence(1, "Chart", "Figure 1: Monthly output"), Evidence(2, "Chart", "Figure 2: Costs"))
    encoder = Encoder()
    index = HybridIndex.build(passages, tokens, encoder)
    keyword, semantic, hybrid = index.search(set(), "Compare the chart and table", [0, 1], encoder, 1)
    assert keyword == []
    assert semantic == [0]
    assert hybrid == [0]

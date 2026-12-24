import io
import json
from urllib.error import HTTPError

import numpy as np
import pytest

import groq_agent
from groq_agent import GroqAgent, GroqUnavailable, RequestBudget
import hybrid
from hybrid import CohereEncoder, HybridIndex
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

    def complete(_, payload, image=None, *, fields, max_tokens):
        assert max_tokens == 650
        assert payload["evidence"] == [
            {"id": 1, "text": selected[0].text, "page": 1, "section": None, "kind": "Text"},
            {"id": 2, "text": selected[1].text, "page": 2, "section": None, "kind": "Text"},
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
    keyword, semantic, hybrid_ranking = index.search(set(), "Compare the chart and table", [0, 1], encoder, 1)
    assert keyword == []
    assert semantic == [0]
    assert hybrid_ranking == [0]


def test_cohere_encoder_embeds_and_falls_back_on_error(monkeypatch):
    calls = []

    def respond(request, timeout):
        body = json.loads(request.data)
        calls.append(body["input_type"])
        vectors = [[3.0, 4.0], [0.0, 5.0]] if body["input_type"] == "search_document" else [[3.0, 4.0]]
        return io.BytesIO(json.dumps({"embeddings": {"float": vectors}}).encode())

    monkeypatch.setattr(hybrid, "urlopen", respond)
    encoder = CohereEncoder("cohere-test-key")
    passages = (Evidence(1, "Text", "Alpha"), Evidence(2, "Text", "Beta"))
    index = HybridIndex.build(passages, tokens, encoder)
    assert calls == ["search_document"]
    assert np.allclose(index.vectors[0], [0.6, 0.8])
    kw, sem, fused = index.search(tokens("Alpha"), "Alpha", [0, 1], encoder, 1)
    assert calls == ["search_document", "search_query"]
    assert kw == [0] and sem == [0, 1] and fused == [0, 1]

    def fail(request, timeout):
        raise HTTPError(request.full_url, 429, "limit", {}, io.BytesIO())

    monkeypatch.setattr(hybrid, "urlopen", fail)
    # Query-time failure falls back to keyword results without raising.
    kw, sem, fused = index.search(tokens("Alpha"), "Alpha", [0, 1], encoder, 1)
    assert kw == [0] and sem == [] and fused == [0]
    with pytest.raises(ConnectionError):
        encoder.documents(["Alpha"])


def test_nvidia_provider_sends_nemotron_lightning_and_parses_fenced_json(monkeypatch):
    def respond(request, timeout):
        assert request.full_url == "https://integrate.api.nvidia.com/v1/chat/completions"
        payload = json.loads(request.data)
        assert payload["model"] == "nvidia/nemotron-3.5-lightning-30b-a3b"
        assert payload["reasoning_effort"] == "none"
        assert payload["response_format"] == {"type": "json_object"}
        assert payload["stream"] is False
        assert payload["max_tokens"] == 650
        fenced = '```json\n{"answer": "Twelve dollars.", "sources": [1]}\n```'
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": fenced}}]}).encode())

    monkeypatch.setattr(groq_agent, "urlopen", respond)
    agent = GroqAgent("nvidia-test-key", RequestBudget(), provider="nvidia")
    assert agent.answer("What is the budget?", [Evidence(1, "Text", "Budget is $12.")]) == ("Twelve dollars.", [1])


def test_multi_query_plan_and_search_multi_fusion(monkeypatch):
    monkeypatch.setattr(GroqAgent, "complete", lambda *_, **__: {
        "query": "educational qualification",
        "queries": ["educational qualification", "education degree university"],
        "tools": ["text"],
    })
    agent = GroqAgent("nvidia-test-key", RequestBudget(), provider="nvidia")
    query, queries, tools = agent.plan("educational qualification?", False)
    assert query == "educational qualification"
    assert queries == ["educational qualification", "education degree university"]
    assert tools == ["text"]

    class MultiEncoder:
        def documents(self, passages):
            return np.asarray([[1.0, 0.0], [0.0, 1.0]])

        def queries(self, texts):
            assert texts == ["educational qualification", "education degree university"]
            return np.asarray([[0.0, 0.1], [1.0, 0.0]])

    passages = (
        Evidence(1, "Text", "B.Tech in Computer Science, XYZ University", "Education"),
        Evidence(1, "Text", "Python, SQL, Docker", "Skills"),
    )
    enc = MultiEncoder()
    index = HybridIndex.build(passages, tokens, enc)
    kw, sem, fused = index.search_multi(
        [(tokens(q), q, 1) for q in queries],
        [0, 1],
        enc,
    )
    assert 0 in kw and 0 in sem and fused[0] == 0


def test_cohere_rerank_reorders_and_falls_back_on_error(monkeypatch):
    def respond(request, timeout):
        assert request.full_url == "https://api.cohere.com/v2/rerank"
        body = json.loads(request.data)
        assert body["model"] == "rerank-v3.5"
        assert body["documents"] == ["Attention Is All You Need", "Ashish Vaswani, Noam Shazeer"]
        return io.BytesIO(json.dumps({"results": [{"index": 1}, {"index": 0}]}).encode())

    monkeypatch.setattr(hybrid, "urlopen", respond)
    encoder = CohereEncoder("cohere-test-key")
    assert encoder.rerank("all names of the author?", ["Attention Is All You Need", "Ashish Vaswani, Noam Shazeer"]) == [1, 0]

    def fail(request, timeout):
        raise HTTPError(request.full_url, 500, "err", {}, io.BytesIO())

    monkeypatch.setattr(hybrid, "urlopen", fail)
    assert encoder.rerank("all names of the author?", ["A", "B"]) is None

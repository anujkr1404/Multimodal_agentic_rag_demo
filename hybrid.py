"""Per-document BM25 and BGE indexes. Only the encoder is shared."""

from dataclasses import dataclass
import json
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from fastembed import TextEmbedding
import numpy as np
from rank_bm25 import BM25Plus

MODEL = "BAAI/bge-small-en-v1.5"
COHERE_MODEL = "embed-english-v3.0"
COHERE_RERANK_MODEL = "rerank-v3.5"
RANK_WINDOW = 15
MIN_SEMANTIC_SIMILARITY = 0.56


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vectors / norms


class CohereEncoder:
    min_similarity = 0.20

    def __init__(self, api_key: str):
        self.api_key = api_key

    def _embed(self, texts: list[str], input_type: str) -> np.ndarray:
        vectors = []
        for start in range(0, len(texts), 96):
            body = json.dumps({
                "model": COHERE_MODEL,
                "texts": texts[start:start + 96],
                "input_type": input_type,
                "embedding_types": ["float"],
            }).encode()
            request = Request(
                "https://api.cohere.com/v2/embed",
                data=body,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "AgenticRagDemo/1.0",
                },
            )
            try:
                with urlopen(request, timeout=15) as response:
                    payload = json.loads(response.read(4_194_304))
                batch = payload["embeddings"]["float"]
            except (HTTPError, URLError, OSError, ValueError, KeyError, TypeError) as error:
                raise ConnectionError("Cohere embedder unavailable.") from error
            vectors.extend(batch)
        return _normalize(np.asarray(vectors, dtype=np.float32))

    def documents(self, texts):
        return self._embed(list(texts), "search_document")

    def query(self, text):
        return self._embed([text], "search_query")[0]

    def queries(self, texts):
        return self._embed(list(texts), "search_query")

    def rerank(self, query_text: str, documents: list[str], top_n: int = 5) -> list[int] | None:
        if not documents:
            return []
        body = json.dumps({
            "model": COHERE_RERANK_MODEL,
            "query": query_text,
            "documents": documents,
            "top_n": min(top_n, len(documents)),
        }).encode()
        request = Request(
            "https://api.cohere.com/v2/rerank",
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "User-Agent": "AgenticRagDemo/1.0",
            },
        )
        try:
            with urlopen(request, timeout=15) as response:
                payload = json.loads(response.read(1_048_576))
            indices = [item["index"] for item in payload["results"]]
            if all(isinstance(i, int) and 0 <= i < len(documents) for i in indices):
                return indices
        except (HTTPError, URLError, OSError, ValueError, KeyError, TypeError):
            pass
        return None


class Encoder:
    def __init__(self):
        self.model = TextEmbedding(MODEL, threads=1)
        self.lock = Lock()

    def documents(self, texts):
        with self.lock:
            return np.asarray(list(self.model.passage_embed(texts, batch_size=16)))

    def query(self, text):
        with self.lock:
            return next(self.model.query_embed(text))


@dataclass
class HybridIndex:
    keyword: BM25Plus
    vectors: np.ndarray | None
    terms: tuple[frozenset[str], ...]

    @classmethod
    def build(cls, passages, tokens, encoder):
        words = [tokens(item.searchable_text) for item in passages]
        bm25 = BM25Plus([list(item) or [""] for item in words])
        vectors = encoder.documents([item.searchable_text for item in passages]) if encoder else None
        return cls(bm25, vectors, tuple(map(frozenset, words)))

    def search(self, query, query_text, eligible, encoder, minimum):
        if not query and not (query_text and query_text.strip()):
            return [], [], []
        keyword = []
        if query:
            keyword_scores = self.keyword.get_scores(sorted(query))
            keyword = sorted(
                (i for i in eligible if len(query & self.terms[i]) >= minimum),
                key=lambda i: (-keyword_scores[i], i),
            )[:RANK_WINDOW]
        semantic = []
        if self.vectors is not None and encoder is not None and eligible:
            try:
                similarities = self.vectors @ encoder.query(query_text)
            except Exception:
                return keyword, [], keyword
            threshold = getattr(encoder, "min_similarity", MIN_SEMANTIC_SIMILARITY)
            semantic = sorted(
                (i for i in eligible if similarities[i] >= threshold),
                key=lambda i: (-similarities[i], i),
            )[:RANK_WINDOW]
        if not semantic:
            return keyword, [], keyword
        scores = {}
        for ranking in (keyword, semantic):
            for rank, index in enumerate(ranking, 1):
                scores[index] = scores.get(index, 0) + 1 / (60 + rank)
        return keyword, semantic, sorted(scores, key=lambda i: (-scores[i], i))

    def search_multi(self, query_specs, eligible, encoder):
        if len(query_specs) == 1:
            q_tokens, q_text, minimum = query_specs[0]
            return self.search(q_tokens, q_text, eligible, encoder, minimum)
        query_vecs = None
        if self.vectors is not None and encoder is not None and eligible:
            try:
                texts = [q_text for _, q_text, _ in query_specs]
                if hasattr(encoder, "queries"):
                    query_vecs = encoder.queries(texts)
                else:
                    query_vecs = [encoder.query(t) for t in texts]
            except Exception:
                query_vecs = None
        threshold = getattr(encoder, "min_similarity", MIN_SEMANTIC_SIMILARITY)
        all_kw, all_sem, scores = [], [], {}
        for idx, (q_tokens, _q_text, minimum) in enumerate(query_specs):
            kw = []
            if q_tokens:
                kw_scores = self.keyword.get_scores(sorted(q_tokens))
                kw = sorted(
                    (i for i in eligible if len(q_tokens & self.terms[i]) >= minimum),
                    key=lambda i: (-kw_scores[i], i),
                )[:RANK_WINDOW]
            sem = []
            if query_vecs is not None:
                similarities = self.vectors @ query_vecs[idx]
                sem = sorted(
                    (i for i in eligible if similarities[i] >= threshold),
                    key=lambda i: (-similarities[i], i),
                )[:RANK_WINDOW]
            for ranking in (kw, sem):
                for rank, item_idx in enumerate(ranking, 1):
                    scores[item_idx] = scores.get(item_idx, 0) + 1 / (60 + rank)
            all_kw.extend(kw)
            all_sem.extend(sem)
        return (
            list(dict.fromkeys(all_kw))[:RANK_WINDOW],
            list(dict.fromkeys(all_sem))[:RANK_WINDOW],
            sorted(scores, key=lambda i: (-scores[i], i)),
        )

"""Per-document BM25 and BGE indexes. Only the encoder is shared."""

from dataclasses import dataclass
from threading import Lock

from fastembed import TextEmbedding
import numpy as np
from rank_bm25 import BM25Plus

MODEL = "BAAI/bge-small-en-v1.5"
RANK_WINDOW = 8
MIN_SEMANTIC_SIMILARITY = 0.56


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
            semantic = sorted(
                (i for i in eligible if similarities[i] >= MIN_SEMANTIC_SIMILARITY),
                key=lambda i: (-similarities[i], i),
            )[:RANK_WINDOW]
        if not semantic:
            return keyword, [], keyword
        scores = {}
        for ranking in (keyword, semantic):
            for rank, index in enumerate(ranking, 1):
                scores[index] = scores.get(index, 0) + 1 / (60 + rank)
        return keyword, semantic, sorted(scores, key=lambda i: (-scores[i], i))

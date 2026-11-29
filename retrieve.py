"""Dense, BM25, and reciprocal-rank-fusion retrieval for the RAG corpus."""
from collections import Counter
import hashlib
import json
import math
import re

import numpy as np
from sentence_transformers import SentenceTransformer

from config import DATA, EMBED_MODEL


CONDITIONS = (
    "dense",
    "bm25-plain",
    "bm25-prefix5",
    "bm25-lemma",
    "hybrid-plain",
    "hybrid-prefix5",
    "hybrid-lemma",
)
BM25_K1 = 1.5
BM25_B = 0.75
RRF_C = 60
TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize(text, variant="plain"):
    """Tokenize text for a lexical condition.

    The lemma variant uses a Lithuanian spaCy pipeline configured through
    LT_SPACY_MODEL (default: lt_core_news_sm). It is loaded lazily, so the
    dense and non-lemma conditions do not need spaCy.
    """
    tokens = TOKEN_RE.findall(text.casefold())
    if variant == "plain":
        return tokens
    if variant == "prefix5":
        return [token[:5] for token in tokens]
    if variant == "lemma":
        return _lemmatize(text)
    raise ValueError(f"Unknown tokenization variant: {variant}")


_nlp = None


def _lemmatize(text):
    global _nlp
    if _nlp is None:
        import os
        import spacy

        model_name = os.environ.get("LT_SPACY_MODEL", "lt_core_news_sm")
        try:
            _nlp = spacy.load(model_name, disable=["ner", "parser"])
        except (OSError, ImportError) as exc:
            raise RuntimeError(
                "The BM25 lemma condition requires spaCy and a Lithuanian model. "
                "Install/configure the model and, if needed, set LT_SPACY_MODEL."
            ) from exc
    return [token.lemma_.casefold() for token in _nlp(text) if not token.is_space and token.lemma_]


class BM25Index:
    """Small-corpus Okapi BM25 implementation (k1=1.5, b=0.75)."""

    def __init__(self, texts, variant):
        self.variant = variant
        self.documents = [tokenize(text, variant) for text in texts]
        self.lengths = np.array([len(doc) for doc in self.documents], dtype=float)
        self.average_length = float(self.lengths.mean()) if len(self.lengths) else 0.0
        self.document_frequency = Counter(
            token for document in self.documents for token in set(document)
        )
        self.term_frequencies = [Counter(document) for document in self.documents]

    def scores(self, query):
        query_terms = set(tokenize(query, self.variant))
        n_docs = len(self.documents)
        scores = np.zeros(n_docs, dtype=float)
        if not n_docs:
            return scores
        avg_len = self.average_length or 1.0
        for term in query_terms:
            df = self.document_frequency.get(term, 0)
            if not df:
                continue
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            for i, frequencies in enumerate(self.term_frequencies):
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                norm = frequency + BM25_K1 * (
                    1.0 - BM25_B + BM25_B * self.lengths[i] / avg_len
                )
                scores[i] += idf * frequency * (BM25_K1 + 1.0) / norm
        return scores


class Retriever:
    def __init__(self, condition="dense"):
        if condition not in CONDITIONS:
            raise ValueError(f"condition must be one of: {', '.join(CONDITIONS)}")
        self.condition = condition
        with open(DATA / "chunks.jsonl", encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f if line.strip()]
        self.texts = [chunk["text"] for chunk in self.chunks]
        self.model = None
        self.emb = None
        self.bm25 = None

        if condition == "dense" or condition.startswith("hybrid-"):
            self._load_dense_index()
        if condition.startswith("bm25-") or condition.startswith("hybrid-"):
            variant = condition.split("-", maxsplit=1)[1]
            self.bm25 = BM25Index(self.texts, variant)

    @staticmethod
    def _chunk_fingerprint(chunks):
        digest = hashlib.sha256()
        for chunk in chunks:
            digest.update(chunk["chunk_id"].encode("utf-8"))
            digest.update(b"\0")
            digest.update(chunk["text"].encode("utf-8"))
            digest.update(b"\n")
        return digest.hexdigest()

    def _load_dense_index(self):
        self.model = SentenceTransformer(EMBED_MODEL)
        cache = DATA / "embeddings.npy"
        manifest_path = DATA / "embeddings_manifest.json"
        expected_manifest = {
            "embedding_model": EMBED_MODEL,
            "chunk_fingerprint": self._chunk_fingerprint(self.chunks),
            "normalized": True,
        }
        cached_manifest = None
        if manifest_path.exists():
            with open(manifest_path, encoding="utf-8") as f:
                cached_manifest = json.load(f)

        if cache.exists() and cached_manifest == expected_manifest:
            cached = np.load(cache)
            if cached.shape[0] == len(self.texts):
                self.emb = cached
                return
        self.emb = self.model.encode(
            self.texts,
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        np.save(cache, self.emb)
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(expected_manifest, f, ensure_ascii=False, indent=2)

    @staticmethod
    def _rank(scores):
        return np.argsort(-scores, kind="stable")

    def search(self, question, k=5):
        """Return the top-k chunks for the selected retrieval condition."""
        if not self.chunks or k <= 0:
            return []

        if self.condition == "dense":
            query_embedding = self.model.encode(
                [question], normalize_embeddings=True
            )[0]
            scores = self.emb @ query_embedding
            indices = self._rank(scores)[:k]
            return [
                {**self.chunks[int(i)], "score": float(scores[i])}
                for i in indices
            ]

        variant = self.condition.split("-", maxsplit=1)[1]
        bm25_scores = self.bm25.scores(question)
        bm25_order = self._rank(bm25_scores)
        if self.condition.startswith("bm25-"):
            indices = bm25_order[:k]
            return [
                {**self.chunks[int(i)], "score": float(bm25_scores[i])}
                for i in indices
            ]

        query_embedding = self.model.encode(
            [question], normalize_embeddings=True
        )[0]
        dense_scores = self.emb @ query_embedding
        dense_order = self._rank(dense_scores)
        rrf_scores = np.zeros(len(self.chunks), dtype=float)
        for order in (dense_order, bm25_order):
            for rank, index in enumerate(order, start=1):
                rrf_scores[index] += 1.0 / (RRF_C + rank)
        indices = self._rank(rrf_scores)[:k]
        return [
            {
                **self.chunks[int(i)],
                "score": float(rrf_scores[i]),
                "dense_score": float(dense_scores[i]),
                "bm25_score": float(bm25_scores[i]),
            }
            for i in indices
        ]

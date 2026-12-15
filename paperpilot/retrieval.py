import hashlib
import json
import logging
import math
import re
from pathlib import Path

import httpx
from rank_bm25 import BM25Okapi

from paperpilot import constants
from paperpilot.config import Settings
from paperpilot.models import Chunk, PaperMetadata, SearchHit

log = logging.getLogger(__name__)
TOKEN_RE = re.compile(r"[a-z0-9]+", re.I)


def tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class Vectorizer:
    """Embed with Ollama or Sentence Transformers; hashing is an explicit offline mode."""
    def __init__(self, settings: Settings):
        self.settings = settings
        self.model = None
        self.loaded = False
        self.dimension: int | None = None
        if settings.embedding_provider == "sentence_transformers":
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(settings.embedding_model, local_files_only=not settings.allow_model_downloads)
            self.loaded = True

    def encode(self, texts: list[str], prompt_name: str | None = None) -> list[list[float]]:
        if not texts:
            return []
        if self.settings.embedding_provider == "ollama":
            return self._encode_ollama(texts, prompt_name)
        if self.model is not None:
            kwargs = {"normalize_embeddings": True, "batch_size": self.settings.embedding_batch_size}
            if prompt_name:
                kwargs["prompt_name"] = prompt_name
            return self.model.encode(texts, **kwargs).tolist()
        dim = constants.HASH_VECTOR_DIMENSIONS
        output = []
        for text in texts:
            vector = [0.0] * dim
            terms = tokens(text)
            for n in constants.HASH_NGRAM_SIZES:
                for i in range(max(0, len(terms) - n + 1)):
                    feature = " ".join(terms[i:i+n])
                    raw = hashlib.blake2b(feature.encode(), digest_size=constants.FEATURE_HASH_DIGEST_BYTES).digest()
                    idx = int.from_bytes(raw[:constants.FEATURE_HASH_INDEX_BYTES], "little") % dim
                    vector[idx] += 1.0 if raw[constants.FEATURE_HASH_INDEX_BYTES] % 2 else -1.0
            norm = math.sqrt(sum(x*x for x in vector)) or 1.0
            output.append([x / norm for x in vector])
        return output

    def _encode_ollama(self, texts: list[str], prompt_name: str | None) -> list[list[float]]:
        settings = self.settings
        inputs = texts
        if prompt_name == "query" and settings.embedding_query_instruction:
            inputs = [f"Instruct: {settings.embedding_query_instruction}\nQuery:{text}" for text in texts]
        vectors = []
        dimension = self.dimension
        try:
            with httpx.Client(timeout=settings.embedding_timeout_seconds) as client:
                for start in range(0, len(inputs), settings.embedding_batch_size):
                    batch = inputs[start:start + settings.embedding_batch_size]
                    response = client.post(
                        f"{settings.embedding_base_url.rstrip('/')}/api/embed",
                        json={"model": settings.embedding_model, "input": batch, "truncate": False},
                    )
                    response.raise_for_status()
                    raw = response.json().get("embeddings")
                    if not isinstance(raw, list) or len(raw) != len(batch):
                        raise ValueError("Ollama returned an unexpected number of embeddings")
                    for vector in raw:
                        if not isinstance(vector, list) or not vector:
                            raise ValueError("Ollama returned an empty or invalid embedding")
                        vector = [float(value) for value in vector]
                        if not all(math.isfinite(value) for value in vector):
                            raise ValueError("Ollama returned a non-finite embedding")
                        dimension = dimension or len(vector)
                        if len(vector) != dimension:
                            raise ValueError("Ollama embedding dimension changed; reindex with a new collection")
                        norm = math.sqrt(sum(value * value for value in vector))
                        if not math.isfinite(norm) or norm == 0:
                            raise ValueError("Ollama returned an invalid embedding norm")
                        vectors.append([value / norm for value in vector])
        except Exception as exc:
            self.loaded = False
            raise RuntimeError(
                f"Ollama embedding failed for {settings.embedding_model} at {settings.embedding_base_url}. "
                f"Check the server and run 'ollama pull {settings.embedding_model}'. {exc}"
            ) from exc
        self.dimension = dimension
        self.loaded = True
        return vectors


class PaperStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.root = settings.data_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self.chunks: dict[str, Chunk] = {}
        self.papers: dict[str, PaperMetadata] = {}
        for file in self.root.glob("*.json"):
            try:
                record = json.loads(file.read_text(encoding="utf-8"))
                paper = PaperMetadata.model_validate(record["paper"])
                self.papers[paper.paper_id] = paper
                for raw in record["chunks"]:
                    chunk = Chunk.model_validate(raw)
                    self.chunks[chunk.chunk_id] = chunk
            except Exception as exc:
                log.warning("Skipping invalid stored record %s: %s", file.name, exc)
        self.vectorizer = Vectorizer(settings)
        self._vectors: dict[str, list[float]] = {}
        self._reranker = None
        self.reranker_error: str | None = None
        if self.chunks:
            ids = list(self.chunks)
            vectors = self.vectorizer.encode([self.chunks[i].text for i in ids])
            self._vectors.update(zip(ids, vectors))
        self.qdrant = None
        self.qdrant_models = None
        self._connect_qdrant()
        self._sync_qdrant()

    def _connect_qdrant(self) -> None:
        if self.qdrant is not None or self.settings.embedding_provider == "hashing":
            return
        try:
            from qdrant_client import QdrantClient, models
            self.qdrant_models = models
            self.qdrant = QdrantClient(url=self.settings.qdrant_url, timeout=constants.QDRANT_CONNECT_TIMEOUT_SECONDS, check_compatibility=False)
            self.qdrant.get_collections()
        except Exception as exc:
            self.qdrant = None
            log.info("Qdrant unavailable; using persistent local index: %s", exc)

    def _sync_qdrant(self) -> None:
        """Backfill the active collection from local records after model/collection changes."""
        if not self.qdrant or not self._vectors or not self.vectorizer.loaded:
            return
        try:
            m = self.qdrant_models
            first_vector = next(iter(self._vectors.values()))
            if not self.qdrant.collection_exists(self.settings.qdrant_collection):
                self.qdrant.create_collection(
                    self.settings.qdrant_collection,
                    vectors_config=m.VectorParams(size=len(first_vector), distance=m.Distance.COSINE),
                )
            ids = list(self._vectors)
            for start in range(0, len(ids), constants.QDRANT_UPSERT_BATCH_SIZE):
                batch = ids[start:start + constants.QDRANT_UPSERT_BATCH_SIZE]
                self.qdrant.upsert(self.settings.qdrant_collection, points=[
                    m.PointStruct(id=chunk_id, vector=self._vectors[chunk_id], payload=self.chunks[chunk_id].model_dump())
                    for chunk_id in batch if chunk_id in self.chunks
                ])
        except Exception as exc:
            log.warning("Could not backfill Qdrant collection; local vectors remain available: %s", exc)

    def upsert(self, paper: PaperMetadata, chunks: list[Chunk]) -> int:
        # Do not publish unsearchable records if the embedding service fails.
        vectors = self.vectorizer.encode([c.text for c in chunks])
        self.papers[paper.paper_id] = paper
        for chunk in chunks:
            self.chunks[chunk.chunk_id] = chunk
        (self.root / f"{paper.paper_id}.json").write_text(
            json.dumps({"paper": paper.model_dump(), "chunks": [c.model_dump() for c in chunks]}, ensure_ascii=False), encoding="utf-8")
        self._vectors.update({c.chunk_id: v for c, v in zip(chunks, vectors)})
        if not self.qdrant:
            self._connect_qdrant()
        if self.qdrant and vectors and self.vectorizer.loaded:
            m = self.qdrant_models
            try:
                if not self.qdrant.collection_exists(self.settings.qdrant_collection):
                    self.qdrant.create_collection(self.settings.qdrant_collection, vectors_config=m.VectorParams(size=len(vectors[0]), distance=m.Distance.COSINE))
                self.qdrant.upsert(self.settings.qdrant_collection, points=[m.PointStruct(id=c.chunk_id, vector=v,
                    payload={**c.model_dump(), "paper_id": paper.paper_id}) for c, v in zip(chunks, vectors)])
            except Exception as exc:
                log.warning("Could not update Qdrant; local index is available: %s", exc)
        return len(chunks)

    def search(self, query: str, top_k: int = constants.DEFAULT_TOP_K, mode: str = "hybrid", dense_weight: float = constants.DEFAULT_DENSE_WEIGHT,
               paper_ids: list[str] | None = None) -> list[SearchHit]:
        if not self.chunks:
            return []
        ids = [key for key, chunk in self.chunks.items() if paper_ids is None or chunk.paper_id in paper_ids]
        if not ids:
            return []
        docs = [tokens(self.chunks[i].text) for i in ids]
        bm25_scores = BM25Okapi(docs).get_scores(tokens(query))
        bm25_order = sorted(range(len(ids)), key=lambda i: bm25_scores[i], reverse=True)
        bm25_rank = {ids[idx]: rank + 1 for rank, idx in enumerate(bm25_order)}
        if mode == "naive":
            return [SearchHit(chunk=self.chunks[ids[idx]], score=float(bm25_scores[idx]), sources=["bm25"])
                    for idx in bm25_order[:top_k]]
        query_vector = self.vectorizer.encode([query], prompt_name="query")[0]
        dense_scores = {key: sum(a*b for a, b in zip(query_vector, self._vectors[key])) for key in ids}
        dense_order = sorted(ids, key=lambda key: dense_scores[key], reverse=True)
        if self.qdrant and self.vectorizer.loaded and paper_ids is None:
            try:
                if self.qdrant.collection_exists(self.settings.qdrant_collection):
                    response = self.qdrant.query_points(
                        collection_name=self.settings.qdrant_collection,
                        query=query_vector,
                        limit=min(len(ids), max(top_k, self.settings.reranker_top_n)),
                        with_payload=False,
                    )
                    stored_order = [str(point.id) for point in response.points if str(point.id) in self.chunks]
                    if stored_order:
                        dense_order = stored_order
            except Exception as exc:
                log.warning("Qdrant dense search failed; using the local vector index: %s", exc)
        dense_rank = {key: len(ids) + 1 for key in ids}
        dense_rank.update({key: rank + 1 for rank, key in enumerate(dense_order)})
        rrf = {
            key: 1 / (constants.RRF_RANK_OFFSET + bm25_rank[key]) * (1 - dense_weight)
            + 1 / (constants.RRF_RANK_OFFSET + dense_rank[key]) * dense_weight
            for key in ids
        }
        ranked = sorted(ids, key=lambda key: rrf[key], reverse=True)
        hits = [SearchHit(chunk=self.chunks[key], score=rrf[key], sources=["bm25", "dense"])
                for key in ranked[:max(top_k, self.settings.reranker_top_n)]]
        return self._rerank(query, hits)[:top_k]

    def _rerank(self, query: str, hits: list[SearchHit]) -> list[SearchHit]:
        if not hits or not self.settings.reranker_enabled:
            return hits
        candidates = hits[:self.settings.reranker_top_n]
        remainder = hits[self.settings.reranker_top_n:]
        try:
            from sentence_transformers import CrossEncoder
            if self._reranker is None:
                self._reranker = CrossEncoder(
                    self.settings.reranker_model,
                    local_files_only=not self.settings.allow_model_downloads,
                    max_length=self.settings.reranker_max_length,
                    model_kwargs={"torch_dtype": "auto"},
                )
            scores = self._reranker.predict(
                [(query, h.chunk.text) for h in candidates],
                batch_size=self.settings.reranker_batch_size,
                show_progress_bar=False,
            )
            if len(scores) != len(candidates) or not all(math.isfinite(float(score)) for score in scores):
                raise ValueError("Reranker returned invalid scores")
            # Qwen returns yes/no logit differences. Keep probability scores on
            # the hits so the agent's later merge/sort preserves the reranking.
            reranked = []
            for hit, raw_score in zip(candidates, scores):
                score = float(raw_score)
                probability = 1 / (1 + math.exp(-score)) if score >= 0 else math.exp(score) / (1 + math.exp(score))
                reranked.append(hit.model_copy(update={"score": probability, "sources": [*hit.sources, "reranker"]}))
            self.reranker_error = None
            return sorted(reranked, key=lambda hit: hit.score, reverse=True) + remainder
        except Exception as exc:
            self.reranker_error = str(exc)
            log.warning("Qwen reranking unavailable; using lexical reranking: %s", exc)
            q = set(tokens(query))
            for hit in hits:
                terms = set(tokens(hit.chunk.text))
                hit.score += len(q & terms) / max(1, len(q)) * constants.LEXICAL_RERANK_WEIGHT
            return sorted(hits, key=lambda h: h.score, reverse=True)

    def get_paper(self, paper_id: str) -> PaperMetadata | None:
        return self.papers.get(paper_id)

    def all_papers(self) -> list[PaperMetadata]:
        return list(self.papers.values())

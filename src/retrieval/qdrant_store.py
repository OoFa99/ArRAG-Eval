"""
Qdrant Vector Store Implementation.

A production-grade vector database that runs locally (Docker) or in the cloud.
The sweet spot between ChromaDB (simple) and Pinecone (expensive).

Why Qdrant:
  ✓ Production-ready (built for scale)
  ✓ Local Docker support (no API keys)
  ✓ Fast & efficient (better than ChromaDB on large indexes)
  ✓ Cloud option when you're ready (no rewrite needed)
  ✓ Built-in filtering & metadata
  ✓ Same interface as Pinecone/ChromaDB (drop-in replacement)

Use cases:
  - Week 1-2: Run locally via Docker (free)
  - Week 5-8: Switch to cloud if needed (still drop-in replacement)
  - Production: Use cloud Qdrant with uptime SLA

Setup (Docker):
  docker run -d -p 6333:6333 qdrant/qdrant:latest
  Then initialize: store = VectorStoreQdrant()
"""

from collections.abc import Iterable
from itertools import chain
import logging
import re
from typing import List, Dict, Any, Optional
from grpc import RpcError, StatusCode
from httpx import TransportError
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from qdrant_client.http.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
import uuid

from src.chunking.records import IndexedChunk
from src.data.preprocessing import normalize_arabic_characters, remove_diacritics
from src.retrieval.embedding_inputs import EmbeddingInputs, EmbeddingRole

logger = logging.getLogger(__name__)
BM25_SCROLL_PAGE_SIZE = 1_000
UPSERT_BATCH_SIZE = 100
_BM25_WORD = re.compile(r"[^\W_]+")


def _chunk_id(point_id: int | str, payload: dict[str, Any]) -> str:
    """Use the stored chunk ID, falling back to the ID of a legacy point."""
    return str(payload.get("chunk_id") or point_id)


def _indexed_chunk_id(chunk: IndexedChunk) -> str:
    return f"{chunk.document_id}_chunk_{chunk.chunk_index}"


def _point_id(chunk: IndexedChunk) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"urn:arrag-eval:chunk:{_indexed_chunk_id(chunk)}"))


def _provenance_fields(provenance: dict[str, Any] | None) -> dict[str, Any]:
    return {"provenance": provenance} if provenance is not None else {}


class VectorStoreQdrant:
    """
    Qdrant-based vector store with BM25 hybrid search.
    
    Same interface as PineconeStore and VectorStoreChroma, but uses Qdrant
    which can run locally (Docker) or in the cloud.
    
    Architecture:
      Dense Index:  Qdrant (vector embeddings with filtering)
      Sparse Index: BM25 (keyword matching)
      Fusion:       RRF (Reciprocal Rank Fusion)
    
    Example (Local Docker):
        >>> # First, start Qdrant: docker run -p 6333:6333 qdrant/qdrant
        >>> store = VectorStoreQdrant(
        ...     collection_name="arrag-eval",
        ...     url="http://localhost:6333"
        ... )
        >>> store.add_documents(chunks, document_id="wiki_001")
        >>> results = store.hybrid_query("What is ML?", top_k=5)
    
    Example (Cloud Qdrant):
        >>> store = VectorStoreQdrant(
        ...     collection_name="arrag-eval",
        ...     url="https://your-qdrant-instance.qdrant.io",
        ...     api_key="your-qdrant-api-key"
        ... )
    """
    
    def __init__(self,
                 collection_name: str = "arrag-eval",
                 model_name: str = "intfloat/multilingual-e5-small",
                 url: str = "http://localhost:6333",
                 api_key: Optional[str] = None,
                 prefer_grpc: bool = False,
                 *,
                 model_revision: str | None = None,
                 encoder: SentenceTransformer | None = None,
                 embedding_inputs: EmbeddingInputs | None = None):
        """
        Initialize Qdrant vector store.
        
        Args:
            collection_name (str): Name of collection. Default: "arrag-eval"
            model_name (str): HuggingFace embedding model.
                            Default: "intfloat/multilingual-e5-small"
            url (str): Qdrant server URL.
                      - Local: "http://localhost:6333"
                      - Cloud: "https://your-instance.qdrant.io"
                      Default: "http://localhost:6333"
            api_key (str): API key for cloud Qdrant (optional for local)
            prefer_grpc (bool): Use gRPC instead of REST (faster but needs Docker config)
            model_revision (str | None): Hugging Face commit to load for the embedding model
            encoder (SentenceTransformer | None): Embedding model already loaded for indexing
            embedding_inputs (EmbeddingInputs | None): Prepared model and its input settings
        
        Raises:
            ConnectionError: If Qdrant is unreachable
            PermissionError: If Qdrant rejects the request credentials or permissions
            ValueError: If the collection has an incompatible vector configuration
        
        Setup Instructions:
            
            LOCAL (Docker):
              1. Install Docker: https://docs.docker.com/get-docker/
              2. Start Qdrant:
                 docker run -d -p 6333:6333 qdrant/qdrant:latest
              3. Initialize store:
                 store = VectorStoreQdrant()
              4. Done! (data persists in Docker volume)
            
            CLOUD:
              1. Sign up: https://cloud.qdrant.io
              2. Create cluster (get URL + API key)
              3. Initialize store:
                 store = VectorStoreQdrant(
                     url="https://your-instance.qdrant.io",
                     api_key="your-api-key"
                 )
        
        Example:
            >>> # Local development
            >>> store = VectorStoreQdrant(
            ...     collection_name="arrag-eval-dev",
            ...     url="http://localhost:6333"
            ... )
            >>>
            >>> # Production cloud
            >>> store = VectorStoreQdrant(
            ...     collection_name="arrag-eval-prod",
            ...     url="https://my-qdrant-cluster.qdrant.io",
            ...     api_key=os.getenv("QDRANT_API_KEY")
            ... )
        """
        if embedding_inputs is not None:
            encoder = embedding_inputs.model
        if encoder is None:
            print(f"Loading embedding model: {model_name}...")
            model_options = {"revision": model_revision} if model_revision is not None else {}
            encoder = SentenceTransformer(model_name, **model_options)
        self.model = encoder
        self.embedding_inputs = embedding_inputs
        self.embedding_dim = self.model.get_embedding_dimension()
        self.model_name = model_name
        
        # Initialize Qdrant client
        print(f"Connecting to Qdrant at {url}...")
        self.client = QdrantClient(url=url, api_key=api_key, prefer_grpc=prefer_grpc)
        self.collection_name = collection_name
        self.url = url
        
        # BM25 components (in-memory)
        self.bm25 = None
        self.corpus = []
        self.corpus_ids = []
        self.added_documents = set()
        self._chunk_provenance = {}

        try:
            self._init_collection()
            self._load_existing_documents()
        except Exception:
            self.client.close()
            raise
    
    def _init_collection(self) -> None:
        """Open a compatible collection, creating it when Qdrant confirms it is missing."""
        target = f"collection {self.collection_name!r} at {self.url}"
        try:
            if not self.client.collection_exists(self.collection_name):
                logger.info("Creating Qdrant %s", target)
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(size=self.embedding_dim, distance=Distance.COSINE),
                )
            vectors = self.client.get_collection(self.collection_name).config.params.vectors
        except (UnexpectedResponse, RpcError) as error:
            status = error.status_code if isinstance(error, UnexpectedResponse) else error.code()
            if status in (401, 403, StatusCode.UNAUTHENTICATED, StatusCode.PERMISSION_DENIED):
                raise PermissionError(
                    f"Qdrant denied access to {target} ({status}). Check your credentials and permissions."
                ) from error
            if status in (StatusCode.UNAVAILABLE, StatusCode.DEADLINE_EXCEEDED):
                raise ConnectionError(f"Could not reach Qdrant {target} ({status}).") from error
            raise RuntimeError(f"Qdrant could not open {target} ({status}).") from error
        except ResponseHandlingException as error:
            if isinstance(error.source, TransportError):
                raise ConnectionError(f"Could not reach Qdrant {target}. Check that Qdrant is running.") from error
            raise RuntimeError(f"Could not read Qdrant's response for {target}.") from error

        if (
            not isinstance(vectors, VectorParams) or vectors.multivector_config is not None
            or vectors.size != self.embedding_dim or vectors.distance != Distance.COSINE
        ):
            raise ValueError(
                f"Qdrant {target} has an incompatible vector configuration. "
                f"Expected a single unnamed {self.embedding_dim}-dimensional vector with Cosine distance."
            )
        logger.info("Opened Qdrant %s", target)
    
    def _load_existing_documents(self):
        """Rebuild BM25 after reading every page of the collection."""
        chunks = []
        point_ids = set()
        sources = set()
        provenance = {}
        offset = None
        page = 1
        while True:
            try:
                points, offset = self.client.scroll(
                    collection_name=self.collection_name,
                    limit=BM25_SCROLL_PAGE_SIZE,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
            except Exception as error:
                raise RuntimeError(
                    f"Could not rebuild BM25 for Qdrant collection {self.collection_name!r}: "
                    f"page {page} failed after reading {len(chunks)} chunks."
                ) from error
            for point in points:
                point_ids.add(point.id)
                payload = point.payload or {}
                chunk_id = _chunk_id(point.id, payload)
                chunks.append((chunk_id, payload.get("text") or ""))
                if "provenance" in payload:
                    provenance[chunk_id] = payload["provenance"]
                source = payload.get("source_document")
                if source:
                    sources.add(source)

            if offset is None:
                break
            page += 1

        self._set_bm25_index(chunks)
        self.added_documents = sources
        self._chunk_provenance = provenance
        self._point_ids = point_ids
        logger.info("Loaded %d chunks from Qdrant for BM25", len(chunks))

    def _set_bm25_index(self, chunks: Iterable[tuple[str, str]]) -> None:
        # Stable corpus order gives BM25 the same tie order after a reload.
        ordered_chunks = sorted(chunks)
        corpus = [text for _, text in ordered_chunks]
        tokenized = [self._tokenize_arabic(text) for text in corpus]
        self.bm25 = BM25Okapi(tokenized) if any(tokenized) else None
        self.corpus_ids = [chunk_id for chunk_id, _ in ordered_chunks]
        self.corpus = corpus
    
    def add_documents(self, chunks: List[str], document_id: str):
        """
        Add document chunks to both Qdrant (dense) and BM25 (sparse) indexes.
        
        Dual indexing:
          1. Qdrant: Vector embeddings with metadata filtering
          2. BM25: Tokenized text for keyword search
          3. RRF: Combine at query time
        
        Idempotency:
          - Checks if document already exists
          - Skips if present (safe for re-runs)
        
        Args:
            chunks (List[str]): Text chunks
            document_id (str): Source document identifier
        
        Returns:
            None
        
        Example:
            >>> chunks = ["Chapter 1...", "Chapter 2...", "Chapter 3..."]
            >>> store.add_documents(chunks, document_id="book_001")
        """
        if not chunks:
            logger.warning(f"Empty chunk list for: {document_id}")
            return
        if document_id in self.added_documents:
            logger.info(f"✓ Document '{document_id}' already indexed. Skipping.")
            return

        self.add_chunks(IndexedChunk(document_id, i, text) for i, text in enumerate(chunks))

    def add_chunks(self, chunks: Iterable[IndexedChunk]) -> None:
        """Index a batch of chunks from documents absent from the collection."""
        pending = [chunk for chunk in chunks if chunk.document_id not in self.added_documents]
        if not pending:
            return

        self._upsert_chunks(pending)
        entries = [(_indexed_chunk_id(chunk), chunk.text) for chunk in pending]
        self._set_bm25_index(chain(zip(self.corpus_ids, self.corpus), entries))
        self._chunk_provenance.update({
            _indexed_chunk_id(chunk): chunk.provenance for chunk in pending if chunk.provenance is not None
        })
        self.added_documents.update(chunk.document_id for chunk in pending)
        self._point_ids.update(_point_id(chunk) for chunk in pending)

    def ensure_chunks(self, chunks: list[IndexedChunk]) -> None:
        """Complete a collection dedicated to this exact chunk plan and verify it."""
        expected = {_point_id(chunk): chunk for chunk in chunks}
        if len(expected) != len(chunks):
            raise ValueError("The index plan contains duplicate chunk IDs.")

        unexpected = self._point_ids - expected.keys()
        if unexpected:
            raise ValueError(f"Collection {self.collection_name!r} has {len(unexpected)} unexpected point IDs.")

        missing = [chunk for point_id, chunk in expected.items() if point_id not in self._point_ids]
        if missing:
            self._upsert_chunks(missing)
            # Reload from Qdrant so BM25 uses the same points as dense retrieval.
            self._load_existing_documents()

        count = self.client.count(self.collection_name, exact=True).count
        if count != len(expected) or self._point_ids != expected.keys():
            raise RuntimeError(
                f"Could not verify collection {self.collection_name!r}: expected {len(expected)} points, "
                f"found {count} by exact count and {len(self._point_ids & expected.keys())} matching IDs."
            )

    def _upsert_chunks(self, chunks: list[IndexedChunk]) -> None:
        print(f"Adding {len(chunks)} chunks")
        for start in range(0, len(chunks), UPSERT_BATCH_SIZE):
            batch = chunks[start:start + UPSERT_BATCH_SIZE]
            embeddings = self._encode([chunk.text for chunk in batch], "document")
            points = [
                PointStruct(
                    id=_point_id(chunk),
                    vector=embedding.tolist(),
                    payload={
                        "text": chunk.text,
                        "source_document": chunk.document_id,
                        "chunk_index": chunk.chunk_index,
                        "chunk_id": _indexed_chunk_id(chunk),
                        **_provenance_fields(chunk.provenance),
                    },
                )
                for chunk, embedding in zip(batch, embeddings, strict=True)
            ]
            self.client.upsert(collection_name=self.collection_name, points=points, wait=True)

    def _encode(self, texts: list[str], role: EmbeddingRole):
        if self.embedding_inputs is not None:
            return self.embedding_inputs.encode(texts, role)
        return self.model.encode(texts, normalize_embeddings=True)
    
    def _tokenize_arabic(self, text: str) -> List[str]:
        """Normalize Arabic spelling and use punctuation as token boundaries."""
        normalized = normalize_arabic_characters(remove_diacritics(text))
        return _BM25_WORD.findall(normalized.casefold())
    
    def query(self, query_text: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Semantic search using Qdrant (dense embeddings).
        
        Strengths:
          ✓ Captures semantic meaning
          ✓ Good for paraphrases
          ✓ Works across languages
        
        Args:
            query_text (str): Natural language query
            top_k (int): Results to return. Default: 5
        
        Returns:
            List[Dict] with:
              - id: Chunk identifier
              - score: Similarity (0-1, higher better)
              - text: Original text
              - source: Source document
        
        Example:
            >>> results = store.query("What is ML?", top_k=3)
            >>> for r in results:
            ...     print(f"{r['score']:.3f}: {r['text'][:50]}...")
        """
        # Embed query
        query_vector = self._encode([query_text], "query")[0].tolist()
        
        # Search in Qdrant
        search_results = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=top_k,
            with_payload=True,
            with_vectors=False
        )
        
        formatted = []
        for hit in search_results.points:
            # ScoredPoint object
            score = hit.score
            payload = hit.payload or {}
            
            formatted.append({
                "id": _chunk_id(hit.id, payload),
                "score": float(score),
                "text": payload.get('text', ''),
                "source": payload.get('source_document', ''),
                **_provenance_fields(payload.get("provenance")),
            })
            
        # # Format results
        # formatted = []
        # for hit in search_results:
        #     formatted.append({
        #         "id": hit.payload.get('chunk_id', str(hit.id)),
        #         "score": hit.score,
        #         "text": hit.payload.get('text', ''),
        #         "source": hit.payload.get('source_document', '')
        #     })
        
        return formatted
    
    def bm25_query(self, query_text: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Keyword search using BM25 (sparse retrieval).
        
        Strengths:
          ✓ Exact keyword matching
          ✓ Good for technical terms
          ✓ Interpretable
        
        Args:
            query_text (str): Keywords
            top_k (int): Results. Default: 5
        
        Returns:
            List[Dict] with:
              - id: Chunk ID
              - score: BM25 score
              - text: Text
              - source: "bm25"
        
        Example:
            >>> results = store.bm25_query("neural networks", top_k=5)
        """
        if not self.bm25:
            logger.warning("BM25 not initialized")
            return []
        
        tokens = [token for token in self._tokenize_arabic(query_text) if token in self.bm25.idf]
        if not tokens:
            return []

        # A real keyword match can have a zero or negative BM25 score.
        terms = set(tokens)
        candidates = [
            i for i, frequencies in enumerate(self.bm25.doc_freqs)
            if any(term in frequencies for term in terms)
        ]
        scores = self.bm25.get_batch_scores(tokens, candidates)
        ranked = sorted(zip(candidates, scores, strict=True), key=lambda match: match[1], reverse=True)[:top_k]
        
        return [
            {
                "id": self.corpus_ids[i],
                "score": float(score),
                "text": self.corpus[i],
                "source": "bm25",
                **_provenance_fields(self._chunk_provenance.get(self.corpus_ids[i])),
            }
            for i, score in ranked
        ]
    
    def hybrid_query(self, query_text: str, top_k: int = 10, k: int = 60) -> List[Dict[str, Any]]:
        """
        Hybrid search (semantic + keyword) with RRF fusion.
        
        Combines Qdrant (dense) + BM25 (sparse) using Reciprocal Rank Fusion.
        
        RRF Score: 1 / (rank + k)
          - Documents in both rankings get boosted
          - Parameter k balances importance of ranking position
        
        Args:
            query_text (str): Query (natural language or keywords)
            top_k (int): Final results. Default: 10
            k (int): RRF parameter. Default: 60
        
        Returns:
            List[Dict] with:
              - id: Chunk ID
              - score: RRF combined score
              - text: Text
        
        Example:
            >>> results = store.hybrid_query("ML algorithms", top_k=5)
        """
        results, _, _ = self.hybrid_query_with_counts(query_text, top_k=top_k, k=k)
        return results

    def hybrid_query_with_counts(
        self, query_text: str, top_k: int = 10, k: int = 60,
    ) -> tuple[List[Dict[str, Any]], int, int]:
        """Return fused results and the dense and BM25 candidate counts before fusion."""
        # Get results from both methods
        semantic = self.query(query_text, top_k=top_k * 2)
        bm25 = self.bm25_query(query_text, top_k=top_k * 2)
        
        # RRF fusion
        rrf_scores = {}
        
        # Add semantic results
        for rank, result in enumerate(semantic):
            doc_id = result['id']
            score = 1 / (rank + k + 1)
            rrf_scores[doc_id] = {
                "text": result["text"], "score": score,
                **_provenance_fields(result.get("provenance")),
            }
        
        # Add/combine BM25
        for rank, result in enumerate(bm25):
            doc_id = result['id']
            score = 1 / (rank + k + 1)
            
            if doc_id in rrf_scores:
                rrf_scores[doc_id]["score"] += score
            else:
                rrf_scores[doc_id] = {
                    "text": result["text"], "score": score,
                    **_provenance_fields(result.get("provenance")),
                }
        
        # Sort and return top-k
        sorted_results = sorted(
            rrf_scores.items(),
            key=lambda x: x[1]["score"],
            reverse=True
        )
        
        results = [
            {
                "id": doc_id,
                "score": data["score"],
                "text": data["text"],
                **_provenance_fields(data.get("provenance")),
            }
            for doc_id, data in sorted_results[:top_k]
        ]
        return results, len(semantic), len(bm25)
    
    def delete_collection(self):
        """Delete entire collection (careful!)."""
        try:
            self.client.delete_collection(self.collection_name)
            self.corpus = []
            self.corpus_ids = []
            self.bm25 = None
            self.added_documents.clear()
            self._chunk_provenance.clear()
            self._point_ids.clear()
            self._init_collection()
            logger.info(f"Deleted and recreated: {self.collection_name}")
        except Exception as e:
            logger.error(f"Error deleting collection: {e}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get collection statistics."""
        try:
            info = self.client.get_collection(self.collection_name)
            return {
                "num_documents": info.points_count,
                "num_unique_sources": len(self.added_documents),
                "model_name": self.model_name,
                "url": self.url,
                "collection_name": self.collection_name
            }
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            return {}
    
    def __repr__(self) -> str:
        """String representation."""
        stats = self.get_stats()
        return (
            f"VectorStoreQdrant("
            f"collection='{stats.get('collection_name')}', "
            f"docs={stats.get('num_documents', 0)}, "
            f"url='{self.url}'"
            f")"
        )


# ============================================================================
# Helper: Create store with sensible defaults
# ============================================================================

def create_qdrant_store(collection_name: str = "arrag-eval",
                       model_name: str = "intfloat/multilingual-e5-small",
                       local: bool = True,
                       url: Optional[str] = None,
                       api_key: Optional[str] = None,
                       *,
                       model_revision: str | None = None,
                       encoder: SentenceTransformer | None = None,
                       embedding_inputs: EmbeddingInputs | None = None) -> VectorStoreQdrant:
    """
    Convenience function to create a Qdrant store.
    
    Args:
        collection_name: Collection name
        model_name: Embedding model
        local: Use local Docker. Default: True
        url: Custom Qdrant URL (overrides local)
        api_key: API key for cloud Qdrant
        model_revision: Hugging Face commit to load for the embedding model
        encoder: Embedding model already loaded for indexing
        embedding_inputs: Prepared model and its input settings
    
    Returns:
        VectorStoreQdrant instance
    
    Example:
        >>> # Local (Docker)
        >>> store = create_qdrant_store()
        >>>
        >>> # Cloud
        >>> store = create_qdrant_store(
        ...     local=False,
        ...     url="https://my-instance.qdrant.io",
        ...     api_key="my-api-key"
        ... )
    """
    if url is None:
        url = "http://localhost:6333" if local else None
    
    return VectorStoreQdrant(
        collection_name=collection_name,
        model_name=model_name,
        url=url or "http://localhost:6333",
        api_key=api_key,
        model_revision=model_revision,
        encoder=encoder,
        embedding_inputs=embedding_inputs,
    )


# ============================================================================
# Docker startup helper
# ============================================================================

def start_qdrant_docker():
    """
    Print Docker command to start Qdrant locally.
    
    Run this command in your terminal:
        docker run -d -p 6333:6333 qdrant/qdrant:latest
    
    Verify it's running:
        curl http://localhost:6333/health
    
    Stop it:
        docker ps  # find container ID
        docker stop <container-id>
    """
    cmd = "docker run -d -p 6333:6333 qdrant/qdrant:latest"
    print(f"\n{'='*60}")
    print("START QDRANT LOCAL")
    print(f"{'='*60}")
    print(f"\nRun this command in your terminal:\n")
    print(f"  {cmd}\n")
    print(f"Verify it's running:\n")
    print(f"  curl http://localhost:6333/health\n")
    print(f"Then initialize store:\n")
    print(f"  store = VectorStoreQdrant()\n")
    print(f"{'='*60}\n")

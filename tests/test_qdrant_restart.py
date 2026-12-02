from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

from grpc import RpcError, StatusCode
import httpx
import numpy as np
import pytest
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from qdrant_client.http.models import Distance, PointStruct, Record, VectorParams

from src.data.wikipedia_chunks import index_wikipedia, wikipedia_chunks
from src.config import ExperimentConfig
from src.data.preprocessing import preprocess_text
from src.data.wikipedia_index import open_wikipedia_index, prepare_wikipedia_index
from src.retrieval import qdrant_store


QUERY = "القاهرة"
CAPITAL = "القاهرة عاصمة مصر"
CITY = "القاهرة مدينة كبيرة"
DISTRACTOR = "أسوان مدينة مصرية"


class FixedEmbeddings:
    max_seq_length = 512
    prompts = {}

    def get_embedding_dimension(self):
        return 2

    def tokenizer(self, texts, *, add_special_tokens, truncation, verbose):
        return {"input_ids": [[0] * (len(text.split()) + 2) for text in texts]}

    def encode(self, texts, *, normalize_embeddings, prompt=""):
        vectors = {
            QUERY: [1.0, 0.0],
            CAPITAL: [1.0, 0.0],
            CITY: [0.8, 0.6],
            DISTRACTOR: [0.0, 1.0],
            preprocess_text(DISTRACTOR): [0.0, 1.0],
        }
        return np.array([vectors[text] for text in texts])


@pytest.fixture
def open_store(tmp_path, monkeypatch):
    def open_qdrant(**kwargs):
        client = QdrantClient(path=str(tmp_path))
        client.scroll = Mock(wraps=client.scroll)
        return client

    monkeypatch.setattr(qdrant_store, "QdrantClient", open_qdrant)
    monkeypatch.setattr(qdrant_store, "SentenceTransformer", lambda model_name, **kwargs: FixedEmbeddings())
    monkeypatch.setattr("sentence_transformers.SentenceTransformer", lambda model_name, **kwargs: FixedEmbeddings())
    monkeypatch.setattr(qdrant_store, "BM25_SCROLL_PAGE_SIZE", 2, raising=False)
    return qdrant_store.VectorStoreQdrant


def test_hybrid_rankings_survive_restart_and_load_all_pages(open_store):
    before = open_store()
    with closing(before.client):
        before.add_documents([CITY], "z-city")
        before.add_documents([CAPITAL], "a-capital")
        before.add_documents([DISTRACTOR], "b-aswan")
        sparse = before.bm25_query(QUERY, top_k=3)
        hybrid = before.hybrid_query(QUERY, top_k=5)

    after = open_store()
    with closing(after.client):
        results, dense_count, bm25_count = after.hybrid_query_with_counts(QUERY, top_k=5)
        assert results == hybrid
        assert (dense_count, bm25_count) == (3, 2)
        pages = after.client.scroll.call_args_list
        assert len(pages) == 2
        assert pages[0].kwargs["offset"] is None
        assert pages[1].kwargs["offset"] is not None
        assert after.corpus_ids == ["a-capital_chunk_0", "b-aswan_chunk_0", "z-city_chunk_0"]
        assert after.added_documents == {"a-capital", "b-aswan", "z-city"}
        assert after.bm25_query(QUERY, top_k=3) == sparse

    assert [result["id"] for result in hybrid] == [
        "a-capital_chunk_0", "z-city_chunk_0", "b-aswan_chunk_0"
    ]
    assert [result["id"] for result in sparse] == ["a-capital_chunk_0", "z-city_chunk_0"]
    assert [result["score"] for result in hybrid] == pytest.approx([2 / 61, 2 / 62, 1 / 63])


def test_bm25_normalizes_arabic_queries_and_passages_and_keeps_zero_score_matches(open_store):
    before = open_store()
    with closing(before.client) as client:
        client.upsert(before.collection_name, [
            PointStruct(id=1, vector=[0.0, 1.0], payload={"text": "أَسوان، مدينة مصرية"}),
            PointStruct(id=2, vector=[1.0, 0.0], payload={"text": CAPITAL}),
        ])

    after = open_store()
    with closing(after.client):
        for query in ("أَسوان؟", "اسوان"):
            matches = after.bm25_query(query, top_k=5)
            assert [match["id"] for match in matches] == ["1"]
            assert matches[0]["score"] == 0.0
            assert matches[0]["text"] == "أَسوان، مدينة مصرية"


def test_hybrid_uses_only_dense_ranking_when_no_keywords_match(open_store, monkeypatch):
    store = open_store()
    with closing(store.client):
        store.add_documents([CAPITAL], "cairo")
        store.add_documents([DISTRACTOR], "aswan")
        dense = Mock(return_value=[{"id": "cairo_chunk_0", "text": CAPITAL, "score": 0.8}])
        monkeypatch.setattr(store, "query", dense)

        assert store.bm25_query("الفيوم؟") == []
        assert store.bm25_query(" ؟! ") == []
        sparse = Mock(wraps=store.bm25_query)
        monkeypatch.setattr(store, "bm25_query", sparse)
        results, dense_count, bm25_count = store.hybrid_query_with_counts("الفيوم؟")
        assert results == [{"id": "cairo_chunk_0", "text": CAPITAL, "score": 1 / 61}]
        assert (dense_count, bm25_count) == (1, 0)
        dense.assert_called_once_with("الفيوم؟", top_k=20)
        sparse.assert_called_once_with("الفيوم؟", top_k=20)


def test_store_creates_only_a_missing_collection(open_store, monkeypatch):
    with closing(QdrantClient(":memory:")) as local:
        client = Mock(spec=QdrantClient, wraps=local)
        client.close = Mock()
        monkeypatch.setattr(qdrant_store, "QdrantClient", lambda **kwargs: client)

        open_store(collection_name="fresh")
        open_store(collection_name="fresh")

    client.create_collection.assert_called_once()
    assert client.create_collection.call_args.kwargs["collection_name"] == "fresh"


class QdrantRpcError(RpcError):
    def __init__(self, status):
        self.status = status

    def code(self):
        return self.status


@pytest.mark.parametrize(("operation", "failure", "error_type", "message"), [
    ("collection_exists", ResponseHandlingException(httpx.ConnectError("refused")), ConnectionError, "reach Qdrant"),
    ("collection_exists", UnexpectedResponse(401, "Unauthorized", b"", httpx.Headers()), PermissionError, "credentials"),
    ("get_collection", UnexpectedResponse(403, "Forbidden", b"", httpx.Headers()), PermissionError, "credentials"),
    ("collection_exists", UnexpectedResponse(503, "Unavailable", b"", httpx.Headers()), RuntimeError, "503"),
    ("collection_exists", QdrantRpcError(StatusCode.UNAVAILABLE), ConnectionError, "reach Qdrant"),
    ("collection_exists", QdrantRpcError(StatusCode.PERMISSION_DENIED), PermissionError, "credentials"),
])
def test_failed_collection_lookup_does_not_create(open_store, monkeypatch, operation, failure, error_type, message):
    client = Mock(spec=QdrantClient)
    client.collection_exists.return_value = True
    getattr(client, operation).side_effect = failure
    monkeypatch.setattr(qdrant_store, "QdrantClient", lambda **kwargs: client)

    with pytest.raises(error_type, match=message) as caught:
        open_store(collection_name="existing")

    assert "existing" in str(caught.value)
    assert caught.value.__cause__ is failure
    client.create_collection.assert_not_called()
    client.scroll.assert_not_called()
    client.close.assert_called_once()


@pytest.mark.parametrize("vectors", [
    VectorParams(size=3, distance=Distance.COSINE),
    VectorParams(size=2, distance=Distance.DOT),
    {"named": VectorParams(size=2, distance=Distance.COSINE)},
])
def test_store_rejects_incompatible_vectors_before_scrolling(open_store, monkeypatch, vectors):
    with closing(QdrantClient(":memory:")) as local:
        local.create_collection("incompatible", vectors_config=vectors)
        client = Mock(spec=QdrantClient, wraps=local)
        client.close = Mock()
        monkeypatch.setattr(qdrant_store, "QdrantClient", lambda **kwargs: client)

        with pytest.raises(ValueError, match="incompatible vector configuration"):
            open_store(collection_name="incompatible")

    client.scroll.assert_not_called()
    client.create_collection.assert_not_called()
    client.close.assert_called_once()


def test_legacy_point_without_chunk_id_still_fuses(open_store):
    before = open_store()
    with closing(before.client) as client:
        client.upsert(
            collection_name=before.collection_name,
            points=[PointStruct(id=17, vector=[1.0, 0.0], payload={"text": CAPITAL})],
        )

    after = open_store()
    with closing(after.client):
        assert after.query(QUERY)[0]["id"] == after.bm25_query(QUERY)[0]["id"] == "17"
        results = after.hybrid_query(QUERY)

    assert results == [{"id": "17", "text": CAPITAL, "score": pytest.approx(2 / 61)}]


def test_reopening_and_indexing_the_same_legacy_document_keeps_its_point(open_store):
    before = open_store()
    with closing(before.client) as client:
        client.upsert(
            collection_name=before.collection_name,
            points=[PointStruct(
                id=17,
                vector=[1.0, 0.0],
                payload={
                    "text": CAPITAL,
                    "source_document": "legacy",
                    "chunk_id": "legacy_chunk_0",
                    "chunk_index": 0,
                },
            )],
        )

    after = open_store()
    with closing(after.client) as client:
        after.add_documents([CAPITAL], "legacy")
        points, _ = client.scroll(after.collection_name)

    assert [(point.id, point.payload["chunk_id"]) for point in points] == [(17, "legacy_chunk_0")]


def test_failed_scroll_leaves_no_partial_bm25_index(open_store):
    store = open_store()
    with closing(store.client) as client:
        scroll_error = RuntimeError("request failed")
        client.scroll.side_effect = [
            ([Record(id=17, payload={"text": CAPITAL, "source_document": "partial"})], 18),
            scroll_error,
        ]

        with pytest.raises(RuntimeError, match=f"{store.collection_name!r}.*page 2.*1 chunk") as caught:
            store._load_existing_documents()

        assert caught.value.__cause__ is scroll_error
        assert store.corpus == []
        assert store.corpus_ids == []
        assert store.added_documents == set()
        assert store.bm25 is None


def test_wikipedia_retrieval_preserves_source_passages_after_reopening(open_store):
    class Snapshot(list):
        info = SimpleNamespace(config_name="20231101.ar")

    wiki = Snapshot([
        {
            "id": "10", "title": "القاهرة", "url": "https://example.test/cairo",
            "text": "== الجغرافيا ==\nالقَاهِرَة عاصمة مصر", "revision_id": "42",
        },
        {
            "id": "20", "title": "مصر", "url": "https://example.test/egypt",
            "text": CITY,
        },
    ])

    before = open_store()
    with closing(before.client):
        chunks = list(wikipedia_chunks(wiki, chunk_size=3, overlap=0))
        index_wikipedia(before, chunks)
        index_wikipedia(before, chunks)
        assert before.client.count(before.collection_name, exact=True).count == 2
        expected = before.hybrid_query(QUERY, top_k=2)

    after = open_store()
    with closing(after.client):
        assert after.hybrid_query(QUERY, top_k=2) == expected
        by_id = {article["id"]: article for article in wiki}
        for retrieve in (after.query, after.bm25_query, after.hybrid_query):
            results = retrieve(QUERY, top_k=2)
            assert {hit["provenance"]["article_id"] for hit in results} == {"10", "20"}
            for hit in results:
                info = hit["provenance"]
                article = by_id[info["article_id"]]
                assert info["title"] == article["title"]
                assert info["url"] == article["url"]
                assert info["snapshot"] == "20231101.ar"
                assert info["revision_id"] == article.get("revision_id")
                assert info["original_text"] == article["text"][info["start_char"]:info["end_char"]]
                assert info["section"] == ("الجغرافيا" if article["id"] == "10" else None)
                assert hit["text"] == (CAPITAL if article["id"] == "10" else CITY)


def test_wikipedia_offsets_survive_overlap_and_normalization():
    text = "أحمدُ  إبراهيم\nالقاهرة عاصمة"
    row = {"id": "10", "title": "القاهرة", "url": "https://example.test", "text": text}
    chunks = list(wikipedia_chunks([row], chunk_size=3, overlap=1))

    assert [chunk.text for chunk in chunks] == ["احمد ابراهيم القاهرة", "القاهرة عاصمة"]
    assert [chunk.chunk_index for chunk in chunks] == [0, 1]
    assert [chunk.provenance["original_text"] for chunk in chunks] == [
        "أحمدُ  إبراهيم\nالقاهرة", "القاهرة عاصمة"
    ]
    assert all(
        text[chunk.provenance["start_char"]:chunk.provenance["end_char"]] == chunk.provenance["original_text"]
        for chunk in chunks
    )


def test_article_indexing_rejects_a_legacy_corpus_collection(open_store):
    store = open_store()
    with closing(store.client):
        store.add_documents([CAPITAL], "wikipedia_corpus")
        with pytest.raises(ValueError, match="legacy Wikipedia index"):
            index_wikipedia(store, [])
        assert store.client.count(store.collection_name, exact=True).count == 1


def test_fingerprinted_collections_isolate_corpus_selections(open_store, monkeypatch):
    cairo = {"id": "10", "title": "القاهرة", "url": "https://example.test/cairo", "text": CAPITAL}
    city = {"id": "20", "title": "مصر", "url": "https://example.test/egypt", "text": CITY}
    config = ExperimentConfig(embedding_revision="a" * 40)
    larger = prepare_wikipedia_index([cairo, city], config)
    smaller = prepare_wikipedia_index([cairo], config)

    with closing(QdrantClient(":memory:")) as client:
        monkeypatch.setattr(qdrant_store, "QdrantClient", lambda **kwargs: client)
        for index, expected_count in ((larger, 2), (smaller, 1), (larger, 2)):
            store = open_wikipedia_index(index, config)
            assert store.collection_name == index.collection_name
            assert client.count(store.collection_name, exact=True).count == expected_count
            assert len(store.hybrid_query(QUERY)) == expected_count


@pytest.fixture
def resumable_index():
    config = ExperimentConfig(embedding_revision="a" * 40)
    article = {
        "id": "10", "title": QUERY, "url": "https://example.test/cairo",
        "text": f"{CAPITAL}\n== المدينة ==\n{CITY}\n== مدن أخرى ==\n{DISTRACTOR}",
    }
    index = prepare_wikipedia_index([article], config)
    # Keep the embedded Qdrant storage path short on Windows.
    return replace(index, collection_name="resume"), config


def test_wikipedia_index_resumes_an_interrupted_article(open_store, resumable_index, monkeypatch):
    index, config = resumable_index
    connect = qdrant_store.QdrantClient
    uploaded = []

    def connect_with_upload_tracking(**kwargs):
        client = connect(**kwargs)
        upsert = client.upsert

        def upload(**kwargs):
            batch = [point.payload["chunk_index"] for point in kwargs["points"]]
            uploaded.append(batch)
            if len(uploaded) == 2:
                raise RuntimeError("upload interrupted")
            return upsert(**kwargs)

        client.upsert = upload
        return client

    monkeypatch.setattr(qdrant_store, "QdrantClient", connect_with_upload_tracking)
    monkeypatch.setattr(qdrant_store, "UPSERT_BATCH_SIZE", 2, raising=False)
    with pytest.raises(RuntimeError, match="upload interrupted"):
        open_wikipedia_index(index, config)

    with closing(connect()) as client:
        assert client.count(index.collection_name, exact=True).count == 2

    store = open_wikipedia_index(index, config)
    with closing(store.client) as client:
        assert client.count(index.collection_name, exact=True).count == 3
        assert {hit["id"] for hit in store.hybrid_query(QUERY)} == {
            f"wikipedia:unknown:10_chunk_{i}" for i in range(3)
        }

    with closing(open_wikipedia_index(index, config).client):
        assert uploaded == [[0, 1], [2], [2]]


def test_wikipedia_index_checks_ids_even_when_point_count_matches(open_store, resumable_index):
    index, config = resumable_index
    store = open_store(collection_name=index.collection_name)
    with closing(store.client) as client:
        client.upsert(index.collection_name, [PointStruct(id=i, vector=[1.0, 0.0]) for i in range(3)])

    with pytest.raises(ValueError, match="unexpected point IDs"):
        open_wikipedia_index(index, config)


def test_wikipedia_index_rejects_incompatible_vectors(open_store, resumable_index):
    index, config = resumable_index
    with closing(qdrant_store.QdrantClient()) as client:
        client.create_collection(index.collection_name, vectors_config=VectorParams(size=3, distance=Distance.COSINE))

    with pytest.raises(ValueError, match="incompatible vector configuration"):
        open_wikipedia_index(index, config)


def test_wikipedia_index_detects_incomplete_acknowledged_write(open_store, resumable_index, monkeypatch):
    index, config = resumable_index
    connect = qdrant_store.QdrantClient

    def connect_with_incomplete_upload(**kwargs):
        client = connect(**kwargs)
        upsert = client.upsert

        def upload(**kwargs):
            kwargs["points"] = kwargs["points"][:-1]
            return upsert(**kwargs)

        client.upsert = upload
        return client

    monkeypatch.setattr(qdrant_store, "QdrantClient", connect_with_incomplete_upload)
    with pytest.raises(RuntimeError, match="expected 3 points.*found 2"):
        open_wikipedia_index(index, config)

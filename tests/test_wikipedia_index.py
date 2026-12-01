from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from qdrant_client import QdrantClient

from src.config import ExperimentConfig
from src.data import wikipedia_index
from src.data.wikipedia_chunks import wikipedia_chunks
from src.retrieval import qdrant_store


class Snapshot(list):
    info = SimpleNamespace(config_name="20231101.ar")


ARTICLES = Snapshot([
    {"id": "10", "title": "القاهرة", "url": "https://example.test/cairo", "text": "القاهرة عاصمة مصر"},
    {"id": "20", "title": "أسوان", "url": "https://example.test/aswan", "text": "أسوان مدينة مصرية"},
])


def test_query_settings_share_the_same_index():
    config = ExperimentConfig(embedding_revision="a" * 40)
    index = wikipedia_index.prepare_wikipedia_index(ARTICLES, config)
    dense_config = config.model_copy(update={"retriever_type": "dense", "top_k": 5, "llm_model": "other"})

    assert wikipedia_index.prepare_wikipedia_index(ARTICLES, dense_config) == index
    assert index.collection_name == f"{config.qdrant_collection_name}-{index.fingerprint}"
    assert index.fingerprint == "0271e0198b8787ff6598a03e6b37fc1300ed536122f46d89009482bd7f871743"


@pytest.mark.parametrize("change", ["subset", "article", "size", "overlap", "strategy", "model", "revision", "format", "preprocess"])
def test_index_inputs_change_the_collection(monkeypatch, change):
    config = ExperimentConfig(embedding_revision="a" * 40)
    original = wikipedia_index.prepare_wikipedia_index(ARTICLES, config)
    wiki = ARTICLES
    if change == "subset":
        wiki = Snapshot(ARTICLES[:1])
    elif change == "article":
        wiki = Snapshot([{**ARTICLES[0], "text": "القَاهرة عاصمة مصر"}, ARTICLES[1]])
    elif change == "size":
        config.chunk_size += 1
    elif change == "overlap":
        config.chunk_overlap += 1
    elif change == "strategy":
        config.chunk_strategy = "sentence"
    elif change == "model":
        config.embedding_model = "other/encoder"
    elif change == "revision":
        config.embedding_revision = "b" * 40
    elif change == "format":
        monkeypatch.setattr(wikipedia_index, "EMBEDDING_INPUT_FORMAT", "changed")
    elif change == "preprocess":
        monkeypatch.setattr(wikipedia_index, "PREPROCESSING_FORMAT", "changed")

    assert wikipedia_index.prepare_wikipedia_index(wiki, config).collection_name != original.collection_name


def test_index_strategy_changes_passages_and_preserves_source_metadata(monkeypatch):
    capital = "القَاهرة عاصمة مصر."
    city = "القاهرة مدينة كبيرة؟"
    aswan = "أسوان مدينة مصرية."
    short = "قديم."
    source = f"== الموقع ==\n{capital} {city} {aswan}\n\n{aswan}\n== التاريخ ==\n{short}"
    article = {**ARTICLES[0], "text": source, "revision_id": "42"}
    wiki = Snapshot([article])
    config = ExperimentConfig(embedding_revision="a" * 40)
    encoder = Mock()
    encoder.encode.return_value = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    load_encoder = Mock(return_value=encoder)
    monkeypatch.setattr("sentence_transformers.SentenceTransformer", load_encoder)

    fixed = wikipedia_index.prepare_wikipedia_index(wiki, config)
    sentence = wikipedia_index.prepare_wikipedia_index(wiki, config.model_copy(update={"chunk_strategy": "sentence"}))
    semantic = wikipedia_index.prepare_wikipedia_index(wiki, config.model_copy(update={"chunk_strategy": "semantic"}))

    assert len({index.fingerprint for index in (fixed, sentence, semantic)}) == 3
    expected_passages = [
        [f"{capital} {city} {aswan}\n\n{aswan}", short],
        [capital, city, aswan, aswan, short],
        [f"{capital} {city}", aswan, aswan, short],
    ]
    for index, expected in zip((fixed, sentence, semantic), expected_passages, strict=True):
        assert [chunk.provenance["original_text"] for chunk in index.chunks] == expected
        assert [chunk.chunk_index for chunk in index.chunks] == list(range(len(expected)))
        starts = []
        for chunk in index.chunks:
            metadata = chunk.provenance
            starts.append(metadata["start_char"])
            assert metadata["original_text"] == source[metadata["start_char"]:metadata["end_char"]]
            assert metadata["section"] == ("التاريخ" if metadata["original_text"] == short else "الموقع")
            assert metadata["article_id"] == "10"
            assert metadata["revision_id"] == "42"
            assert metadata["snapshot"] == "20231101.ar"
        assert starts == sorted(set(starts))
    assert "القَاهرة" in semantic.chunks[0].provenance["original_text"]
    assert "القاهرة" in semantic.chunks[0].text
    load_encoder.assert_called_once_with(config.embedding_model, revision=config.embedding_revision)
    encoder.encode.assert_called_once_with([capital, city, aswan], normalize_embeddings=True)


@pytest.mark.parametrize("strategy", ["sentence", "semantic"])
def test_sentence_based_strategies_keep_short_passages_and_bound_long_sentences(strategy):
    source = "قصير! واحد اثنان ثلاثة اربعة خمسة ستة سبعة ثمانية. آخر."
    wiki = Snapshot([{**ARTICLES[0], "text": source}])
    encoder = Mock()
    encoder.encode.side_effect = lambda texts, **kwargs: np.tile([1.0, 0.0], (len(texts), 1))

    chunks = list(wikipedia_chunks(wiki, chunk_size=4, overlap=1, strategy=strategy, encoder=encoder))

    passages = [chunk.provenance["original_text"] for chunk in chunks]
    assert set(source.split()) == {word for passage in passages for word in passage.split()}
    assert all(len(passage.split()) <= 4 for passage in passages)
    assert passages[0] == "قصير!"
    assert "واحد اثنان ثلاثة اربعة" in passages
    assert "اربعة خمسة ستة سبعة" in passages
    assert passages[-1].endswith("آخر.")


def test_semantic_index_reuses_prepared_encoder_for_qdrant(monkeypatch):
    config = ExperimentConfig(chunk_strategy="semantic", embedding_revision="a" * 40)
    encoder = Mock()
    encoder.get_embedding_dimension.return_value = 2
    encoder.encode.side_effect = lambda texts, **kwargs: np.tile([1.0, 0.0], (len(texts), 1))
    monkeypatch.setattr("sentence_transformers.SentenceTransformer", Mock(return_value=encoder))
    monkeypatch.setattr(qdrant_store, "SentenceTransformer", Mock(side_effect=AssertionError("encoder reloaded")))

    index = wikipedia_index.prepare_wikipedia_index(ARTICLES, config)
    with closing(QdrantClient(":memory:")) as client:
        monkeypatch.setattr(qdrant_store, "QdrantClient", lambda **kwargs: client)
        store = wikipedia_index.open_wikipedia_index(index, config)
        assert store.model is encoder
        assert client.count(index.collection_name, exact=True).count == len(index.chunks)


def test_hub_branch_is_resolved_and_the_store_loads_that_commit(monkeypatch, tmp_path):
    config = ExperimentConfig(embedding_revision="stable")
    commit = "c" * 40
    download = Mock(return_value=str(tmp_path / "snapshots" / commit / "config.json"))
    monkeypatch.setattr(wikipedia_index, "hf_hub_download", download)
    store = Mock(added_documents=set())
    create = Mock(return_value=store)
    monkeypatch.setattr(qdrant_store, "create_qdrant_store", create)

    index = wikipedia_index.prepare_wikipedia_index(ARTICLES, config)
    assert wikipedia_index.open_wikipedia_index(index, config) is store

    download.assert_called_once_with(config.embedding_model, filename="config.json", revision="stable")
    assert create.call_args.kwargs["model_revision"] == commit
    assert create.call_args.kwargs["collection_name"] == index.collection_name
    store.ensure_chunks.assert_called_once_with(index.chunks)


def test_changing_local_model_files_changes_the_fingerprint(tmp_path):
    weights = tmp_path / "weights"
    weights.write_bytes(b"first")
    config = ExperimentConfig(embedding_model=str(tmp_path))
    before = wikipedia_index.prepare_wikipedia_index(ARTICLES, config)
    weights.write_bytes(b"second")
    after = wikipedia_index.prepare_wikipedia_index(ARTICLES, config)

    assert before.model_revision is None
    assert before.collection_name != after.collection_name

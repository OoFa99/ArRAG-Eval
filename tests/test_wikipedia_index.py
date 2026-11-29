from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.config import ExperimentConfig
from src.data import wikipedia_index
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


@pytest.mark.parametrize("change", ["subset", "article", "size", "overlap", "model", "revision", "format", "preprocess"])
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
    elif change == "model":
        config.embedding_model = "other/encoder"
    elif change == "revision":
        config.embedding_revision = "b" * 40
    elif change == "format":
        monkeypatch.setattr(wikipedia_index, "EMBEDDING_INPUT_FORMAT", "changed")
    elif change == "preprocess":
        monkeypatch.setattr(wikipedia_index, "PREPROCESSING_FORMAT", "changed")

    assert wikipedia_index.prepare_wikipedia_index(wiki, config).collection_name != original.collection_name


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

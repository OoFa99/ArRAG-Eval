from unittest.mock import Mock

from datasets import Dataset, DatasetDict
import pytest

from scripts.check_startup import check_dataset_cache
from src.data import corpus_download


@pytest.fixture
def cache_roots(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus_download, "PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("ARRAG_DATA_DIR", raising=False)
    return tmp_path / "data_store", tmp_path / "~" / "arrag-eval" / "data"


def arcd_dataset(question):
    return DatasetDict({"validation": Dataset.from_dict({"question": [question]})})


def test_cached_datasets_use_default_and_legacy_paths_without_downloading(cache_roots, monkeypatch):
    default, legacy = cache_roots
    arcd_dataset("default question").save_to_disk(default / "arcd")
    arcd_dataset("legacy question").save_to_disk(legacy / "arcd")
    Dataset.from_dict({"id": ["first", "second"]}).save_to_disk(legacy / "wiki_ar")
    download = Mock(side_effect=AssertionError("An existing cache should be used"))
    monkeypatch.setattr("datasets.load_dataset", download)

    assert list(corpus_download.load_arcd()["validation"]["question"]) == ["default question"]
    assert list(corpus_download.load_wikipedia(corpus_size=1)["id"]) == ["first"]
    assert len(corpus_download.load_wikipedia(corpus_size=10)) == 2
    arcd, wikipedia = check_dataset_cache()
    assert arcd.status == wikipedia.status == "OK"
    assert str(default / "arcd") in arcd.detail
    assert str(legacy / "wiki_ar") in wikipedia.detail
    assert not (default / "wiki_ar").exists()
    download.assert_not_called()


def test_configured_cache_root_is_used_for_downloads_and_reuse(cache_roots, tmp_path, monkeypatch):
    default, legacy = cache_roots
    # Both locations are bypassed when the user explicitly selects a cache root.
    Dataset.from_dict({"id": ["default"]}).save_to_disk(default / "wiki_ar")
    Dataset.from_dict({"id": ["legacy"]}).save_to_disk(legacy / "wiki_ar")
    monkeypatch.setenv("ARRAG_DATA_DIR", "custom-cache")
    monkeypatch.chdir(tmp_path.parent)
    download = Mock(return_value=Dataset.from_dict({"id": ["downloaded", "second"]}))
    monkeypatch.setattr("datasets.load_dataset", download)

    assert list(corpus_download.load_wikipedia(corpus_size=1)["id"]) == ["downloaded"]
    assert len(corpus_download.load_wikipedia(corpus_size=10)) == 2
    download.assert_called_once_with("wikimedia/wikipedia", name="20231101.ar", split="train[:5000]")
    arcd, wikipedia = check_dataset_cache()
    assert arcd.status == "WARN"
    assert wikipedia.status == "OK"
    assert str(tmp_path / "custom-cache" / "wiki_ar") in wikipedia.detail


def test_interrupted_save_leaves_new_cache_retryable(cache_roots, monkeypatch):
    default, _ = cache_roots

    def interrupted_save(staged):
        staged.mkdir()
        (staged / "dataset_dict.json").write_text("partial", encoding="utf-8")
        raise OSError("save interrupted")

    download = Mock(side_effect=[Mock(save_to_disk=interrupted_save), arcd_dataset("saved")])
    monkeypatch.setattr("datasets.load_dataset", download)

    with pytest.raises(OSError, match="save interrupted"):
        corpus_download.load_arcd()

    assert list(default.iterdir()) == []
    assert list(corpus_download.load_arcd()["validation"]["question"]) == ["saved"]
    assert list(corpus_download.load_arcd()["validation"]["question"]) == ["saved"]
    assert download.call_count == 2

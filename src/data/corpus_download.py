import os
from pathlib import Path
from tempfile import TemporaryDirectory

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARCD_CACHE_NAME = "arcd"
WIKIPEDIA_CACHE_NAME = "wiki_ar"


def dataset_cache_path(cache_name: str) -> Path:
    """Resolve the cache location used for reads and first-time downloads."""
    override = os.getenv("ARRAG_DATA_DIR")
    if override:
        return (PROJECT_ROOT / Path(override).expanduser() / cache_name).resolve()

    default = PROJECT_ROOT / "data_store" / cache_name
    legacy = PROJECT_ROOT / "~" / "arrag-eval" / "data" / cache_name
    if not default.exists() and legacy.exists():
        return legacy
    return default


def _load_cached_dataset(cache_name: str, dataset_name: str, **options):
    from datasets import load_dataset, load_from_disk

    path = dataset_cache_path(cache_name)
    if path.exists():
        return load_from_disk(path)

    print(f"Downloading {dataset_name} to {path}...")
    dataset = load_dataset(dataset_name, **options)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / cache_name
        dataset.save_to_disk(staged)
        try:
            staged.rename(path)
        except OSError:
            if not path.is_dir():
                raise
            # A concurrent loader published the dataset while this one was saving it.
            return load_from_disk(path)

    print(f"Dataset saved to {path}.")
    return dataset


def load_arcd():
    """Load ARCD from disk or download it to the cache."""
    return _load_cached_dataset(ARCD_CACHE_NAME, "hsseinmz/arcd")


def load_wikipedia(corpus_size=500):
    """Load Arabic Wikipedia dataset from disk or download and cache it."""
    wiki = _load_cached_dataset(
        WIKIPEDIA_CACHE_NAME, "wikimedia/wikipedia", name="20231101.ar", split="train[:5000]"
    )
    if corpus_size < len(wiki):
        return wiki.select(range(corpus_size))
    return wiki


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    load_arcd()
    load_wikipedia()
    print("✓ All datasets cached locally")

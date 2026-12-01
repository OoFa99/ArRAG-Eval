"""Select a Qdrant collection for the exact inputs used to build an index."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError

from src.chunking.records import IndexedChunk
from src.chunking.strategies import CHUNKING_FORMATS
from src.config import ExperimentConfig
from src.data.wikipedia_chunks import index_wikipedia, wikipedia_chunks
from src.retrieval.embedding_inputs import EmbeddingInputs


# Bump these identifiers when the corresponding index recipe changes.
PREPROCESSING_FORMAT = "arabic-normalization-v1"
EMBEDDING_INPUT_FORMAT = "sentence-transformers-role-prompts-token-budget-l2-v2"


@dataclass(frozen=True)
class WikipediaIndex:
    collection_name: str
    fingerprint: str
    model_name: str
    model_revision: str | None
    chunks: list[IndexedChunk]
    embedding_inputs: EmbeddingInputs = field(repr=False)


def _canonical_json(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _local_model_digest(model_dir: Path) -> str:
    digest = sha256()
    files = sorted(path for path in model_dir.rglob("*") if path.is_file())
    for path in files:
        with path.open("rb") as model_file:
            checksum = file_digest(model_file, "sha256").hexdigest()
        digest.update(_canonical_json((path.relative_to(model_dir).as_posix(), checksum)))
    return digest.hexdigest()


def _hub_commit(model_name: str, revision: str | None) -> str:
    """Resolve a branch or tag through the Hub file cache, including offline hits."""
    if revision and re.fullmatch(r"[0-9a-f]{40}", revision):
        return revision
    try:
        config = hf_hub_download(model_name, filename="config.json", revision=revision)
    except EntryNotFoundError:
        config = hf_hub_download(model_name, filename="modules.json", revision=revision)
    commit = Path(config).parent.name
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"Could not resolve an immutable Hugging Face commit for {model_name!r}")
    return commit


def prepare_wikipedia_index(wiki, config: ExperimentConfig) -> WikipediaIndex:
    model_dir = Path(config.embedding_model)
    if model_dir.is_dir():
        revision = None
        artifact = {"local_files_sha256": _local_model_digest(model_dir)}
    else:
        revision = _hub_commit(config.embedding_model, config.embedding_revision)
        artifact = {"hub_commit": revision}

    from sentence_transformers import SentenceTransformer

    encoder = SentenceTransformer(config.embedding_model, revision=revision)
    embedding_inputs = EmbeddingInputs.resolve(
        encoder, config.embedding_model,
        query_prompt=config.embedding_query_prompt, passage_prompt=config.embedding_passage_prompt,
        max_tokens=config.embedding_max_tokens,
    )

    chunks = list(wikipedia_chunks(
        wiki, chunk_size=config.chunk_size, overlap=config.chunk_overlap,
        strategy=config.chunk_strategy, embedding_inputs=embedding_inputs,
    ))
    digest = sha256(_canonical_json({
        "chunking": CHUNKING_FORMATS[config.chunk_strategy],
        "chunk_size": config.chunk_size,
        "chunk_overlap": config.chunk_overlap,
        "preprocessing": PREPROCESSING_FORMAT,
        "embedding_model": config.embedding_model,
        "embedding_artifact": artifact,
        "embedding_input": {
            "format": EMBEDDING_INPUT_FORMAT,
            "query_prompt": embedding_inputs.query_prompt,
            "passage_prompt": embedding_inputs.passage_prompt,
            "max_tokens": embedding_inputs.max_tokens,
        },
    }))
    for chunk in chunks:
        digest.update(_canonical_json(asdict(chunk)))

    fingerprint = digest.hexdigest()
    return WikipediaIndex(
        f"{config.qdrant_collection_name}-{fingerprint}", fingerprint,
        config.embedding_model, revision, chunks, embedding_inputs,
    )


def open_wikipedia_index(index: WikipediaIndex, config: ExperimentConfig):
    from src.retrieval.qdrant_store import create_qdrant_store

    print(f"Using Wikipedia collection: {index.collection_name}")
    store = create_qdrant_store(
        collection_name=index.collection_name,
        model_name=index.model_name,
        model_revision=index.model_revision,
        embedding_inputs=index.embedding_inputs,
        url=config.qdrant_url,
        api_key=config.qdrant_api_key or os.getenv("QDRANT_API_KEY"),
    )
    try:
        index_wikipedia(store, index.chunks)
    except Exception:
        store.client.close()
        raise
    print(f"Wikipedia index ready: {len(index.chunks)} verified chunks")
    return store

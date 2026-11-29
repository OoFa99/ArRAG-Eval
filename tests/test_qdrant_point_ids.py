import json
import os
from pathlib import Path
import subprocess
import sys
from uuid import UUID


INDEX_CHUNKS = """
from contextlib import closing, redirect_stdout
import io
import json
import sys
from types import SimpleNamespace

import numpy as np
from qdrant_client import QdrantClient


class FixedEmbeddings:
    def __init__(self, model_name):
        pass

    def get_embedding_dimension(self):
        return 2

    def encode(self, texts, *, normalize_embeddings):
        return np.tile([1.0, 0.0], (len(texts), 1))


# Index through the real store without loading model weights in the child.
sys.modules["sentence_transformers"] = SimpleNamespace(SentenceTransformer=FixedEmbeddings)
from src.retrieval import qdrant_store

qdrant_store.QdrantClient = lambda **kwargs: QdrantClient(path=sys.argv[1])
with redirect_stdout(io.StringIO()):
    store = qdrant_store.VectorStoreQdrant()
    with closing(store.client) as client:
        store.add_documents(["Cairo", "Alexandria"], "article")
        store.add_documents(["Aswan"], "another_article")
        points, _ = client.scroll(store.collection_name)

print(json.dumps({point.payload["chunk_id"]: point.id for point in points}))
"""


def index_chunks(path, hash_seed):
    result = subprocess.run(
        [sys.executable, "-c", INDEX_CHUNKS, str(path)],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "PYTHONHASHSEED": str(hash_seed)},
        capture_output=True,
        encoding="utf-8",
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_same_chunks_have_identical_point_ids_across_python_processes(tmp_path):
    first = index_chunks(tmp_path / "first", hash_seed=1)
    second = index_chunks(tmp_path / "second", hash_seed=2)

    assert first == second
    assert first.keys() == {"article_chunk_0", "article_chunk_1", "another_article_chunk_0"}
    assert len(set(first.values())) == 3
    assert all(UUID(point_id).version == 5 for point_id in first.values())

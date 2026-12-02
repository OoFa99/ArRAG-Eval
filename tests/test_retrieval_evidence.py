from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.agent import pipeline
from src.agent.ollama_client import OllamaGenerationError, TextGeneration
from src.config import ExperimentConfig
from src.data.preprocessing import preprocess_text
from src.retrieval.evidence import deduplicate_evidence


def passage(chunk_id, article, start, end, *, article_id="10", snapshot="20231101.ar", revision_id="42"):
    original = article[start:end]
    return {
        "id": chunk_id,
        "text": preprocess_text(original),
        "score": 0.7,
        "provenance": {
            "article_id": article_id, "snapshot": snapshot, "revision_id": revision_id,
            "url": f"https://example.test/{article_id}",
            "start_char": start, "end_char": end, "original_text": original,
        },
    }


def test_pipeline_deduplicates_context_before_sufficiency_and_generation(monkeypatch):
    shared = "القاهرة عاصمة مصر، وتقع على ضفاف النيل، وهي من أكبر المدن العربية من حيث عدد السكان."
    tail = "تأسست عام 969."
    article = f"{shared} {tail}"
    first = passage("first", article, 0, len(shared))
    duplicate_text = passage("different-id", shared, 0, len(shared), article_id="11")
    contained = passage("contained", article, 0, shared.index("،"))
    shifted = passage("shifted", article, article.index("عاصمة"), len(article))
    related = {"id": "legacy", "text": "تضم القاهرة أحياء تاريخية", "score": 0.5}
    store = Mock()
    store.hybrid_query_with_counts.side_effect = [
        ([first, duplicate_text], 2, 1),
        ([first, contained, shifted, related], 4, 0),
    ]
    sufficiency = Mock(return_value={"is_sufficient": True, "missing_info": "nothing"})
    generate = Mock(return_value=TextGeneration("القاهرة عاصمة مصر وتأسست عام 969.", prompt_tokens=132))
    monkeypatch.setattr(pipeline, "decompose_query", Mock(return_value=["أين تقع القاهرة؟", "متى تأسست؟"]))
    monkeypatch.setattr(pipeline, "generate_json", sufficiency)
    monkeypatch.setattr(pipeline, "get_client", Mock(return_value=SimpleNamespace(generate_with_usage=generate)))

    result = pipeline.ArRAGPipeline(ExperimentConfig(agentic=True), store).run("أين تقع القاهرة ومتى تأسست؟")

    chunks = result["retrieved_chunks"]
    assert [chunk["id"] for chunk in chunks] == ["first", "shifted", "legacy"]
    assert result["retrieval_stats"] == {
        "candidates_per_sub_query": [2, 4],
        "candidates_before_fusion": [{"dense": 2, "bm25": 1}, {"dense": 4, "bm25": 0}],
        "context_passages": 3,
        "prompt_tokens": 132,
    }
    assert chunks[0] == first
    assert chunks[1]["text"] == preprocess_text(tail)
    assert chunks[1]["provenance"] == {
        **shifted["provenance"], "start_char": article.index(tail), "original_text": tail,
    }
    assert shifted["provenance"]["original_text"] != tail
    assert contained["text"] in first["text"]
    for call in (sufficiency, generate):
        prompt = call.call_args.kwargs["prompt"]
        assert prompt.count(first["text"]) == 1
        assert preprocess_text(tail) in prompt


def test_generation_failure_keeps_retrieval_counts_and_leaves_prompt_tokens_unknown(monkeypatch):
    store = Mock(spec=["hybrid_query"])
    store.hybrid_query.return_value = [{"id": "cairo", "text": "القاهرة عاصمة مصر", "score": 1.0}]
    generate = Mock(side_effect=OllamaGenerationError("No answer"))
    monkeypatch.setattr(pipeline, "get_client", Mock(return_value=SimpleNamespace(generate_with_usage=generate)))

    result = pipeline.ArRAGPipeline(ExperimentConfig(), store).run("ما هي عاصمة مصر؟")

    assert result["answer"] == "Error: Could not generate answer"
    assert result["retrieval_stats"] == {
        "candidates_per_sub_query": [1],
        "candidates_before_fusion": [{"dense": None, "bm25": None}],
        "context_passages": 1,
        "prompt_tokens": None,
    }


@pytest.mark.parametrize(("retriever", "method", "counts"), [
    ("dense", "query", {"dense": 1, "bm25": None}),
    ("bm25", "bm25_query", {"dense": None, "bm25": 1}),
])
def test_single_retriever_reports_only_the_search_it_ran(retriever, method, counts):
    store = Mock(spec=[method])
    lookup = getattr(store, method)
    lookup.return_value = [{"id": "cairo", "text": "القاهرة عاصمة مصر", "score": 1.0}]
    config = ExperimentConfig(retriever_type=retriever)

    result = pipeline.retrieve_node({"sub_queries": ["القاهرة"]}, store, config)

    assert result["candidates_per_sub_query"] == [1]
    assert result["candidates_before_fusion"] == [counts]
    lookup.assert_called_once_with("القاهرة", top_k=config.top_k)


def test_overlaps_are_only_trimmed_when_the_source_text_matches():
    original = "معلومات متطابقة تبدأ هنا وتستمر حتى آخر المقطع الأصلي."
    earlier = passage("earlier", original, 0, len(original))
    extended = original + " ودي فقرة تانية فيها تفاصيل إضافية."
    small_overlap = passage("small", extended, len(original) - 12, len(extended))
    changed = "معلومات مغايرة تبدأ هنا وتستمر حتى آخر المقطع الجديد."
    different_text = passage("changed", changed, 0, len(changed))
    different_revision = passage("new-revision", original + " نهاية", 0, len(original) + 6, revision_id="43")
    different_snapshot = passage("new-snapshot", original + " تفاصيل", 0, len(original) + 7, snapshot="20240101.ar")

    chunks = [earlier, small_overlap, different_text, different_revision, different_snapshot]
    assert deduplicate_evidence(chunks) == chunks


def test_a_range_already_covered_by_two_passages_is_removed():
    source = "القاهرة عاصمة مصر. تأسست المدينة عام 969 ميلادية."
    middle = source.index("تأسست")
    first = passage("first", source, 0, middle)
    second = passage("second", source, middle, len(source))
    covered = passage("covered", source, 3, len(source) - 2)

    assert deduplicate_evidence([first, second, covered]) == [first, second]


def test_trimming_preserves_the_whole_word_at_the_boundary():
    source = "القاهرة عاصمة مصر، وتقع على ضفاف النيل وتضم أحياء تاريخية عديدة. تأسست عام 969 ميلادية."
    year_start = source.index("969")
    first = passage("first", source, 0, year_start + 2)
    next_chunk = passage("next", source, source.index("عاصمة"), len(source))

    _, second = deduplicate_evidence([first, next_chunk])

    assert second["text"] == "969 ميلادية."
    assert second["provenance"]["start_char"] == year_start

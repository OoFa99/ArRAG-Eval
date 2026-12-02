import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.agent import ollama_client
from src.agent.decomposer import decompose_query
from src.agent.pipeline import ArRAGPipeline
from src.config import ExperimentConfig
from src.evaluation.judge import LLMJudge


CUSTOM_HOST = "http://ollama.example.test:11500"
CUSTOM_MODEL = "test-model:custom"
QUESTION = "أين تقع القاهرة ومتى تأسست؟"
SUB_QUERIES = ["أين تقع القاهرة؟", "متى تأسست القاهرة؟"]


@pytest.fixture
def ollama_api(monkeypatch):
    api = Mock()
    api.list.return_value = SimpleNamespace(
        models=[SimpleNamespace(model=CUSTOM_MODEL), SimpleNamespace(model=ollama_client.DEFAULT_MODEL)]
    )
    factory = Mock(return_value=api)
    monkeypatch.setattr(ollama_client.ollama, "Client", factory)
    monkeypatch.setattr(ollama_client, "_default_client", None)
    return api, factory


def response(content, **metadata):
    return SimpleNamespace(message=SimpleNamespace(content=content), **metadata)


@pytest.mark.parametrize("usage", [{"prompt_eval_count": 184}, {}], ids=["reports-usage", "omits-usage"])
def test_agentic_pipeline_and_judge_use_configured_ollama_endpoint(ollama_api, usage):
    api, factory = ollama_api
    passage = "تأسست القاهرة عام 969 وتقع في مصر."
    answer = "تقع القاهرة في مصر وتأسست عام 969."
    api.chat.side_effect = [
        response(json.dumps({"sub_queries": SUB_QUERIES})),
        response(json.dumps({"is_sufficient": True, "missing_info": "nothing"})),
        response(answer, **usage),
        response(json.dumps({"supported": True})),
    ]
    config = ExperimentConfig(agentic=True, llm_model=CUSTOM_MODEL, ollama_host=CUSTOM_HOST)
    store = Mock()
    store.hybrid_query_with_counts.return_value = ([{"id": "cairo", "text": passage, "score": 1.0}], 1, 1)

    result = ArRAGPipeline(config, store).run(QUESTION)
    judge = LLMJudge(model=config.llm_model, host=config.ollama_host, language=config.language, use_cache=False)

    assert result["sub_queries"] == SUB_QUERIES
    assert result["answer"] == answer
    assert result["retrieval_stats"] == {
        "candidates_per_sub_query": [1, 1],
        "candidates_before_fusion": [{"dense": 1, "bm25": 1}, {"dense": 1, "bm25": 1}],
        "context_passages": 1,
        "prompt_tokens": usage.get("prompt_eval_count"),
    }
    assert judge.is_claim_supported(result["answer"], result["retrieved_chunks"][0]["text"])

    factory.assert_called_once()
    assert factory.call_args.kwargs["host"] == CUSTOM_HOST
    calls = [call.kwargs for call in api.chat.call_args_list]
    assert [call["model"] for call in calls] == [CUSTOM_MODEL] * 4
    assert [call.get("format") for call in calls] == ["json", "json", None, "json"]


def test_decompose_query_accepts_positional_model_and_uses_default_host(ollama_api):
    api, factory = ollama_api
    api.chat.return_value = response(json.dumps({"sub_queries": SUB_QUERIES}))

    assert decompose_query(QUESTION, "ar", CUSTOM_MODEL, False) == SUB_QUERIES

    assert factory.call_args.kwargs["host"] == ollama_client.DEFAULT_HOST
    assert api.chat.call_args.kwargs["model"] == CUSTOM_MODEL

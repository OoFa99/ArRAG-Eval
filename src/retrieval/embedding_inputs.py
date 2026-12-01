"""Resolve and enforce the text input settings of a Sentence Transformers model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, TYPE_CHECKING

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


EmbeddingRole = Literal["query", "document"]


@dataclass(frozen=True)
class EmbeddingInputs:
    model: SentenceTransformer = field(repr=False, compare=False)
    query_prompt: str
    passage_prompt: str
    max_tokens: int

    @classmethod
    def resolve(
        cls, model: SentenceTransformer, model_name: str, *,
        query_prompt: str | None = None, passage_prompt: str | None = None, max_tokens: int | None = None,
    ) -> EmbeddingInputs:
        prompts = getattr(model, "prompts", {})
        default = prompts.get(getattr(model, "default_prompt_name", None), "")
        model_query = prompts.get("query", default)
        model_passage = next((prompts[key] for key in ("document", "passage", "corpus") if key in prompts), default)
        if model_name.rstrip("/").lower() == "intfloat/multilingual-e5-small":
            model_query = model_query or "query: "
            model_passage = model_passage or "passage: "

        model_limit = getattr(model, "max_seq_length", None)
        limit = model_limit if max_tokens is None else max_tokens
        if limit is None or limit < 1:
            raise ValueError(f"Set embedding_max_tokens for {model_name!r}; the model reports no token limit.")
        if max_tokens is not None and model_limit and max_tokens > model_limit:
            raise ValueError(f"embedding_max_tokens ({max_tokens}) exceeds the model limit ({model_limit}).")

        return cls(
            model,
            model_query if query_prompt is None else query_prompt,
            model_passage if passage_prompt is None else passage_prompt,
            limit,
        )

    def count_tokens(self, texts: list[str], role: EmbeddingRole) -> list[int]:
        prompt = self.query_prompt if role == "query" else self.passage_prompt
        if hasattr(self.model, "preprocess"):
            inputs = self.model.preprocess(
                texts, prompt=prompt, task=role,
                processing_kwargs={"text": {"truncation": False, "padding": True, "verbose": False}},
            )
            return inputs["attention_mask"].sum(dim=1).tolist()

        # Older Sentence Transformers text encoders expose the tokenizer directly.
        inputs = self.model.tokenizer(
            [prompt + text for text in texts], add_special_tokens=True, truncation=False, verbose=False,
        )
        return [len(ids) for ids in inputs["input_ids"]]

    def encode(self, texts: list[str], role: EmbeddingRole):
        if any(count > self.max_tokens for count in self.count_tokens(texts, role)):
            raise ValueError(f"Embedding {role} input exceeds the {self.max_tokens}-token limit.")

        prompt = self.query_prompt if role == "query" else self.passage_prompt
        method = "encode_query" if role == "query" else "encode_document"
        encode = getattr(self.model, method, self.model.encode)
        return encode(texts, prompt=prompt, normalize_embeddings=True)

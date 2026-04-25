"""Thin wrapper around llama-cpp-python with a per-tag model cache."""

from __future__ import annotations

from typing import Iterator

from twine import store
from twine.registry import resolve


_CACHE: dict[str, "Llama"] = {}  # type: ignore[name-defined]


def load(tag: str):
    if tag in _CACHE:
        return _CACHE[tag]

    from llama_cpp import Llama  # imported lazily to keep CLI startup fast

    spec = resolve(tag)
    path = store.pull(tag)  # no-op if already present
    llm = Llama(
        model_path=str(path),
        n_ctx=spec.context,
        n_threads=None,  # let llama.cpp pick
        verbose=False,
    )
    _CACHE[tag] = llm
    return llm


def chat_stream(tag: str, messages: list[dict], **opts) -> Iterator[str]:
    """Yield content deltas from a chat completion."""
    llm = load(tag)
    for chunk in llm.create_chat_completion(messages=messages, stream=True, **opts):
        delta = chunk["choices"][0].get("delta", {}).get("content")
        if delta:
            yield delta


def generate_stream(tag: str, prompt: str, **opts) -> Iterator[str]:
    """Yield text deltas from a raw completion."""
    llm = load(tag)
    for chunk in llm.create_completion(prompt=prompt, stream=True, **opts):
        text = chunk["choices"][0].get("text")
        if text:
            yield text

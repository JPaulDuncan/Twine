"""Catalog of supported Qwen models and their GGUF artifacts on Hugging Face."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    tag: str
    repo: str
    filename: str
    context: int = 8192


REGISTRY: dict[str, ModelSpec] = {
    spec.tag: spec
    for spec in [
        ModelSpec(
            tag="qwen2.5:0.5b",
            repo="Qwen/Qwen2.5-0.5B-Instruct-GGUF",
            filename="qwen2.5-0.5b-instruct-q4_k_m.gguf",
        ),
        ModelSpec(
            tag="qwen2.5:1.5b",
            repo="Qwen/Qwen2.5-1.5B-Instruct-GGUF",
            filename="qwen2.5-1.5b-instruct-q4_k_m.gguf",
        ),
        ModelSpec(
            tag="qwen2.5:3b",
            repo="Qwen/Qwen2.5-3B-Instruct-GGUF",
            filename="qwen2.5-3b-instruct-q4_k_m.gguf",
        ),
        ModelSpec(
            tag="qwen2.5:7b",
            repo="Qwen/Qwen2.5-7B-Instruct-GGUF",
            filename="qwen2.5-7b-instruct-q4_k_m.gguf",
        ),
    ]
}

DEFAULT_MODEL = "qwen2.5:0.5b"


def resolve(tag: str) -> ModelSpec:
    if tag not in REGISTRY:
        known = ", ".join(REGISTRY)
        raise KeyError(f"unknown model {tag!r}; known: {known}")
    return REGISTRY[tag]


def hf_url(spec: ModelSpec) -> str:
    return f"https://huggingface.co/{spec.repo}/resolve/main/{spec.filename}"

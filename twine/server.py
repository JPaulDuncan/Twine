"""Ollama-compatible HTTP API.

Implements the small subset of endpoints most clients depend on:

  POST /api/chat       streaming NDJSON chat completion
  POST /api/generate   streaming NDJSON text completion
  GET  /api/tags       list locally available models
  POST /api/pull       download a model
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Iterator

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from twine import store
from twine.registry import DEFAULT_MODEL


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ndjson(chunks: Iterator[dict]) -> StreamingResponse:
    def gen():
        for c in chunks:
            yield json.dumps(c) + "\n"
    return StreamingResponse(gen(), media_type="application/x-ndjson")


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = DEFAULT_MODEL
    messages: list[ChatMessage]
    stream: bool = True
    options: dict = {}


class GenerateRequest(BaseModel):
    model: str = DEFAULT_MODEL
    prompt: str
    stream: bool = True
    options: dict = {}


class PullRequest(BaseModel):
    name: str


def create_app() -> FastAPI:
    from twine import runtime  # lazy: avoids importing llama_cpp until first use

    app = FastAPI(title="twine", version="0.1.0")

    @app.get("/api/tags")
    def tags():
        return {
            "models": [
                {"name": tag, "size": size, "modified_at": _now()}
                for tag, size in store.list_local()
            ]
        }

    @app.post("/api/pull")
    def pull(req: PullRequest):
        path = store.pull(req.name)
        return {"status": "success", "path": str(path)}

    @app.post("/api/chat")
    def chat(req: ChatRequest):
        msgs = [m.model_dump() for m in req.messages]

        def stream() -> Iterator[dict]:
            buf: list[str] = []
            for delta in runtime.chat_stream(req.model, msgs, **req.options):
                buf.append(delta)
                yield {
                    "model": req.model,
                    "created_at": _now(),
                    "message": {"role": "assistant", "content": delta},
                    "done": False,
                }
            yield {
                "model": req.model,
                "created_at": _now(),
                "message": {"role": "assistant", "content": ""},
                "done": True,
            }

        if req.stream:
            return _ndjson(stream())
        chunks = list(stream())
        return JSONResponse({
            "model": req.model,
            "created_at": _now(),
            "message": {
                "role": "assistant",
                "content": "".join(c["message"]["content"] for c in chunks),
            },
            "done": True,
        })

    @app.post("/api/generate")
    def generate(req: GenerateRequest):
        def stream() -> Iterator[dict]:
            for delta in runtime.generate_stream(req.model, req.prompt, **req.options):
                yield {
                    "model": req.model,
                    "created_at": _now(),
                    "response": delta,
                    "done": False,
                }
            yield {
                "model": req.model,
                "created_at": _now(),
                "response": "",
                "done": True,
            }

        if req.stream:
            return _ndjson(stream())
        chunks = list(stream())
        return JSONResponse({
            "model": req.model,
            "created_at": _now(),
            "response": "".join(c["response"] for c in chunks),
            "done": True,
        })

    return app

# Twine

A tiny, Ollama-style runner for open-source **Qwen 2.5** models. ~300 lines of
Python on top of [`llama.cpp`](https://github.com/ggerganov/llama.cpp) (via
`llama-cpp-python`) — it pulls quantized GGUF weights from Hugging Face, runs
them locally, and exposes an HTTP API that matches Ollama's so existing clients
work unchanged.

## Install

```bash
pip install -e .
```

`llama-cpp-python` ships CPU wheels by default. For GPU acceleration, follow
the project's install matrix (e.g. set `CMAKE_ARGS="-DGGML_CUDA=on"` before
`pip install`).

## Use

```bash
twine pull qwen2.5:0.5b           # download GGUF weights to ~/.twine/models
twine list                        # show what's local
twine run  qwen2.5:0.5b           # interactive chat
twine serve --port 11434          # start the HTTP API (Ollama's default port)
```

Available tags: `qwen2.5:0.5b`, `qwen2.5:1.5b`, `qwen2.5:3b`, `qwen2.5:7b`.

## HTTP API

Drop-in for the most common Ollama endpoints:

```bash
curl http://127.0.0.1:11434/api/chat -d '{
  "model": "qwen2.5:0.5b",
  "messages": [{"role": "user", "content": "what is twine?"}]
}'
```

Endpoints:

| Method | Path           | Description                                |
|--------|----------------|--------------------------------------------|
| POST   | `/api/chat`    | streaming NDJSON chat completion           |
| POST   | `/api/generate`| streaming NDJSON text completion           |
| GET    | `/api/tags`    | list locally available models              |
| POST   | `/api/pull`    | download a model                           |

## Layout

```
twine/
├── registry.py   # tag -> Hugging Face GGUF artifact
├── store.py      # download + ~/.twine/models layout
├── runtime.py    # llama.cpp wrapper, cached per tag
├── server.py     # FastAPI app implementing the Ollama subset
└── cli.py        # `twine pull|list|run|serve`
```

## Adding more models

Edit `twine/registry.py` and add a `ModelSpec` pointing at any GGUF file on
Hugging Face. Anything `llama.cpp` can load will work — the runtime is generic;
only the catalog is Qwen-shaped today.

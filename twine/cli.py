"""Command-line entry point for twine."""

from __future__ import annotations

import argparse
import sys

from twine import store
from twine.registry import DEFAULT_MODEL, REGISTRY


def cmd_pull(args: argparse.Namespace) -> int:
    store.pull(args.model)
    return 0


def cmd_list(_: argparse.Namespace) -> int:
    rows = store.list_local()
    if not rows:
        print("(no models pulled; try `twine pull qwen2.5:0.5b`)")
        return 0
    width = max(len(tag) for tag, _ in rows)
    for tag, size in rows:
        print(f"{tag.ljust(width)}  {size >> 20} MiB")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from twine.runtime import chat_stream

    system = args.system or "You are a helpful assistant."
    history: list[dict] = [{"role": "system", "content": system}]
    print(f"twine: chatting with {args.model}.  Ctrl-D or /exit to quit.")
    while True:
        try:
            user = input(">>> ").strip()
        except EOFError:
            print()
            return 0
        if user in {"/exit", "/quit"}:
            return 0
        if not user:
            continue
        history.append({"role": "user", "content": user})
        reply = []
        for delta in chat_stream(args.model, history, temperature=args.temperature):
            sys.stdout.write(delta)
            sys.stdout.flush()
            reply.append(delta)
        sys.stdout.write("\n")
        history.append({"role": "assistant", "content": "".join(reply)})


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from twine.server import create_app

    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="twine", description="Lightweight Qwen runner.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_pull = sub.add_parser("pull", help="download a model")
    p_pull.add_argument("model", choices=list(REGISTRY))
    p_pull.set_defaults(func=cmd_pull)

    p_list = sub.add_parser("list", help="list locally available models")
    p_list.set_defaults(func=cmd_list)

    p_run = sub.add_parser("run", help="interactive chat in the terminal")
    p_run.add_argument("model", nargs="?", default=DEFAULT_MODEL, choices=list(REGISTRY))
    p_run.add_argument("--system", help="system prompt")
    p_run.add_argument("--temperature", type=float, default=0.7)
    p_run.set_defaults(func=cmd_run)

    p_serve = sub.add_parser("serve", help="start the HTTP API server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=11434)  # ollama's default
    p_serve.set_defaults(func=cmd_serve)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

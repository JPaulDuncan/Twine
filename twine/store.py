"""Local model storage: download GGUF files to ~/.twine/models and look them up."""

from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

from twine.registry import ModelSpec, hf_url, resolve


def root() -> Path:
    base = os.environ.get("TWINE_HOME") or str(Path.home() / ".twine")
    path = Path(base) / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def model_path(spec: ModelSpec) -> Path:
    return root() / spec.tag.replace(":", "_") / spec.filename


def is_present(tag: str) -> bool:
    return model_path(resolve(tag)).exists()


def list_local() -> list[tuple[str, int]]:
    """Return [(tag, size_bytes), ...] for tags whose GGUF is on disk."""
    out: list[tuple[str, int]] = []
    for tag in (resolve(t) for t in _known_tags()):
        p = model_path(tag)
        if p.exists():
            out.append((tag.tag, p.stat().st_size))
    return out


def _known_tags() -> list[str]:
    from twine.registry import REGISTRY
    return list(REGISTRY)


def pull(tag: str) -> Path:
    spec = resolve(tag)
    dest = model_path(spec)
    if dest.exists():
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    url = hf_url(spec)

    print(f"pulling {tag} from {url}", file=sys.stderr)
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        chunk = 1 << 20  # 1 MiB
        while True:
            buf = r.read(chunk)
            if not buf:
                break
            f.write(buf)
            done += len(buf)
            if total:
                pct = done * 100 // total
                print(f"\r  {pct:3d}%  {done >> 20} / {total >> 20} MiB",
                      end="", file=sys.stderr, flush=True)
        print("", file=sys.stderr)
    tmp.rename(dest)
    return dest

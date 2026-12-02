"""On-disk state: per-bookmark JSON, content-addressed media, cached embeddings.

Every write is atomic (temp file + rename), so an interrupted run never leaves a
half-written file behind and the next run simply continues.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from .models import Bookmark


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


class Store:
    def __init__(self, root: Path):
        self.root = root
        self.bookmarks_dir = root / "bookmarks"
        self.media_dir = root / "media"
        self.vectors_dir = root / "vectors"
        for d in (self.bookmarks_dir, self.media_dir, self.vectors_dir):
            d.mkdir(parents=True, exist_ok=True)

    # bookmarks

    def _path(self, bookmark_id: str) -> Path:
        if not bookmark_id.isdigit():
            raise ValueError(f"not a tweet id: {bookmark_id!r}")
        return self.bookmarks_dir / f"{bookmark_id}.json"

    def get(self, bookmark_id: str) -> Bookmark | None:
        path = self._path(bookmark_id)
        if not path.exists():
            return None
        return Bookmark.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, bm: Bookmark) -> None:
        atomic_write(self._path(bm.id), bm.model_dump_json(indent=2).encode("utf-8"))

    def all(self) -> list[Bookmark]:
        out = []
        for path in self.bookmarks_dir.glob("*.json"):
            out.append(Bookmark.model_validate_json(path.read_text(encoding="utf-8")))
        out.sort(key=lambda b: (b.rank, b.id))
        return out

    # media

    def put_media(self, data: bytes, ext: str) -> str:
        digest = hashlib.sha256(data).hexdigest()
        name = f"{digest}.{ext}"
        path = self.media_dir / name
        if not path.exists():
            atomic_write(path, data)
        return name

    def media_path(self, name: str) -> Path:
        return self.media_dir / name

    # embeddings (one .npy of token vectors per bookmark, keyed by input hash)

    def get_vectors(self, key: str) -> np.ndarray | None:
        path = self.vectors_dir / f"{key}.npy"
        return np.load(path) if path.exists() else None

    def put_vectors(self, key: str, vectors: np.ndarray) -> None:
        path = self.vectors_dir / f"{key}.npy"
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, vectors.astype(np.float16))
        os.replace(tmp, path)

    # small JSON documents (folder tree, run info)

    def read_json(self, name: str) -> dict | None:
        path = self.root / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def write_json(self, name: str, value: object) -> None:
        atomic_write(self.root / name, json.dumps(value, indent=2, ensure_ascii=False).encode("utf-8"))

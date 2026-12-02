"""Settings, read once from the environment (and ``.env``)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_LLM = "anthropic/claude-haiku-5.5"
DEFAULT_COLBERT = "lightonai/mLateOn"
# Commit of DEFAULT_COLBERT's repository (2026-10-05). Pinned so embeddings stay comparable.
DEFAULT_COLBERT_REVISION = "bbd883ae1fadb563056ff73b1061ae8172a3fcda"


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else default



@dataclass
class Settings:
    cache_dir: Path = Path(".cache")
    out_dir: Path = Path("out")
    openrouter_api_key: str = ""
    llm_model: str = DEFAULT_LLM
    llm_concurrency: int = 8
    fetch_concurrency: int = 8
    colbert_model: str = DEFAULT_COLBERT
    colbert_revision: str | None = DEFAULT_COLBERT_REVISION
    # Tokens per bookmark fed to the encoder, and PyLate token pooling (1 = none).
    doc_tokens: int = 512
    pool_factor: int = 2
    max_bookmarks: int = 0  # 0 = all
    # Folder tree shape.
    leaf_max: int = 18
    leaf_min: int = 3
    max_depth: int = 3
    related_per_note: int = 5
    notebook_name: str = "X Bookmarks"
    fixture: Path | None = None  # offline source (tests, demos)
    device: str = ""  # "" = auto (cuda, mps, else cpu)

    @classmethod
    def load(cls) -> Settings:
        load_dotenv()
        model = os.environ.get("COLBERT_MODEL", "").strip() or DEFAULT_COLBERT
        revision = os.environ.get("COLBERT_REVISION", "").strip() or (
            DEFAULT_COLBERT_REVISION if model == DEFAULT_COLBERT else None
        )
        fixture = os.environ.get("TBM_FIXTURE", "").strip()
        return cls(
            cache_dir=Path(os.environ.get("TBM_CACHE_DIR", ".cache")),
            out_dir=Path(os.environ.get("TBM_OUT_DIR", "out")),
            openrouter_api_key=os.environ.get("OPENROUTER_API_KEY", "").strip(),
            llm_model=os.environ.get("LLM_MODEL", "").strip() or DEFAULT_LLM,
            llm_concurrency=_int("LLM_CONCURRENCY", 8),
            fetch_concurrency=_int("FETCH_CONCURRENCY", 8),
            colbert_model=model,
            colbert_revision=revision,
            doc_tokens=_int("COLBERT_DOC_TOKENS", 512),
            pool_factor=_int("COLBERT_POOL_FACTOR", 2),
            max_bookmarks=_int("MAX_BOOKMARKS", 0),
            leaf_max=_int("FOLDER_MAX_NOTES", 18),
            leaf_min=_int("FOLDER_MIN_NOTES", 3),
            max_depth=_int("FOLDER_MAX_DEPTH", 3),
            related_per_note=_int("RELATED_PER_NOTE", 5),
            notebook_name=os.environ.get("NOTEBOOK_NAME", "").strip() or "X Bookmarks",
            fixture=Path(fixture) if fixture else None,
            device=os.environ.get("COLBERT_DEVICE", "").strip(),
        )

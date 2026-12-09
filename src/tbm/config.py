"""Settings, read once from the environment (and ``.env``)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_LLM = "anthropic/claude-haiku-5.5"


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
    max_bookmarks: int = 0  # 0 = all
    threads: str = "likely"  # which posts' conversations to ask X for: likely | all | off
    folder_max: int = 30  # a folder with more bookmarks than this gets subfolders
    notebook_name: str = "X Bookmarks"
    fixture: Path | None = None  # offline source (tests, demos)
    tags_file: Path = Path("tags.toml")  # your manual kinds/places/topics (see tags.py)

    @classmethod
    def load(cls) -> Settings:
        load_dotenv()
        fixture = os.environ.get("TBM_FIXTURE", "").strip()
        llm_model = os.environ.get("LLM_MODEL", "").strip() or DEFAULT_LLM
        return cls(
            cache_dir=Path(os.environ.get("TBM_CACHE_DIR", ".cache")),
            out_dir=Path(os.environ.get("TBM_OUT_DIR", "out")),
            openrouter_api_key=os.environ.get("OPENROUTER_API_KEY", "").strip(),
            llm_model=llm_model,
            # Free models allow 20 requests/min: stay well under it.
            llm_concurrency=_int("LLM_CONCURRENCY", 2 if llm_model.endswith(":free") else 8),
            fetch_concurrency=_int("FETCH_CONCURRENCY", 8),
            max_bookmarks=_int("MAX_BOOKMARKS", 0),
            threads=(os.environ.get("THREADS", "").strip().lower() or "likely")
            if os.environ.get("THREADS", "").strip().lower() in ("", "likely", "all", "off")
            else "likely",
            folder_max=_int("FOLDER_MAX_NOTES", 30),
            notebook_name=os.environ.get("NOTEBOOK_NAME", "").strip() or "X Bookmarks",
            fixture=Path(fixture) if fixture else None,
            tags_file=Path(os.environ.get("TBM_TAGS_FILE", "tags.toml")),
        )

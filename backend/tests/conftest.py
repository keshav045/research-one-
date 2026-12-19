"""Keep test collection and execution independent of local credentials and history."""

import os
import tempfile
from pathlib import Path

import pytest


def pytest_configure(config):
    # Set these before importing backend.config. Empty keys prevent .env fallback.
    env = pytest.MonkeyPatch()
    config.add_cleanup(env.undo)
    for name in (
        "OPENAI_API_KEY", "GEMINI_API_KEY", "QWEN_API_KEY", "SEMANTIC_SCHOLAR_API_KEY",
        "OPENALEX_API_KEY", "OPENALEX_EMAIL", "LANGSMITH_API_KEY", "LANGCHAIN_API_KEY",
    ):
        env.setenv(name, "")
    env.setenv("LANGSMITH_TRACING", "false")
    env.setenv("LANGCHAIN_TRACING_V2", "false")
    env.setenv("LLM_PROVIDER", "openai")
    env.setenv("LLM_FALLBACK_LOCAL", "false")
    env.setenv("EMBEDDING_BACKEND", "local")
    # Some tests clear the disk embedding cache and create/delete research jobs.
    storage = tempfile.TemporaryDirectory(prefix="researchlens-tests-", ignore_cleanup_errors=True)
    config.add_cleanup(storage.cleanup)
    root = Path(storage.name)
    env.setenv("DATABASE_URL", f"sqlite:///{root.as_posix()}/test.db")
    env.setenv("PDF_CACHE_DIR", str(root / "pdfs"))

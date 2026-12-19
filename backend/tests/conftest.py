"""Test configuration.

Environment variables take precedence over backend/.env, so setting them here,
before the application is imported, makes the suite hermetic: it never reads or
writes the developer's real database, vector store or uploads, and never calls
a hosted or local LLM.
"""
import os
import shutil
import tempfile

import pytest
from fastapi.testclient import TestClient

_TEST_DATA_DIR = tempfile.mkdtemp(prefix="metis-tests-")

os.environ.update({
    "DATABASE_URL": f"sqlite+aiosqlite:///{os.path.join(_TEST_DATA_DIR, 'metis.db')}",
    "CHROMA_PERSIST_DIR": os.path.join(_TEST_DATA_DIR, "chroma"),
    "UPLOAD_DIR": os.path.join(_TEST_DATA_DIR, "uploads"),
    "OPENAI_API_KEY": "",
    "GROQ_API_KEY": "",
    "ENABLE_OLLAMA": "false",
    "MAX_CHUNKS_PER_DOCUMENT": "0",
})


@pytest.fixture(scope="session")
def client():
    """Application client with lifespan events run, so tables are created."""
    from app.main import app

    with TestClient(app) as test_client:
        yield test_client


def pytest_sessionfinish(session, exitstatus):
    shutil.rmtree(_TEST_DATA_DIR, ignore_errors=True)

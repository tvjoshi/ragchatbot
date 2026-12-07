"""
Shared fixtures for the backend test suite.

Two layers of tests use these:
- Isolated tests: a FakeAnthropicClient that replays scripted responses, and a
  throwaway ChromaDB built from small sample course files (SAMPLE_COURSES).
- `live` tests: the real backend/chroma_db and the real Claude API. Skipped
  when ANTHROPIC_API_KEY is not set.
"""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from config import config
from vector_store import VectorStore

BACKEND_DIR = Path(__file__).resolve().parent.parent
REAL_CHROMA_PATH = BACKEND_DIR / "chroma_db"


# --------------------------------------------------------------------------
# Sample course data, in the plaintext format document_processor expects
# --------------------------------------------------------------------------

SAMPLE_COURSES = {
    "testing_course.txt": """Course Title: Intro to Software Testing
Course Link: https://example.com/testing
Course Instructor: Ada Tester

Lesson 0: Why Test
Lesson Link: https://example.com/testing/lesson0
Automated tests catch regressions before users do. A regression is a bug that breaks previously working behavior.

Lesson 1: Unit Tests
Lesson Link: https://example.com/testing/lesson1
A unit test checks one small piece of code in isolation. Mocks replace collaborators so the unit can be tested alone.

Lesson 2: Integration Tests
Lesson Link: https://example.com/testing/lesson2
Integration tests check that several components work together correctly, such as a service talking to a real database.
""",
    "cooking_course.txt": """Course Title: Basics of Bread Baking
Course Link: https://example.com/bread
Course Instructor: Paul Baker

Lesson 1: Flour and Water
Lesson Link: https://example.com/bread/lesson1
Bread dough starts with flour and water. Gluten forms when the proteins in flour are hydrated and kneaded.

Lesson 2: Yeast and Proofing
Lesson Link: https://example.com/bread/lesson2
Yeast ferments sugars and produces carbon dioxide, which makes the dough rise during proofing.
""",
}


@pytest.fixture(scope="session")
def sample_docs_dir(tmp_path_factory):
    """A folder containing the sample course .txt files."""
    folder = tmp_path_factory.mktemp("docs")
    for name, text in SAMPLE_COURSES.items():
        (folder / name).write_text(text, encoding="utf-8")
    return folder


@pytest.fixture(scope="session")
def populated_store(tmp_path_factory, sample_docs_dir):
    """A real VectorStore (real ChromaDB + real embeddings) holding only the sample courses."""
    from document_processor import DocumentProcessor

    store = VectorStore(
        str(tmp_path_factory.mktemp("chroma")), config.EMBEDDING_MODEL, max_results=5
    )
    processor = DocumentProcessor(config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    for path in sorted(sample_docs_dir.iterdir()):
        course, chunks = processor.process_course_document(str(path))
        store.add_course_metadata(course)
        store.add_course_content(chunks)
    return store


@pytest.fixture
def test_config(tmp_path):
    """The app's config, but pointed at a fresh empty ChromaDB in a temp folder."""
    from dataclasses import replace

    return replace(
        config, CHROMA_PATH=str(tmp_path / "chroma"), ANTHROPIC_API_KEY="test-key"
    )


# --------------------------------------------------------------------------
# Fake Anthropic client
# --------------------------------------------------------------------------


def text_block(text):
    return SimpleNamespace(type="text", text=text)


def thinking_block(thinking="(model reasoning)"):
    return SimpleNamespace(type="thinking", thinking=thinking, signature="sig")


def tool_use_block(name, tool_input, block_id="toolu_test_1"):
    return SimpleNamespace(type="tool_use", name=name, input=tool_input, id=block_id)


def make_response(*blocks, stop_reason="end_turn"):
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason)


class FakeMessages:
    """Stands in for client.messages: records every create() call and replays scripted responses."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self._responses:
            raise AssertionError(
                f"Unexpected extra messages.create call #{len(self.calls)}"
            )
        return self._responses.pop(0)


class FakeAnthropicClient:
    def __init__(self, responses):
        self.messages = FakeMessages(responses)


# --------------------------------------------------------------------------
# Live-test gating
# --------------------------------------------------------------------------


def pytest_collection_modifyitems(config, items):
    if os.getenv("ANTHROPIC_API_KEY"):
        return
    skip_live = pytest.mark.skip(reason="ANTHROPIC_API_KEY not set")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)


@pytest.fixture(scope="session")
def real_store():
    """Read-only use of the app's real ChromaDB (backend/chroma_db)."""
    if not REAL_CHROMA_PATH.exists():
        pytest.skip("backend/chroma_db does not exist; start the app once to build it")
    return VectorStore(
        str(REAL_CHROMA_PATH), config.EMBEDDING_MODEL, config.MAX_RESULTS
    )


# --------------------------------------------------------------------------
# API test infrastructure
# --------------------------------------------------------------------------
#
# backend/app.py can't be imported in tests: at import time it builds a real
# RAGSystem (ChromaDB + embedding model) and mounts StaticFiles("../frontend"),
# which raises unless the cwd is backend/. So the API tests use a test app that
# mirrors app.py's routes and request/response models, backed by a mock
# RAGSystem. Keep create_test_app in step with app.py when endpoints change.

SAMPLE_SOURCES = [
    {"text": "Intro to Software Testing - Lesson 1", "url": "https://example.com/testing/lesson1"},
    {"text": "Intro to Software Testing - Lesson 2", "url": None},
]

SAMPLE_ANALYTICS = {
    "total_courses": 2,
    "course_titles": ["Intro to Software Testing", "Basics of Bread Baking"],
}

TEST_INDEX_HTML = "<!DOCTYPE html><html><head><title>Course Materials Assistant</title></head><body></body></html>"


def create_test_app(rag_system):
    """Build a FastAPI app with the same API surface as backend/app.py, minus startup indexing and the static mount."""
    from typing import List, Optional

    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import HTMLResponse
    from pydantic import BaseModel

    app = FastAPI(title="Course Materials RAG System (test)")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["*"],
    )

    class QueryRequest(BaseModel):
        query: str
        session_id: Optional[str] = None

    class Source(BaseModel):
        text: str
        url: Optional[str] = None

    class QueryResponse(BaseModel):
        answer: str
        sources: List[Source]
        session_id: str

    class CourseStats(BaseModel):
        total_courses: int
        course_titles: List[str]

    @app.post("/api/query", response_model=QueryResponse)
    async def query_documents(request: QueryRequest):
        try:
            session_id = request.session_id
            if not session_id:
                session_id = rag_system.session_manager.create_session()
            answer, sources = rag_system.query(request.query, session_id)
            return QueryResponse(answer=answer, sources=sources, session_id=session_id)
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.delete("/api/session/{session_id}")
    async def delete_session(session_id: str):
        deleted = rag_system.session_manager.delete_session(session_id)
        return {"deleted": deleted}

    @app.get("/api/courses", response_model=CourseStats)
    async def get_course_stats():
        try:
            analytics = rag_system.get_course_analytics()
            return CourseStats(
                total_courses=analytics["total_courses"],
                course_titles=analytics["course_titles"],
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    # Stands in for the StaticFiles mount, which serves frontend/index.html at "/".
    @app.get("/", response_class=HTMLResponse)
    async def index():
        return TEST_INDEX_HTML

    return app


@pytest.fixture
def mock_rag_system():
    """A MagicMock RAGSystem with a real SessionManager and canned query/analytics results."""
    from unittest.mock import MagicMock

    from session_manager import SessionManager

    rag = MagicMock()
    rag.session_manager = SessionManager(max_history=config.MAX_HISTORY)
    rag.query.return_value = ("Unit tests check one small piece of code.", SAMPLE_SOURCES)
    rag.get_course_analytics.return_value = SAMPLE_ANALYTICS
    return rag


@pytest.fixture
def test_app(mock_rag_system):
    return create_test_app(mock_rag_system)


@pytest.fixture
def client(test_app):
    from fastapi.testclient import TestClient

    with TestClient(test_app) as c:
        yield c

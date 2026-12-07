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

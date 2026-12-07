"""
Tests for CourseSearchTool.execute (backend/search_tools.py).

- TestExecuteWithMockStore: the tool's own logic (argument passing, error and
  empty handling, output formatting, source tracking) with the VectorStore mocked.
- TestExecuteWithRealStore: the tool against a real ChromaDB of sample courses.
- TestExecuteAgainstAppData (live): the tool against the app's real backend/chroma_db.
"""

from unittest.mock import MagicMock

import pytest

from search_tools import CourseSearchTool
from vector_store import SearchResults


def results(docs, metas):
    return SearchResults(documents=docs, metadata=metas, distances=[0.1] * len(docs))


@pytest.fixture
def mock_store():
    store = MagicMock()
    store.get_lesson_link.side_effect = (
        lambda title, n: f"https://example.com/{title}/lesson{n}"
    )
    return store


class TestExecuteWithMockStore:
    def test_passes_all_arguments_to_store_search(self, mock_store):
        mock_store.search.return_value = results([], [])
        CourseSearchTool(mock_store).execute(
            query="mocks", course_name="Testing", lesson_number=1
        )
        mock_store.search.assert_called_once_with(
            query="mocks", course_name="Testing", lesson_number=1
        )

    def test_optional_filters_default_to_none(self, mock_store):
        mock_store.search.return_value = results([], [])
        CourseSearchTool(mock_store).execute(query="mocks")
        mock_store.search.assert_called_once_with(
            query="mocks", course_name=None, lesson_number=None
        )

    def test_returns_store_error_verbatim(self, mock_store):
        mock_store.search.return_value = SearchResults.empty(
            "No course found matching 'Nope'"
        )
        out = CourseSearchTool(mock_store).execute(query="x", course_name="Nope")
        assert out == "No course found matching 'Nope'"

    def test_empty_results_without_filters(self, mock_store):
        mock_store.search.return_value = results([], [])
        assert (
            CourseSearchTool(mock_store).execute(query="x")
            == "No relevant content found."
        )

    def test_empty_results_mentions_course_and_lesson(self, mock_store):
        mock_store.search.return_value = results([], [])
        out = CourseSearchTool(mock_store).execute(
            query="x", course_name="Testing", lesson_number=2
        )
        assert out == "No relevant content found in course 'Testing' in lesson 2."

    def test_empty_results_mentions_lesson_zero(self, mock_store):
        """Lesson 0 is a real lesson number (every course starts at Lesson 0)."""
        mock_store.search.return_value = results([], [])
        out = CourseSearchTool(mock_store).execute(query="x", lesson_number=0)
        assert out == "No relevant content found in lesson 0."

    def test_formats_each_result_with_course_and_lesson_header(self, mock_store):
        mock_store.search.return_value = results(
            ["chunk one", "chunk two"],
            [
                {"course_title": "Testing", "lesson_number": 1},
                {"course_title": "Testing", "lesson_number": 0},
            ],
        )
        out = CourseSearchTool(mock_store).execute(query="x")
        assert (
            out == "[Testing - Lesson 1]\nchunk one\n\n[Testing - Lesson 0]\nchunk two"
        )

    def test_header_omits_lesson_when_chunk_has_none(self, mock_store):
        mock_store.search.return_value = results(
            ["body"], [{"course_title": "Testing"}]
        )
        assert CourseSearchTool(mock_store).execute(query="x") == "[Testing]\nbody"

    def test_records_sources_with_lesson_links(self, mock_store):
        mock_store.search.return_value = results(
            ["a", "b"],
            [
                {"course_title": "Testing", "lesson_number": 1},
                {"course_title": "Testing", "lesson_number": 0},
            ],
        )
        tool = CourseSearchTool(mock_store)
        tool.execute(query="x")
        assert tool.last_sources == [
            {
                "text": "Testing - Lesson 1",
                "url": "https://example.com/Testing/lesson1",
            },
            {
                "text": "Testing - Lesson 0",
                "url": "https://example.com/Testing/lesson0",
            },
        ]

    def test_source_without_lesson_has_no_url(self, mock_store):
        mock_store.search.return_value = results(["a"], [{"course_title": "Testing"}])
        tool = CourseSearchTool(mock_store)
        tool.execute(query="x")
        assert tool.last_sources == [{"text": "Testing", "url": None}]
        mock_store.get_lesson_link.assert_not_called()


class TestExecuteWithRealStore:
    def test_finds_relevant_content(self, populated_store):
        out = CourseSearchTool(populated_store).execute(
            query="what does yeast do to dough"
        )
        assert "carbon dioxide" in out

    def test_partial_course_name_filters_to_that_course(self, populated_store):
        tool = CourseSearchTool(populated_store)
        out = tool.execute(query="what is tested", course_name="Software Testing")
        assert "Basics of Bread Baking" not in out
        assert all(
            s["text"].startswith("Intro to Software Testing") for s in tool.last_sources
        )

    def test_course_and_lesson_filter(self, populated_store):
        tool = CourseSearchTool(populated_store)
        out = tool.execute(query="anything", course_name="Testing", lesson_number=1)
        assert "[Intro to Software Testing - Lesson 1]" in out
        assert "Lesson 0]" not in out and "Lesson 2]" not in out
        assert tool.last_sources[0]["url"] == "https://example.com/testing/lesson1"

    def test_nonexistent_lesson_returns_no_content_message(self, populated_store):
        out = CourseSearchTool(populated_store).execute(
            query="x", course_name="Testing", lesson_number=99
        )
        assert out.startswith("No relevant content found")

    def test_unknown_course_is_reported_not_silently_substituted(self, populated_store):
        """
        A course that isn't in the catalog should produce a 'No course found'
        message, not content from whichever unrelated course is nearest.
        """
        out = CourseSearchTool(populated_store).execute(
            query="what is covered", course_name="Quantum Chromodynamics for Astronauts"
        )
        assert (
            "No course found" in out
        ), f"Got content from another course instead:\n{out[:300]}"


@pytest.mark.live
class TestExecuteAgainstAppData:
    def test_catalog_is_populated(self, real_store):
        assert real_store.get_course_count() > 0

    def test_content_query_returns_results_and_sources(self, real_store):
        tool = CourseSearchTool(real_store)
        out = tool.execute(query="What is MCP?")
        assert not out.startswith("No relevant content"), out
        assert not out.startswith("Search error"), out
        assert tool.last_sources, "Expected sources for a successful search"

    @pytest.mark.parametrize(
        "name, expected",
        [
            ("MCP", "MCP: Build Rich-Context AI Apps with Anthropic"),
            ("mcp server", "MCP: Build Rich-Context AI Apps with Anthropic"),
            ("Chroma", "Advanced Retrieval for AI with Chroma"),
            ("retrieval", "Advanced Retrieval for AI with Chroma"),
            ("computer use", "Building Towards Computer Use with Anthropic"),
            ("prompt compression", "Prompt Compression and Query Optimization"),
        ],
    )
    def test_real_partial_course_names_still_resolve(self, real_store, name, expected):
        assert real_store._resolve_course_name(name) == expected

    @pytest.mark.parametrize(
        "name",
        [
            "Quantum Chromodynamics for Astronauts",
            "bread baking",
            "history of Rome",
            "python",
            "the course",
        ],
    )
    def test_unknown_course_names_are_rejected(self, real_store, name):
        assert real_store._resolve_course_name(name) is None

    def test_content_query_with_course_and_lesson(self, real_store):
        tool = CourseSearchTool(real_store)
        out = tool.execute(query="architecture", course_name="MCP", lesson_number=2)
        assert "Lesson 2]" in out, out[:300]
        assert tool.last_sources[0]["url"], "Lesson link should be resolved"

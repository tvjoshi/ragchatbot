"""
Tests for RAGSystem.query (backend/rag_system.py) on content questions.

- TestContentQueries: a real RAGSystem (real ingestion, ChromaDB, tools,
  ToolManager, SessionManager) over the sample courses, with only the Anthropic
  client faked. This checks the whole pipeline except the model itself.
- TestLiveContentQueries (live): the app's real chroma_db and the real Claude API.
"""

from dataclasses import replace

import pytest
from conftest import (
    REAL_CHROMA_PATH,
    FakeAnthropicClient,
    make_response,
    text_block,
    tool_use_block,
)

from config import config
from rag_system import RAGSystem


@pytest.fixture(scope="module")
def rag(tmp_path_factory, sample_docs_dir):
    cfg = replace(
        config,
        CHROMA_PATH=str(tmp_path_factory.mktemp("rag_chroma")),
        ANTHROPIC_API_KEY="test-key",
    )
    system = RAGSystem(cfg)
    courses, chunks = system.add_course_folder(str(sample_docs_dir))
    assert courses == 2 and chunks > 0
    return system


def script(rag, responses):
    rag.ai_generator.client = FakeAnthropicClient(responses)
    return rag.ai_generator.client.messages


def search_then_answer(tool_input, answer="Answer."):
    return [
        make_response(
            tool_use_block("search_course_content", tool_input), stop_reason="tool_use"
        ),
        make_response(text_block(answer)),
    ]


class TestContentQueries:
    def test_both_tools_are_offered_to_claude(self, rag):
        calls = script(rag, [make_response(text_block("ok"))])
        rag.query("anything")
        names = {t["name"] for t in calls.calls[0]["tools"]}
        assert names == {"search_course_content", "get_course_outline"}

    def test_user_query_is_sent_to_claude(self, rag):
        calls = script(rag, [make_response(text_block("ok"))])
        rag.query("What does yeast do?")
        assert "What does yeast do?" in calls.calls[0]["messages"][0]["content"]

    def test_content_query_runs_search_and_returns_answer(self, rag):
        calls = script(
            rag,
            search_then_answer(
                {"query": "what does yeast do", "course_name": "Bread"},
                answer="Yeast produces carbon dioxide that makes dough rise.",
            ),
        )
        answer, _ = rag.query("What does yeast do in bread?")

        assert answer == "Yeast produces carbon dioxide that makes dough rise."
        tool_result = calls.calls[1]["messages"][2]["content"][0]["content"]
        assert (
            "carbon dioxide" in tool_result
        ), "Search result should contain the relevant chunk"
        assert "[Basics of Bread Baking - Lesson 2]" in tool_result

    def test_content_query_returns_sources_with_lesson_links(self, rag):
        script(
            rag,
            search_then_answer(
                {
                    "query": "unit test mocks",
                    "course_name": "Testing",
                    "lesson_number": 1,
                }
            ),
        )
        _, sources = rag.query("What are mocks for in unit tests?")
        assert sources
        assert sources[0] == {
            "text": "Intro to Software Testing - Lesson 1",
            "url": "https://example.com/testing/lesson1",
        }

    def test_sources_do_not_leak_into_next_query(self, rag):
        script(rag, search_then_answer({"query": "gluten"}))
        rag.query("What is gluten?")
        script(rag, [make_response(text_block("4"))])
        _, sources = rag.query("What is 2 + 2?")
        assert sources == []

    def test_general_question_skips_search(self, rag):
        calls = script(rag, [make_response(text_block("4"))])
        answer, sources = rag.query("What is 2 + 2?")
        assert answer == "4" and sources == []
        assert len(calls.calls) == 1

    def test_no_results_message_reaches_claude(self, rag):
        calls = script(
            rag,
            search_then_answer(
                {"query": "x", "course_name": "Testing", "lesson_number": 42}
            ),
        )
        rag.query("What's in lesson 42 of the testing course?")
        tool_result = calls.calls[1]["messages"][2]["content"][0]["content"]
        assert tool_result.startswith("No relevant content found")

    def test_exchange_is_saved_to_session_history(self, rag):
        script(
            rag,
            search_then_answer({"query": "gluten"}, answer="Hydrated flour proteins."),
        )
        session = rag.session_manager.create_session()
        rag.query("What is gluten?", session_id=session)

        history = rag.session_manager.get_conversation_history(session)
        assert history == "User: What is gluten?\nAssistant: Hydrated flour proteins."

    def test_history_is_sent_on_follow_up_question(self, rag):
        session = rag.session_manager.create_session()
        script(rag, [make_response(text_block("First answer"))])
        rag.query("First question", session_id=session)
        calls = script(rag, [make_response(text_block("Second answer"))])
        rag.query("Second question", session_id=session)
        assert (
            "User: First question\nAssistant: First answer" in calls.calls[0]["system"]
        )

    def test_bad_tool_arguments_do_not_crash_query(self, rag):
        """
        If Claude sends an argument the tool doesn't accept, the query should
        still produce an answer instead of raising (which app.py turns into a 500
        and the UI shows as 'Query failed').
        """
        script(
            rag,
            search_then_answer(
                {"query": "gluten", "course": "Bread"}, answer="Recovered."
            ),
        )
        answer, _ = rag.query("What is gluten?")
        assert answer == "Recovered."


@pytest.mark.live
class TestLiveContentQueries:
    @pytest.fixture(scope="class")
    def live_rag(self):
        if not REAL_CHROMA_PATH.exists():
            pytest.skip("backend/chroma_db does not exist")
        return RAGSystem(replace(config, CHROMA_PATH=str(REAL_CHROMA_PATH)))

    def test_content_question_gets_answer_and_sources(self, live_rag):
        answer, sources = live_rag.query(
            "What is covered in lesson 2 of the MCP course?"
        )
        assert answer.strip(), "Empty answer"
        assert sources, "Expected the search tool to be used and sources returned"

    def test_general_question_gets_answer(self, live_rag):
        answer, sources = live_rag.query("What does the acronym HTTP stand for?")
        assert "transfer protocol" in answer.lower()

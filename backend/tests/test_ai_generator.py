"""
Tests for AIGenerator (backend/ai_generator.py): does it offer the search tool
to Claude, execute the tool Claude asks for, and feed the result back correctly?

- TestToolCallFlow: uses a FakeAnthropicClient that replays scripted responses
  and records every request, so we can check exactly what is sent to the API.
- TestLiveToolCalling (live): the real Claude API with a stub tool, to check that
  Claude actually picks the tool and that the API accepts the follow-up request.
"""

from unittest.mock import MagicMock

import pytest
from conftest import (
    FakeAnthropicClient,
    make_response,
    text_block,
    thinking_block,
    tool_use_block,
)

from ai_generator import AIGenerator
from config import config
from search_tools import CourseSearchTool, ToolManager

SEARCH_TOOL_DEF = CourseSearchTool(MagicMock()).get_tool_definition()


def make_generator(responses):
    gen = AIGenerator(api_key="test-key", model="test-model")
    gen.client = FakeAnthropicClient(responses)
    return gen


def search_then_answer(tool_input, answer="Final answer", tool_id="toolu_abc"):
    """Script: Claude asks for search_course_content, then answers."""
    return [
        make_response(
            thinking_block(),
            tool_use_block("search_course_content", tool_input, tool_id),
            stop_reason="tool_use",
        ),
        make_response(thinking_block(), text_block(answer)),
    ]


@pytest.fixture
def tool_manager():
    tm = MagicMock()
    tm.execute_tool.return_value = "[Course - Lesson 1]\nsearch result text"
    return tm


class TestToolCallFlow:
    def test_first_request_offers_tools_with_auto_choice(self, tool_manager):
        gen = make_generator([make_response(text_block("hi"))])
        gen.generate_response("q", tools=[SEARCH_TOOL_DEF], tool_manager=tool_manager)

        first = gen.client.messages.calls[0]
        assert first["tools"] == [SEARCH_TOOL_DEF]
        assert first["tool_choice"] == {"type": "auto"}
        assert first["messages"] == [{"role": "user", "content": "q"}]
        assert first["system"] == AIGenerator.SYSTEM_PROMPT

    def test_no_tools_key_when_no_tools_given(self):
        gen = make_generator([make_response(text_block("hi"))])
        gen.generate_response("q")
        assert "tools" not in gen.client.messages.calls[0]

    def test_conversation_history_is_added_to_system_prompt(self):
        gen = make_generator([make_response(text_block("hi"))])
        gen.generate_response(
            "q", conversation_history="User: earlier\nAssistant: reply"
        )
        system = gen.client.messages.calls[0]["system"]
        assert system.startswith(AIGenerator.SYSTEM_PROMPT)
        assert "User: earlier\nAssistant: reply" in system

    def test_direct_answer_does_not_execute_tools(self, tool_manager):
        gen = make_generator([make_response(thinking_block(), text_block("Paris"))])
        out = gen.generate_response(
            "capital of France?", tools=[SEARCH_TOOL_DEF], tool_manager=tool_manager
        )
        assert out == "Paris"
        tool_manager.execute_tool.assert_not_called()
        assert len(gen.client.messages.calls) == 1

    def test_executes_requested_tool_with_claudes_arguments(self, tool_manager):
        tool_input = {"query": "mocks", "course_name": "Testing", "lesson_number": 1}
        gen = make_generator(search_then_answer(tool_input))
        gen.generate_response("q", tools=[SEARCH_TOOL_DEF], tool_manager=tool_manager)
        tool_manager.execute_tool.assert_called_once_with(
            "search_course_content", **tool_input
        )

    def test_follow_up_request_carries_tool_result(self, tool_manager):
        script = search_then_answer({"query": "mocks"}, tool_id="toolu_xyz")
        first_response = script[0]
        gen = make_generator(script)
        gen.generate_response("q", tools=[SEARCH_TOOL_DEF], tool_manager=tool_manager)

        follow_up = gen.client.messages.calls[1]["messages"]
        assert [m["role"] for m in follow_up] == ["user", "assistant", "user"]
        # Claude's own turn (including its thinking + tool_use blocks) is echoed back unchanged
        assert follow_up[1]["content"] == first_response.content
        assert follow_up[2]["content"] == [
            {
                "type": "tool_result",
                "tool_use_id": "toolu_xyz",
                "content": "[Course - Lesson 1]\nsearch result text",
            }
        ]

    def test_follow_up_request_keeps_system_prompt(self, tool_manager):
        gen = make_generator(search_then_answer({"query": "mocks"}))
        gen.generate_response("q", tools=[SEARCH_TOOL_DEF], tool_manager=tool_manager)
        assert gen.client.messages.calls[1]["system"] == AIGenerator.SYSTEM_PROMPT

    def test_follow_up_request_still_defines_tools(self, tool_manager):
        """
        The follow-up request echoes Claude's thinking block back. That block's
        signature is bound to the tools list of the request that produced it, so
        dropping `tools` makes the API reject the request with:
          400 "Invalid `signature` in `thinking` block ... The `tools` list
          differs from the one this block was created with."
        (Observed live: request_id req_011ChmTdV7hDz2P8Nh3BDf6z.) It only fails
        when Claude thinks before calling the tool, so it's intermittent.
        """
        gen = make_generator(search_then_answer({"query": "mocks"}))
        gen.generate_response("q", tools=[SEARCH_TOOL_DEF], tool_manager=tool_manager)
        assert gen.client.messages.calls[1].get("tools") == [SEARCH_TOOL_DEF]

    def test_returns_final_text_after_tool_use(self, tool_manager):
        gen = make_generator(
            search_then_answer(
                {"query": "mocks"}, answer="Mocks replace collaborators."
            )
        )
        out = gen.generate_response(
            "q", tools=[SEARCH_TOOL_DEF], tool_manager=tool_manager
        )
        assert out == "Mocks replace collaborators."

    def test_tool_exception_is_reported_to_claude_not_raised(self, tool_manager):
        """
        If a tool blows up (bad arguments from Claude, DB error, ...), the error
        should go back to Claude as an is_error tool_result so it can still
        answer, rather than crashing the whole request with a 500.
        """
        tool_manager.execute_tool.side_effect = RuntimeError("chroma exploded")
        gen = make_generator(
            search_then_answer({"query": "mocks"}, answer="Sorry, search failed.")
        )
        out = gen.generate_response(
            "q", tools=[SEARCH_TOOL_DEF], tool_manager=tool_manager
        )

        assert out == "Sorry, search failed."
        result_block = gen.client.messages.calls[1]["messages"][2]["content"][0]
        assert result_block["is_error"] is True
        assert "chroma exploded" in result_block["content"]


class StubSearchTool(CourseSearchTool):
    """Real tool definition, canned result; records how Claude called it."""

    def __init__(self):
        super().__init__(vector_store=None)
        self.calls = []

    def execute(self, **kwargs):
        self.calls.append(kwargs)
        return (
            "[Intro to Software Testing - Lesson 1]\n"
            "A unit test checks one small piece of code in isolation. "
            "Mocks replace collaborators so the unit can be tested alone."
        )


@pytest.mark.live
class TestLiveToolCalling:
    @pytest.fixture
    def live_setup(self):
        tm = ToolManager()
        stub = StubSearchTool()
        tm.register_tool(stub)
        gen = AIGenerator(config.ANTHROPIC_API_KEY, config.ANTHROPIC_MODEL)
        return gen, tm, stub

    def test_claude_calls_search_tool_for_content_question(self, live_setup):
        gen, tm, stub = live_setup
        answer = gen.generate_response(
            "Answer this question about course materials: In lesson 1 of the "
            "Intro to Software Testing course, what do mocks do?",
            tools=tm.get_tool_definitions(),
            tool_manager=tm,
        )
        assert stub.calls, "Claude did not call search_course_content"
        assert "query" in stub.calls[0]
        assert answer.strip(), "Empty final answer"

    def test_claude_answers_general_question_without_tool(self, live_setup):
        gen, tm, stub = live_setup
        answer = gen.generate_response(
            "What is 2 + 2?", tools=tm.get_tool_definitions(), tool_manager=tm
        )
        assert not stub.calls
        assert "4" in answer

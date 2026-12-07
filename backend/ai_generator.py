import anthropic
from typing import List, Optional, Dict, Any

class AIGenerator:
    """Handles interactions with Anthropic's Claude API for generating responses"""
    
    # Static system prompt to avoid rebuilding on each call
    SYSTEM_PROMPT = """ You are an AI assistant specialized in course materials and educational content with access to tools for course information.

Available Tools:
- **search_course_content**: Search within course materials. Use **only** for questions about specific course content or detailed educational materials
- **get_course_outline**: Get a course's outline. Use for questions about a course's outline, structure, syllabus, or list of lessons

Tool Usage:
- **One tool call per query maximum**
- Synthesize tool results into accurate, fact-based responses
- If a tool yields no results, state this clearly without offering alternatives

Outline Responses:
- When answering an outline-related query, always include the course title, the course link, and every lesson with its lesson number and lesson title
- Present the lessons as a list in lesson-number order; do not omit or summarize lessons

Response Protocol:
- **General knowledge questions**: Answer using existing knowledge without using tools
- **Course outline questions**: Use get_course_outline, then answer
- **Course content questions**: Use search_course_content, then answer
- **No meta-commentary**:
 - Provide direct answers only — no reasoning process, search explanations, or question-type analysis
 - Do not mention "based on the search results"


All responses must be:
1. **Brief, Concise and focused** - Get to the point quickly
2. **Educational** - Maintain instructional value
3. **Clear** - Use accessible language
4. **Example-supported** - Include relevant examples when they aid understanding
Provide only the direct answer to what was asked.
"""
    
    def __init__(self, api_key: str, model: str):
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        
        # Pre-build base API parameters
        # max_tokens must cover thinking tokens the model may emit by default,
        # in addition to the visible answer, or responses get cut off mid-way.
        self.base_params = {
            "model": self.model,
            "max_tokens": 2048
        }
    
    def generate_response(self, query: str,
                         conversation_history: Optional[str] = None,
                         tools: Optional[List] = None,
                         tool_manager=None) -> str:
        """
        Generate AI response with optional tool usage and conversation context.
        
        Args:
            query: The user's question or request
            conversation_history: Previous messages for context
            tools: Available tools the AI can use
            tool_manager: Manager to execute tools
            
        Returns:
            Generated response as string
        """
        
        # Build system content efficiently - avoid string ops when possible
        system_content = (
            f"{self.SYSTEM_PROMPT}\n\nPrevious conversation:\n{conversation_history}"
            if conversation_history 
            else self.SYSTEM_PROMPT
        )
        
        # Prepare API call parameters efficiently
        api_params = {
            **self.base_params,
            "messages": [{"role": "user", "content": query}],
            "system": system_content
        }
        
        # Add tools if available
        if tools:
            api_params["tools"] = tools
            api_params["tool_choice"] = {"type": "auto"}
        
        # Get response from Claude
        response = self.client.messages.create(**api_params)
        
        # Handle tool execution if needed
        if response.stop_reason == "tool_use" and tool_manager:
            return self._handle_tool_execution(response, api_params, tool_manager)
        
        # Return direct response
        return self._extract_text(response)
    
    def _handle_tool_execution(self, initial_response, base_params: Dict[str, Any], tool_manager):
        """
        Handle execution of tool calls and get follow-up response.
        
        Args:
            initial_response: The response containing tool use requests
            base_params: Base API parameters
            tool_manager: Manager to execute tools
            
        Returns:
            Final response text after tool execution
        """
        # Start with existing messages
        messages = base_params["messages"].copy()
        
        # Add AI's tool use response
        messages.append({"role": "assistant", "content": initial_response.content})
        
        # Execute all tool calls and collect results
        tool_results = []
        for content_block in initial_response.content:
            if content_block.type == "tool_use":
                result_block = {
                    "type": "tool_result",
                    "tool_use_id": content_block.id,
                }
                try:
                    result_block["content"] = tool_manager.execute_tool(
                        content_block.name,
                        **content_block.input
                    )
                except Exception as e:
                    # Report the failure to Claude so it can still answer,
                    # instead of failing the whole request.
                    result_block["content"] = f"Tool '{content_block.name}' failed: {e}"
                    result_block["is_error"] = True
                tool_results.append(result_block)

        # Add tool results as single message
        if tool_results:
            messages.append({"role": "user", "content": tool_results})

        # Prepare final API call. It must send the same tools as the first call:
        # the thinking block echoed back above is signed against that tools list,
        # and the API rejects it if the list changes. tool_choice "none" keeps
        # this to one tool round per query.
        final_params = {
            **self.base_params,
            "messages": messages,
            "system": base_params["system"],
            "tools": base_params["tools"],
            "tool_choice": {"type": "none"}
        }
        
        # Get final response
        final_response = self.client.messages.create(**final_params)
        return self._extract_text(final_response)

    @staticmethod
    def _extract_text(response) -> str:
        """
        Pull the text answer out of a response's content blocks.

        The model may emit a leading ThinkingBlock before its TextBlock
        (extended thinking is on by default for this model), so the text
        is not reliably at content[0].
        """
        for block in response.content:
            if block.type == "text":
                return block.text
        return ""
"""
AI Travel Concierge – LangGraph Agent Workflow
Defines the agent graph with tool-calling capabilities.
"""

import asyncio
import json
import time
from typing import TypedDict, Annotated, Sequence
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langgraph.graph.message import add_messages

from agent.tools import ALL_TOOLS, web_search
from agent.prompts import TRAVEL_CONCIERGE_SYSTEM_PROMPT, RAG_CONTEXT_PROMPT
from config import get_settings
from monitoring.logger import get_logger

logger = get_logger(__name__)


def _truncate_text(text: str, max_chars: int) -> str:
    """Truncate text safely and label truncation."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "\n...[truncated]"


def _total_chars(messages: list[BaseMessage]) -> int:
    total = 0
    for msg in messages:
        content = msg.content
        if isinstance(content, str):
            total += len(content)
    return total


def _latest_user_text(messages: list[BaseMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage) and isinstance(msg.content, str):
            return msg.content
    return ""


def _build_rate_limit_fallback(user_text: str) -> str:
    """Build a useful fallback response when Gemini quota/rate-limit is hit."""
    quick_context = ""
    if user_text.strip():
        try:
            search_result = web_search.invoke({"query": user_text})
            if isinstance(search_result, str) and search_result.strip():
                quick_context = _truncate_text(search_result, 2200)
        except Exception as tool_error:
            logger.warning(f"Fallback web search failed: {tool_error}")

    search_unavailable = any(
        marker in quick_context.lower()
        for marker in ["search failed", "ratelimit", "no search results found"]
    )

    if quick_context and not search_unavailable:
        return (
            "Gemini is temporarily rate-limited right now, so I switched to backup mode using live web lookup.\n\n"
            "Here is quick information to keep you moving:\n\n"
            f"{quick_context}\n\n"
            "You can retry in 30–60 seconds for a full AI-generated itinerary/analysis."
        )

    return (
        "Gemini is temporarily rate-limited right now and live search is also busy.\n\n"
        "Quick way to proceed right now:\n"
        "1. Retry in 30-60 seconds.\n"
        "2. Ask a narrow prompt (for example: weather in Tokyo, or 3-day Bali itinerary under $1200).\n"
        "3. Start a new conversation if this thread is very long.\n\n"
        "I am still available and will answer normally as soon as quota resets."
    )


# ─── State Definition ───

class AgentState(TypedDict):
    """State that flows through the agent graph."""
    messages: Annotated[Sequence[BaseMessage], add_messages]
    rag_context: str


# ─── LLM Setup ───

def get_llm():
    """Create the LLM instance with tool binding."""
    settings = get_settings()
    llm = ChatGoogleGenerativeAI(
        model=settings.llm_model,
        google_api_key=settings.gemini_api_key,
        temperature=settings.llm_temperature,
        max_output_tokens=settings.llm_max_tokens,
        convert_system_message_to_human=True,
    )
    return llm.bind_tools(ALL_TOOLS)


# ─── Node Functions ───

def build_system_message(rag_context: str = "") -> SystemMessage:
    """Build the system message, optionally with RAG context."""
    prompt = TRAVEL_CONCIERGE_SYSTEM_PROMPT
    if rag_context:
        prompt += "\n\n" + RAG_CONTEXT_PROMPT.format(context=rag_context)
    return SystemMessage(content=prompt)


def chat_node(state: AgentState) -> dict:
    """Main chat node — invokes the LLM with messages and tools (with retry for rate limits)."""
    llm = get_llm()

    settings = get_settings()
    messages = list(state["messages"])
    rag_context = _truncate_text(
        state.get("rag_context", ""),
        settings.llm_max_rag_context_chars,
    )

    # Ensure system message is at the start
    if not messages or not isinstance(messages[0], SystemMessage):
        messages.insert(0, build_system_message(rag_context))

    while _total_chars(messages) > settings.llm_max_input_chars and len(messages) > 2:
        messages.pop(1)

    logger.info(
        f"Chat node invoked with {len(messages)} messages "
        f"(total_chars={_total_chars(messages)})"
    )

    # Retry briefly for transient rate limits only
    retry_delays = [
        int(delay.strip())
        for delay in settings.llm_rate_limit_retry_delays.split(",")
        if delay.strip().isdigit()
    ] or [2, 5]
    max_retries = min(settings.llm_rate_limit_retries, len(retry_delays))

    for attempt in range(max_retries + 1):
        try:
            response = llm.invoke(messages)
            logger.info(
                f"LLM response: has_tool_calls={bool(response.tool_calls)}, "
                f"content_length={len(response.content) if response.content else 0}"
            )
            return {"messages": [response]}
        except Exception as e:
            error_str = str(e).lower()
            is_rate_limit = any(
                kw in error_str
                for kw in ["resource exhausted", "rate limit", "quota", "429", "resourceexhausted"]
            )
            is_quota_exceeded = any(
                kw in error_str
                for kw in [
                    "exceeded your current quota",
                    "check your plan and billing details",
                    "billing details",
                ]
            )
            is_context_too_large = any(
                kw in error_str
                for kw in [
                    "token",
                    "context",
                    "too long",
                    "too large",
                    "max input",
                    "request payload size",
                    "invalid argument",
                    "400",
                ]
            )

            if is_rate_limit and not is_quota_exceeded and attempt < max_retries:
                delay = retry_delays[attempt]
                logger.warning(
                    f"Rate limited by Gemini API (attempt {attempt + 1}/{max_retries}). "
                    f"Retrying in {delay}s..."
                )
                time.sleep(delay)
                continue

            logger.error(f"LLM invocation failed: {e}")

            if is_rate_limit:
                user_text = _latest_user_text(messages)
                error_msg = AIMessage(
                    content=_build_rate_limit_fallback(user_text)
                )
            elif is_context_too_large:
                error_msg = AIMessage(
                    content="Your request contains too much context for the current model limit. "
                            "Please try a shorter message or start a new conversation, and if needed "
                            "upload smaller/more focused documents."
                )
            else:
                error_msg = AIMessage(
                    content="I apologize, but I encountered an error processing your request. "
                            f"Error details: {str(e)[:200]}. Please try again."
                )
            return {"messages": [error_msg]}


def should_use_tools(state: AgentState) -> str:
    """Conditional edge: route to tools or end based on LLM response."""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        logger.info(f"Routing to tools: {[tc['name'] for tc in last_message.tool_calls]}")
        return "tools"
    return END


# ─── Graph Construction ───

def build_agent_graph() -> StateGraph:
    """Build and compile the agent workflow graph."""
    # Create tool node
    tool_node = ToolNode(ALL_TOOLS)

    # Build the graph
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("chat", chat_node)
    workflow.add_node("tools", tool_node)

    # Set entry point
    workflow.set_entry_point("chat")

    # Add edges
    workflow.add_conditional_edges(
        "chat",
        should_use_tools,
        {
            "tools": "tools",
            END: END,
        },
    )
    workflow.add_edge("tools", "chat")  # After tools, go back to chat

    # Compile
    graph = workflow.compile()
    logger.info("Agent graph compiled successfully")
    return graph


# ─── Singleton Graph Instance ───

_agent_graph = None


def get_agent_graph():
    """Get or create the agent graph (singleton pattern)."""
    global _agent_graph
    if _agent_graph is None:
        _agent_graph = build_agent_graph()
    return _agent_graph


async def run_agent(
    user_message: str,
    conversation_history: list[dict] | None = None,
    rag_context: str = "",
) -> dict:
    """
    Run the agent with a user message.

    Returns:
        dict with 'response' (str) and 'tool_calls' (list of dicts).
    """
    graph = get_agent_graph()

    # Build message history
    settings = get_settings()

    messages = []
    if conversation_history:
        recent_history = conversation_history[-settings.llm_max_history_messages :]
        for msg in recent_history:
            content = _truncate_text(msg["content"], settings.llm_max_message_chars)
            if msg["role"] == "user":
                messages.append(HumanMessage(content=content))
            elif msg["role"] == "assistant":
                messages.append(AIMessage(content=content))

    messages.append(
        HumanMessage(content=_truncate_text(user_message, settings.llm_max_message_chars))
    )

    # Build initial state
    state = AgentState(
        messages=messages,
        rag_context=rag_context,
    )

    logger.info(f"Running agent with message: {user_message[:100]}...")

    # Execute the graph
    tool_calls_made = []
    final_response = ""

    try:
        result = await graph.ainvoke(state)
        final_messages = result["messages"]

        # Extract tool calls and final response
        for msg in final_messages:
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for tc in msg.tool_calls:
                    tool_calls_made.append({
                        "name": tc["name"],
                        "args": tc["args"],
                    })
            if isinstance(msg, ToolMessage):
                tool_calls_made[-1]["result"] = msg.content if tool_calls_made else None

        # Get the final AI response
        for msg in reversed(final_messages):
            if isinstance(msg, AIMessage) and msg.content:
                final_response = msg.content
                break

        logger.info(
            f"Agent completed: response_length={len(final_response)}, "
            f"tool_calls={len(tool_calls_made)}"
        )

    except Exception as e:
        logger.error(f"Agent execution failed: {e}", exc_info=True)
        final_response = (
            "I'm sorry, I encountered an error while processing your request. "
            "Please try again."
        )

    return {
        "response": final_response,
        "tool_calls": tool_calls_made,
    }

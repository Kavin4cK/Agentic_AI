"""
AI Travel Concierge – Chat API Routes
Handles chat messaging, conversation management, and agent invocations.
"""

import json
import time
import uuid
from typing import Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from agent.graph import run_agent
from rag.engine import get_rag_engine
from database import (
    create_conversation,
    get_conversations,
    get_conversation,
    get_messages,
    add_message,
    update_conversation_title,
    delete_conversation,
    add_search_history,
)
from monitoring.logger import get_logger
from monitoring.metrics import get_metrics_store
from config import get_settings

logger = get_logger(__name__)
router = APIRouter(prefix="/api/chat", tags=["Chat"])


# ─── Request/Response Models ───

class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None


class ChatResponse(BaseModel):
    conversation_id: str
    response: str
    tool_calls: list[dict] = []


class NewConversationRequest(BaseModel):
    title: Optional[str] = "New Conversation"


class UpdateTitleRequest(BaseModel):
    title: str


# ─── Endpoints ───

@router.post("/", response_model=ChatResponse)
async def send_message(request: ChatRequest):
    """Send a message to the AI travel concierge and get a response."""
    start_time = time.time()
    metrics = get_metrics_store()

    try:
        settings = get_settings()

        # Create or get conversation
        conv_id = request.conversation_id
        if not conv_id:
            conv_id = str(uuid.uuid4())
            await create_conversation(conv_id)
            logger.info(f"Created new conversation: {conv_id}")

        # Verify conversation exists
        conv = await get_conversation(conv_id)
        if not conv:
            conv_id = str(uuid.uuid4())
            await create_conversation(conv_id)

        # Save user message
        await add_message(conv_id, "user", request.message)

        # Get conversation history for context
        history = await get_messages(conv_id)
        conversation_history = [
            {"role": msg["role"], "content": msg["content"]}
            for msg in history[:-1]  # Exclude the just-added message
            if msg["role"] in ("user", "assistant")
        ]
        conversation_history = conversation_history[-settings.llm_max_history_messages :]

        # Get RAG context if documents exist
        rag_engine = get_rag_engine()
        rag_context = rag_engine.query(
            request.message,
            n_results=settings.llm_rag_top_k,
            max_chars=settings.llm_max_rag_context_chars,
        )

        # Run the agent
        result = await run_agent(
            user_message=request.message,
            conversation_history=conversation_history,
            rag_context=rag_context,
        )

        # Save assistant response
        await add_message(
            conv_id,
            "assistant",
            result["response"],
            tool_calls=json.dumps(result["tool_calls"]) if result["tool_calls"] else None,
        )

        # Log tool calls to search history
        for tc in result["tool_calls"]:
            await add_search_history(
                conversation_id=conv_id,
                query=json.dumps(tc.get("args", {})),
                tool_used=tc["name"],
                result_summary=tc.get("result", "")[:500] if tc.get("result") else None,
            )
            metrics.record_tool_call(tc["name"], success=True)

        # Auto-title conversation if it's the first message
        if conv["title"] == "New Conversation" and len(history) <= 1:
            # Use first ~50 chars of user message as title
            title = request.message[:50].strip()
            if len(request.message) > 50:
                title += "..."
            await update_conversation_title(conv_id, title)

        # Record metrics
        latency = time.time() - start_time
        metrics.record_request(latency, success=True)

        logger.info(
            f"Chat completed: conv={conv_id}, latency={latency:.2f}s, "
            f"tools_used={len(result['tool_calls'])}"
        )

        return ChatResponse(
            conversation_id=conv_id,
            response=result["response"],
            tool_calls=result["tool_calls"],
        )

    except Exception as e:
        latency = time.time() - start_time
        metrics.record_request(latency, success=False)
        logger.error(f"Chat endpoint error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/new")
async def new_conversation(request: NewConversationRequest):
    """Create a new conversation."""
    conv_id = str(uuid.uuid4())
    conv = await create_conversation(conv_id, request.title)
    return conv


@router.get("/conversations")
async def list_conversations():
    """List all conversations."""
    conversations = await get_conversations()
    return {"conversations": conversations}


@router.get("/conversations/{conversation_id}")
async def get_conversation_messages(conversation_id: str):
    """Get all messages for a conversation."""
    conv = await get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    messages = await get_messages(conversation_id)
    return {"conversation": conv, "messages": messages}


@router.delete("/conversations/{conversation_id}")
async def remove_conversation(conversation_id: str):
    """Delete a conversation and all its messages."""
    conv = await get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    await delete_conversation(conversation_id)
    return {"message": "Conversation deleted"}


@router.patch("/conversations/{conversation_id}/title")
async def rename_conversation(conversation_id: str, request: UpdateTitleRequest):
    """Update a conversation's title."""
    conv = await get_conversation(conversation_id)
    if not conv:
        raise HTTPException(status_code=404, detail="Conversation not found")
    await update_conversation_title(conversation_id, request.title)
    return {"message": "Title updated"}

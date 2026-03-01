"""
AI Travel Concierge – Database Layer
Async SQLite database with conversation history, messages, and document tracking.
"""

import aiosqlite
import os
import json
from datetime import datetime, timezone
from typing import Optional

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "travel_concierge.db")


async def get_db_path() -> str:
    """Get the database file path."""
    return DB_PATH


async def init_db():
    """Initialize database tables."""
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL DEFAULT 'New Conversation',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant', 'system', 'tool')),
                content TEXT NOT NULL,
                tool_calls TEXT,
                tool_name TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            )
        """)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                file_size INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                uploaded_at TEXT NOT NULL
            )
        """)
        await db.execute("""
            CREATE TABLE IF NOT EXISTS search_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT,
                query TEXT NOT NULL,
                tool_used TEXT NOT NULL,
                result_summary TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE SET NULL
            )
        """)
        await db.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_conversation 
            ON messages(conversation_id)
        """)
        await db.execute("""
            CREATE INDEX IF NOT EXISTS idx_search_history_conversation 
            ON search_history(conversation_id)
        """)
        await db.commit()


# ─── Conversation CRUD ───

async def create_conversation(conv_id: str, title: str = "New Conversation") -> dict:
    """Create a new conversation."""
    now = datetime.now(timezone.utc).isoformat()
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (conv_id, title, now, now),
        )
        await db.commit()
    return {"id": conv_id, "title": title, "created_at": now, "updated_at": now}


async def get_conversations() -> list[dict]:
    """List all conversations, most recent first."""
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT * FROM conversations ORDER BY updated_at DESC"
        ) as cursor:
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]


async def get_conversation(conv_id: str) -> Optional[dict]:
    """Get a single conversation by ID."""
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT * FROM conversations WHERE id = ?", (conv_id,)
        ) as cursor:
            row = await cursor.fetchone()
            return dict(row) if row else None


async def update_conversation_title(conv_id: str, title: str):
    """Update a conversation's title."""
    now = datetime.now(timezone.utc).isoformat()
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
            (title, now, conv_id),
        )
        await db.commit()


async def delete_conversation(conv_id: str):
    """Delete a conversation and its messages."""
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("DELETE FROM messages WHERE conversation_id = ?", (conv_id,))
        await db.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
        await db.commit()


# ─── Message CRUD ───

async def add_message(
    conversation_id: str,
    role: str,
    content: str,
    tool_calls: Optional[str] = None,
    tool_name: Optional[str] = None,
) -> dict:
    """Add a message to a conversation."""
    now = datetime.now(timezone.utc).isoformat()
    async with aiosqlite.connect(DB_PATH) as db:
        cursor = await db.execute(
            """INSERT INTO messages (conversation_id, role, content, tool_calls, tool_name, created_at) 
               VALUES (?, ?, ?, ?, ?, ?)""",
            (conversation_id, role, content, tool_calls, tool_name, now),
        )
        msg_id = cursor.lastrowid
        # Update conversation timestamp
        await db.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (now, conversation_id),
        )
        await db.commit()
    return {
        "id": msg_id,
        "conversation_id": conversation_id,
        "role": role,
        "content": content,
        "tool_calls": tool_calls,
        "tool_name": tool_name,
        "created_at": now,
    }


async def get_messages(conversation_id: str) -> list[dict]:
    """Get all messages for a conversation."""
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
            (conversation_id,),
        ) as cursor:
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]


# ─── Document CRUD ───

async def add_document(doc_id: str, filename: str, file_type: str, file_size: int, chunk_count: int = 0) -> dict:
    """Track an uploaded document."""
    now = datetime.now(timezone.utc).isoformat()
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """INSERT INTO documents (id, filename, file_type, file_size, chunk_count, uploaded_at) 
               VALUES (?, ?, ?, ?, ?, ?)""",
            (doc_id, filename, file_type, file_size, chunk_count, now),
        )
        await db.commit()
    return {
        "id": doc_id,
        "filename": filename,
        "file_type": file_type,
        "file_size": file_size,
        "chunk_count": chunk_count,
        "uploaded_at": now,
    }


async def get_documents() -> list[dict]:
    """List all uploaded documents."""
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute("SELECT * FROM documents ORDER BY uploaded_at DESC") as cursor:
            rows = await cursor.fetchall()
            return [dict(row) for row in rows]


async def delete_document(doc_id: str):
    """Delete a document record."""
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        await db.commit()


# ─── Search History ───

async def add_search_history(
    conversation_id: Optional[str],
    query: str,
    tool_used: str,
    result_summary: Optional[str] = None,
):
    """Log a search/tool usage."""
    now = datetime.now(timezone.utc).isoformat()
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """INSERT INTO search_history (conversation_id, query, tool_used, result_summary, created_at) 
               VALUES (?, ?, ?, ?, ?)""",
            (conversation_id, query, tool_used, result_summary, now),
        )
        await db.commit()

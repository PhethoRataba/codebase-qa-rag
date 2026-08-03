"""
SQLite metadata store.

Tracks indexed files, their status, chunk counts, and conversation history.
"""

import sqlite3
import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any

from config import DB_PATH


def get_connection() -> sqlite3.Connection:
    """Get a connection to the SQLite database."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db() -> None:
    """Initialize database tables if they don't exist."""
    conn = get_connection()
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS indexed_repos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                repo_path TEXT UNIQUE NOT NULL,
                indexed_at TEXT NOT NULL,
                total_files INTEGER DEFAULT 0,
                total_chunks INTEGER DEFAULT 0,
                status TEXT DEFAULT 'active'
            );

            CREATE TABLE IF NOT EXISTS indexed_files (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                repo_id INTEGER NOT NULL,
                file_path TEXT NOT NULL,
                file_hash TEXT NOT NULL,
                chunk_count INTEGER DEFAULT 0,
                indexed_at TEXT NOT NULL,
                FOREIGN KEY (repo_id) REFERENCES indexed_repos(id) ON DELETE CASCADE,
                UNIQUE(repo_id, file_path)
            );

            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                repo_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                title TEXT DEFAULT 'New Conversation',
                FOREIGN KEY (repo_id) REFERENCES indexed_repos(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                context_chunks TEXT DEFAULT '[]',
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                message_id INTEGER NOT NULL,
                conversation_id INTEGER NOT NULL,
                rating INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (message_id) REFERENCES messages(id) ON DELETE CASCADE,
                FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_files_repo ON indexed_files(repo_id);
            CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id);
            CREATE INDEX IF NOT EXISTS idx_feedback_msg ON feedback(message_id);
            """
        )
        conn.commit()
    finally:
        conn.close()


# --- Repo Management ---


def add_repo(repo_path: str, total_files: int, total_chunks: int) -> int:
    """Add or update a repo record. Returns the repo ID."""
    conn = get_connection()
    try:
        now = datetime.now().isoformat()
        cursor = conn.execute(
            """
            INSERT INTO indexed_repos (repo_path, indexed_at, total_files, total_chunks, status)
            VALUES (?, ?, ?, ?, 'active')
            ON CONFLICT(repo_path) DO UPDATE SET
                indexed_at = excluded.indexed_at,
                total_files = excluded.total_files,
                total_chunks = excluded.total_chunks,
                status = 'active'
            """,
            (repo_path, now, total_files, total_chunks),
        )
        conn.commit()
        # Get the repo ID
        row = conn.execute(
            "SELECT id FROM indexed_repos WHERE repo_path = ?", (repo_path,)
        ).fetchone()
        return row["id"]
    finally:
        conn.close()


def get_repo(repo_path: str) -> Optional[Dict[str, Any]]:
    """Get repo info by path."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM indexed_repos WHERE repo_path = ?", (repo_path,)
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def get_all_repos() -> List[Dict[str, Any]]:
    """Get all indexed repos."""
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM indexed_repos WHERE status = 'active' ORDER BY indexed_at DESC"
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def remove_repo(repo_path: str) -> None:
    """Remove a repo and its associated data."""
    conn = get_connection()
    try:
        conn.execute("DELETE FROM indexed_repos WHERE repo_path = ?", (repo_path,))
        conn.commit()
    finally:
        conn.close()


# --- File Tracking ---


def add_indexed_file(repo_id: int, file_path: str, file_hash: str, chunk_count: int) -> None:
    """Track an indexed file."""
    conn = get_connection()
    try:
        now = datetime.now().isoformat()
        conn.execute(
            """
            INSERT INTO indexed_files (repo_id, file_path, file_hash, chunk_count, indexed_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(repo_id, file_path) DO UPDATE SET
                file_hash = excluded.file_hash,
                chunk_count = excluded.chunk_count,
                indexed_at = excluded.indexed_at
            """,
            (repo_id, file_path, file_hash, chunk_count, now),
        )
        conn.commit()
    finally:
        conn.close()


def get_file_hash(repo_id: int, file_path: str) -> Optional[str]:
    """Get the stored hash for a file (to detect changes)."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT file_hash FROM indexed_files WHERE repo_id = ? AND file_path = ?",
            (repo_id, file_path),
        ).fetchone()
        return row["file_hash"] if row else None
    finally:
        conn.close()


# --- Conversation Management ---


def create_conversation(repo_id: int, title: str = "New Conversation") -> int:
    """Create a new conversation. Returns conversation ID."""
    conn = get_connection()
    try:
        now = datetime.now().isoformat()
        cursor = conn.execute(
            "INSERT INTO conversations (repo_id, created_at, title) VALUES (?, ?, ?)",
            (repo_id, now, title),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def get_conversations(repo_id: int) -> List[Dict[str, Any]]:
    """Get all conversations for a repo."""
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM conversations WHERE repo_id = ? ORDER BY created_at DESC",
            (repo_id,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def add_message(
    conversation_id: int, role: str, content: str, context_chunks: List[str] = None
) -> int:
    """Add a message to a conversation. Returns message ID."""
    conn = get_connection()
    try:
        now = datetime.now().isoformat()
        chunks_json = json.dumps(context_chunks or [])
        cursor = conn.execute(
            "INSERT INTO messages (conversation_id, role, content, context_chunks, created_at) VALUES (?, ?, ?, ?, ?)",
            (conversation_id, role, content, chunks_json, now),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def get_messages(conversation_id: int) -> List[Dict[str, Any]]:
    """Get all messages in a conversation."""
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
            (conversation_id,),
        ).fetchall()
        messages = []
        for row in rows:
            msg = dict(row)
            msg["context_chunks"] = json.loads(msg["context_chunks"])
            messages.append(msg)
        return messages
    finally:
        conn.close()


def update_conversation_title(conversation_id: int, title: str) -> None:
    """Update the title of a conversation."""
    conn = get_connection()
    try:
        conn.execute(
            "UPDATE conversations SET title = ? WHERE id = ?",
            (title, conversation_id),
        )
        conn.commit()
    finally:
        conn.close()


def delete_conversation(conversation_id: int) -> None:
    """Delete a conversation and all its messages."""
    conn = get_connection()
    try:
        conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
        conn.commit()
    finally:
        conn.close()


# --- Feedback ---


def add_feedback(message_id: int, conversation_id: int, rating: int) -> int:
    """Add feedback for a message. rating: 1 (thumbs up) or -1 (thumbs down). Returns feedback ID."""
    conn = get_connection()
    try:
        now = datetime.now().isoformat()
        cursor = conn.execute(
            "INSERT INTO feedback (message_id, conversation_id, rating, created_at) VALUES (?, ?, ?, ?)",
            (message_id, conversation_id, rating, now),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def get_feedback_for_message(message_id: int) -> Optional[Dict[str, Any]]:
    """Get feedback for a specific message (latest one if multiple)."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT * FROM feedback WHERE message_id = ? ORDER BY created_at DESC LIMIT 1",
            (message_id,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


# --- Dashboard Queries ---


def get_queries_over_time() -> List[Dict[str, Any]]:
    """Get count of user messages (queries) per day."""
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT DATE(created_at) as date, COUNT(*) as count
            FROM messages
            WHERE role = 'user'
            GROUP BY DATE(created_at)
            ORDER BY date ASC
            """
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def get_feedback_breakdown() -> Dict[str, int]:
    """Get total thumbs up vs thumbs down counts."""
    conn = get_connection()
    try:
        row_up = conn.execute(
            "SELECT COUNT(*) as count FROM feedback WHERE rating = 1"
        ).fetchone()
        row_down = conn.execute(
            "SELECT COUNT(*) as count FROM feedback WHERE rating = -1"
        ).fetchone()
        return {
            "thumbs_up": row_up["count"] if row_up else 0,
            "thumbs_down": row_down["count"] if row_down else 0,
        }
    finally:
        conn.close()


def get_queries_per_repo() -> List[Dict[str, Any]]:
    """Get query count per indexed repository."""
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT r.repo_path, COUNT(m.id) as query_count
            FROM indexed_repos r
            JOIN conversations c ON c.repo_id = r.id
            JOIN messages m ON m.conversation_id = c.id AND m.role = 'user'
            GROUP BY r.repo_path
            ORDER BY query_count DESC
            """
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def get_chunks_per_repo() -> List[Dict[str, Any]]:
    """Get total indexed chunks per repository."""
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT repo_path, total_chunks
            FROM indexed_repos
            WHERE status = 'active'
            ORDER BY total_chunks DESC
            """
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def get_conversation_lengths() -> List[int]:
    """Get message count per conversation (for histogram)."""
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT conversation_id, COUNT(*) as msg_count
            FROM messages
            GROUP BY conversation_id
            """
        ).fetchall()
        return [row["msg_count"] for row in rows]
    finally:
        conn.close()


# Initialize database on import
init_db()


"""SQLite persistence for AI Research Assistant conversations."""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# Project root: parent of the src directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "research_assistant.db"


def _utc_now() -> str:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


class ChatHistory:
    """Create, store, and retrieve conversations and their messages."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path).resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_database()

    def _connect(self) -> sqlite3.Connection:
        """Open a database connection with named-column access."""
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize_database(self) -> None:
        """Create the required tables without deleting existing data."""
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id INTEGER NOT NULL,
                    role TEXT NOT NULL
                        CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(id)
                        ON DELETE CASCADE
                )
                """
            )
            
            # Migrate existing databases without deleting messages.
            columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(messages)"
                ).fetchall()
            }

            if "contains_private_context" not in columns:
                connection.execute(
                    """
                    ALTER TABLE messages
                    ADD COLUMN contains_private_context
                    INTEGER NOT NULL DEFAULT 1
                    CHECK (contains_private_context IN (0, 1))
                    """
                )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_messages_conversation
                ON messages(conversation_id, id)
                """
            )

    def create_conversation(
        self,
        title: str = "New chat",
    ) -> int:
        """Create a conversation and return its ID."""
        title = title.strip() or "New chat"
        now = _utc_now()

        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO conversations (title, created_at, updated_at)
                VALUES (?, ?, ?)
                """,
                (title, now, now),
            )
            return int(cursor.lastrowid)

    def list_conversations(self) -> list[dict[str, Any]]:
        """Return conversations, most recently updated first."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    c.id,
                    c.title,
                    c.created_at,
                    c.updated_at,
                    COUNT(m.id) AS message_count
                FROM conversations AS c
                LEFT JOIN messages AS m
                    ON m.conversation_id = c.id
                GROUP BY c.id
                ORDER BY c.updated_at DESC, c.id DESC
                """
            ).fetchall()

        return [dict(row) for row in rows]

    def get_conversation(
        self,
        conversation_id: int,
    ) -> dict[str, Any] | None:
        """Return one conversation, or None if it doesn't exist."""
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT id, title, created_at, updated_at
                FROM conversations
                WHERE id = ?
                """,
                (conversation_id,),
            ).fetchone()

        return dict(row) if row else None

    def rename_conversation(
        self,
        conversation_id: int,
        title: str,
    ) -> None:
        """Rename an existing conversation."""
        title = title.strip()
        if not title:
            raise ValueError("Conversation title cannot be empty.")

        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE conversations
                SET title = ?, updated_at = ?
                WHERE id = ?
                """,
                (title, _utc_now(), conversation_id),
            )

            if cursor.rowcount == 0:
                raise ValueError(
                    f"Conversation {conversation_id} does not exist."
                )

    def add_message(self, conversation_id: int, role: str, content: str, contains_private_context: bool = False,) -> int:
        """Save a user or assistant message and return its ID."""
        if role not in {"user", "assistant"}:
            raise ValueError("Role must be 'user' or 'assistant'.")

        if not content.strip():
            raise ValueError("Message content cannot be empty.")

        if not isinstance(contains_private_context, bool):
            raise ValueError(
                "contains_private_context must be a boolean."
    )

        now = _utc_now()

        with self._connect() as connection:
            conversation = connection.execute(
                "SELECT title FROM conversations WHERE id = ?",
                (conversation_id,),
            ).fetchone()

            if conversation is None:
                raise ValueError(
                    f"Conversation {conversation_id} does not exist."
                )

            
            cursor = connection.execute(
                """
                INSERT INTO messages (
                    conversation_id,
                    role,
                    content,
                    created_at,
                    contains_private_context
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    role,
                    content,
                    now,
                    int(contains_private_context),
                ),
            )


            # Use the first user message as the initial chat title.
            if (
                role == "user"
                and conversation["title"] == "New chat"
            ):
                title = " ".join(content.split())[:60]
                connection.execute(
                    """
                    UPDATE conversations
                    SET title = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (title, now, conversation_id),
                )
            else:
                connection.execute(
                    """
                    UPDATE conversations
                    SET updated_at = ?
                    WHERE id = ?
                    """,
                    (now, conversation_id),
                )

            return int(cursor.lastrowid)

    
    def get_messages(
        self,
        conversation_id: int,
    ) -> list[dict[str, Any]]:
        """Return messages with their privacy provenance."""

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    id,
                    conversation_id,
                    role,
                    content,
                    created_at,
                    contains_private_context
                FROM messages
                WHERE conversation_id = ?
                ORDER BY id ASC
                """,
                (conversation_id,),
            ).fetchall()

        messages = []

        for row in rows:
            message = dict(row)
            message["contains_private_context"] = bool(
                message["contains_private_context"]
            )
            messages.append(message)

        return messages


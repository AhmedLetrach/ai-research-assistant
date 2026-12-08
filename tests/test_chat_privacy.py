
import sqlite3

import pytest

from src.chat_history import ChatHistory


def test_persists_private_message(tmp_path):
    db_path = tmp_path / "test.db"

    history = ChatHistory(db_path)
    conversation_id = history.create_conversation()

    history.add_message(
        conversation_id=conversation_id,
        role="assistant",
        content="Private PDF content.",
        contains_private_context=True,
    )

    reopened_history = ChatHistory(db_path)
    messages = reopened_history.get_messages(conversation_id)

    assert len(messages) == 1
    assert messages[0]["contains_private_context"] is True


def test_public_message_by_default(tmp_path):
    history = ChatHistory(tmp_path / "test.db")
    conversation_id = history.create_conversation()

    history.add_message(
        conversation_id=conversation_id,
        role="user",
        content="What is RAG?",
    )

    messages = history.get_messages(conversation_id)

    assert messages[0]["contains_private_context"] is False


def test_migrates_existing_database(tmp_path):
    db_path = tmp_path / "legacy.db"

    with sqlite3.connect(db_path) as connection:
        connection.executescript(
            """
            CREATE TABLE conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(id)
            );

            INSERT INTO conversations
            VALUES (1, 'Old chat', '2026-01-01', '2026-01-01');

            INSERT INTO messages
            VALUES (
                1,
                1,
                'assistant',
                'Existing message.',
                '2026-01-01'
            );
            """
        )

    history = ChatHistory(db_path)
    messages = history.get_messages(1)

    assert len(messages) == 1
    assert messages[0]["content"] == "Existing message."
    assert messages[0]["contains_private_context"] is True


def test_migration_is_idempotent(tmp_path):
    db_path = tmp_path / "test.db"

    history = ChatHistory(db_path)
    conversation_id = history.create_conversation()

    history.add_message(
        conversation_id=conversation_id,
        role="user",
        content="Private research question.",
        contains_private_context=True,
    )

    # Repeated initialization must not modify existing data.
    history.initialize_database()
    history.initialize_database()

    messages = history.get_messages(conversation_id)

    assert len(messages) == 1
    assert messages[0]["contains_private_context"] is True
    assert messages[0]["content"] == "Private research question."


def test_preserves_mixed_privacy_metadata(tmp_path):
    history = ChatHistory(tmp_path / "test.db")
    conversation_id = history.create_conversation()

    history.add_message(
        conversation_id=conversation_id,
        role="user",
        content="What is machine learning?",
        contains_private_context=False,
    )

    history.add_message(
        conversation_id=conversation_id,
        role="assistant",
        content="Private document findings.",
        contains_private_context=True,
    )

    messages = history.get_messages(conversation_id)

    assert len(messages) == 2
    assert messages[0]["contains_private_context"] is False
    assert messages[1]["contains_private_context"] is True


@pytest.mark.parametrize(
    "invalid_value",
    [None, "true", "false", 1, 0],
)
def test_rejects_invalid_privacy_flag(tmp_path, invalid_value):
    history = ChatHistory(tmp_path / "test.db")
    conversation_id = history.create_conversation()

    with pytest.raises(ValueError, match="contains_private_context"):
        history.add_message(
            conversation_id=conversation_id,
            role="user",
            content="Research question.",
            contains_private_context=invalid_value,
        )

    assert history.get_messages(conversation_id) == []

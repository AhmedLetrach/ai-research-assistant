
"""Tests for SQLite conversation history."""

import pytest

from src.chat_history import ChatHistory


@pytest.fixture
def chat_history(tmp_path):
    """Give each test its own temporary database."""
    db_path = tmp_path / "test_research_assistant.db"
    return ChatHistory(db_path)


def test_create_conversation(chat_history):
    conversation_id = chat_history.create_conversation()

    conversation = chat_history.get_conversation(conversation_id)

    assert conversation is not None
    assert conversation["title"] == "New chat"
    assert conversation["id"] == conversation_id


def test_save_and_retrieve_messages(chat_history):
    conversation_id = chat_history.create_conversation()

    chat_history.add_message(
        conversation_id, "user", "What is RAG?"
    )
    chat_history.add_message(
        conversation_id, "assistant", "RAG combines retrieval and generation."
    )

    messages = chat_history.get_messages(conversation_id)

    assert len(messages) == 2
    assert messages[0]["role"] == "user"
    assert messages[0]["content"] == "What is RAG?"
    assert messages[1]["role"] == "assistant"


def test_first_user_message_sets_title(chat_history):
    conversation_id = chat_history.create_conversation()

    chat_history.add_message(
        conversation_id, "user", "Explain code documentation"
    )

    conversation = chat_history.get_conversation(conversation_id)

    assert conversation["title"] == "Explain code documentation"


def test_conversations_are_isolated(chat_history):
    first_id = chat_history.create_conversation("First chat")
    second_id = chat_history.create_conversation("Second chat")

    chat_history.add_message(first_id, "user", "Question one")
    chat_history.add_message(second_id, "user", "Question two")

    first_messages = chat_history.get_messages(first_id)
    second_messages = chat_history.get_messages(second_id)

    assert len(first_messages) == 1
    assert first_messages[0]["content"] == "Question one"
    assert len(second_messages) == 1
    assert second_messages[0]["content"] == "Question two"


def test_list_conversations_includes_message_count(chat_history):
    conversation_id = chat_history.create_conversation("Research chat")
    chat_history.add_message(conversation_id, "user", "Question")
    chat_history.add_message(conversation_id, "assistant", "Answer")

    conversations = chat_history.list_conversations()

    assert len(conversations) == 1
    assert conversations[0]["id"] == conversation_id
    assert conversations[0]["message_count"] == 2


def test_rename_conversation(chat_history):
    conversation_id = chat_history.create_conversation()

    chat_history.rename_conversation(
        conversation_id, "Literature review"
    )

    conversation = chat_history.get_conversation(conversation_id)

    assert conversation["title"] == "Literature review"


def test_reject_invalid_role(chat_history):
    conversation_id = chat_history.create_conversation()

    with pytest.raises(ValueError):
        chat_history.add_message(
            conversation_id, "system", "Invalid role"
        )


def test_reject_empty_message(chat_history):
    conversation_id = chat_history.create_conversation()

    with pytest.raises(ValueError):
        chat_history.add_message(conversation_id, "user", "   ")


def test_reject_empty_title(chat_history):
    conversation_id = chat_history.create_conversation()

    with pytest.raises(ValueError):
        chat_history.rename_conversation(conversation_id, "   ")


def test_reject_unknown_conversation(chat_history):
    with pytest.raises(ValueError):
        chat_history.add_message(99999, "user", "Hello")


def test_data_persists_after_reopening_database(tmp_path):
    db_path = tmp_path / "persistent_test.db"

    first_instance = ChatHistory(db_path)
    conversation_id = first_instance.create_conversation("Persistent chat")
    first_instance.add_message(
        conversation_id, "user", "Remember this question"
    )

    second_instance = ChatHistory(db_path)
    messages = second_instance.get_messages(conversation_id)

    assert len(messages) == 1
    assert messages[0]["content"] == "Remember this question"

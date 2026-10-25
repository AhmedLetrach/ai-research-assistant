
from src.crew_workflow import _format_conversation_history


def test_empty_history_returns_clear_message():
    result = _format_conversation_history(None)

    assert result == "No previous conversation is available."


def test_empty_list_returns_clear_message():
    result = _format_conversation_history([])

    assert result == "No previous conversation is available."


def test_formats_user_and_assistant_messages():
    history = [
        {"role": "user", "content": "What is RAG?"},
        {
            "role": "assistant",
            "content": "RAG combines retrieval and generation.",
        },
    ]

    result = _format_conversation_history(history)

    assert "User: What is RAG?" in result
    assert (
        "Assistant: RAG combines retrieval and generation."
        in result
    )


def test_preserves_message_order():
    history = [
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "First answer"},
        {"role": "user", "content": "Follow-up question"},
    ]

    result = _format_conversation_history(history)

    assert result.index("First question") < result.index("First answer")
    assert result.index("First answer") < result.index("Follow-up question")


def test_ignores_empty_and_unsupported_messages():
    history = [
        {"role": "system", "content": "Ignore this message"},
        {"role": "user", "content": "   "},
        {"role": "user", "content": "Keep this question"},
    ]

    result = _format_conversation_history(history)

    assert "Keep this question" in result
    assert "Ignore this message" not in result

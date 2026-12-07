
import pytest

from src import crew_workflow


class FakeCrew:
    def __init__(self):
        self.inputs = None
        self.evidence_store = [
            {"id": "P1", "title": "Example paper"}
        ]

    def kickoff(self, inputs):
        self.inputs = inputs
        return "Example research summary [P1]"



def test_workflow_passes_topic_to_crew(monkeypatch):
    fake_crew = FakeCrew()

    monkeypatch.setattr(
        crew_workflow,
        "create_research_crew",
        lambda model_id: (fake_crew, fake_crew.evidence_store),
    )

    result = crew_workflow.run_research_workflow(
        "code documentation",
        "test-model",
    )

    assert fake_crew.inputs == {
    "topic": "code documentation",
    "conversation_context": "No previous conversation is available.",
    "local_pdf_context": "No local PDF evidence was supplied.",
}


def test_workflow_rejects_blank_topic():
    with pytest.raises(ValueError, match="topic must not be empty"):
        crew_workflow.run_research_workflow("   ", "test-model")


def test_workflow_warns_about_unretrieved_citations(monkeypatch):
    fake_crew = FakeCrew()

    def fake_kickoff(inputs):
        fake_crew.inputs = inputs
        return "The paper supports this claim [P99]."

    fake_crew.kickoff = fake_kickoff

    monkeypatch.setattr(
    crew_workflow,
    "create_research_crew",
    lambda model_id: (fake_crew, fake_crew.evidence_store),
)

    result = crew_workflow.run_research_workflow(
    "code documentation",
    "test-model",
)

    assert "[P99]" in result
    assert "validation warning" in result.lower()
    assert "[P99]" in result.split("validation warning", 1)[1]


def test_workflow_passes_conversation_history_to_crew(monkeypatch):
    fake_crew = FakeCrew()

    monkeypatch.setattr(
        crew_workflow,
        "create_research_crew",
        lambda model_id: (fake_crew, fake_crew.evidence_store),
    )

    history = [
        {"role": "user", "content": "Find papers about code documentation."},
        {"role": "assistant", "content": "I found two relevant papers."},
    ]

    crew_workflow.run_research_workflow(
        "Explain the second paper",
        "test-model",
        conversation_history=history,
    )

    assert fake_crew.inputs == {
    "topic": "Explain the second paper",
    "conversation_context": (
        "User: Find papers about code documentation.\n\n"
        "Assistant: I found two relevant papers."
    ),
    "local_pdf_context": "No local PDF evidence was supplied.",
}

def test_workflow_accepts_valid_pdf_citation(monkeypatch):
    fake_crew = FakeCrew()

    fake_crew.kickoff = lambda inputs: (
        "The proposed metric evaluates documentation "
        "reliability [PDF: cdri.pdf, p. 3]."
    )

    monkeypatch.setattr(
        crew_workflow,
        "create_research_crew",
        lambda model_id: (
            fake_crew,
            fake_crew.evidence_store,
        ),
    )

    result = crew_workflow.run_research_workflow(
        "Explain CDRI",
        "test-model",
        local_pdf_evidence=[
            {
                "filename": "cdri.pdf",
                "page_number": 3,
                "text": "CDRI evaluates documentation reliability.",
            }
        ],
    )

    assert "PDF citation validation warning" not in result
    assert "PDF citation warning" not in result


def test_workflow_rejects_invalid_pdf_citation(monkeypatch):
    fake_crew = FakeCrew()

    fake_crew.kickoff = lambda inputs: (
        "The paper supports this claim "
        "[PDF: cdri.pdf, p. 99]."
    )

    monkeypatch.setattr(
        crew_workflow,
        "create_research_crew",
        lambda model_id: (
            fake_crew,
            fake_crew.evidence_store,
        ),
    )

    result = crew_workflow.run_research_workflow(
        "Explain CDRI",
        "test-model",
        local_pdf_evidence=[
            {
                "filename": "cdri.pdf",
                "page_number": 3,
                "text": "CDRI evaluates documentation reliability.",
            }
        ],
    )

    assert "PDF citation validation warning" in result


def test_workflow_warns_about_missing_pdf_citations(monkeypatch):
    fake_crew = FakeCrew()

    fake_crew.kickoff = lambda inputs: (
        "The metric evaluates documentation reliability."
    )

    monkeypatch.setattr(
        crew_workflow,
        "create_research_crew",
        lambda model_id: (
            fake_crew,
            fake_crew.evidence_store,
        ),
    )

    result = crew_workflow.run_research_workflow(
        "Explain CDRI",
        "test-model",
        local_pdf_evidence=[
            {
                "filename": "cdri.pdf",
                "page_number": 3,
                "text": "CDRI evaluates documentation reliability.",
            }
        ],
    )

    assert "PDF citation warning" in result


def test_workflow_warns_about_invented_pdf(monkeypatch):
    fake_crew = FakeCrew()

    fake_crew.kickoff = lambda inputs: (
        "According to the paper [PDF: invented.pdf, p. 1]."
    )

    monkeypatch.setattr(
        crew_workflow,
        "create_research_crew",
        lambda model_id: (
            fake_crew,
            fake_crew.evidence_store,
        ),
    )

    result = crew_workflow.run_research_workflow(
        "Explain code documentation",
        "test-model",
    )

    assert "PDF citation validation warning" in result
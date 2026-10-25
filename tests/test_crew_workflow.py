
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

    assert fake_crew.inputs == {"topic": "code documentation"}
    assert "[P1]" in result
    assert "validation warning" not in result.lower()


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

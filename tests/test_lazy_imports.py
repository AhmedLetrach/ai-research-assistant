
import subprocess
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "module_name, forbidden_modules",
    [
        (
            "src.pdf_rag.embeddings",
            [
                "torch",
                "sentence_transformers",
                "numpy",
            ],
        ),
        (
            "src.pdf_rag.multi_collection_retriever",
            [
                "torch",
                "sentence_transformers",
                "faiss",
                "src.pdf_rag.pipeline",
            ],
        ),
        (
            "src.research_orchestrator",
            [
                "crewai",
                "torch",
                "sentence_transformers",
                "numpy",
                "faiss",
                "pymupdf",
                "src.crew_workflow",
                "src.pdf_rag.pipeline",
            ],
        ),
        (
            "src.pdf_rag.pipeline",
            [
                "torch",
                "sentence_transformers",
                "numpy",
                "faiss",
                "pymupdf",
                "openai",
                "src.pdf_rag.pdf_loader",
                "src.pdf_rag.answer_generator",
                "src.pdf_rag.vector_store",
            ],
        ),
    ],
)
def test_module_does_not_load_heavy_dependencies(
    module_name,
    forbidden_modules,
):
    """Verify dependency isolation in a fresh Python process."""

    script = f"""
import importlib
import sys

importlib.import_module({module_name!r})

forbidden = {forbidden_modules!r}

loaded = [
    name
    for name in forbidden
    if name in sys.modules
]

assert not loaded, f"Unexpected dependencies loaded: {{loaded}}"
"""

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, (
        f"Dependency isolation failed for {module_name}.\n"
        f"STDOUT:\n{result.stdout}\n"
        f"STDERR:\n{result.stderr}"
    )


def test_orchestrator_initialization_is_lightweight():
    """Creating the orchestrator must not initialize CrewAI."""

    script = """
import sys

from src.research_orchestrator import ResearchOrchestrator

orchestrator = ResearchOrchestrator()

assert callable(orchestrator.workflow_runner)
assert "crewai" not in sys.modules
assert "src.crew_workflow" not in sys.modules
assert "src.pdf_rag.pipeline" not in sys.modules
"""

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, (
        f"Orchestrator initialization failed.\n"
        f"STDOUT:\n{result.stdout}\n"
        f"STDERR:\n{result.stderr}"
    )

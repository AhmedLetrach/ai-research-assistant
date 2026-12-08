import os
import re


os.environ["OTEL_SDK_DISABLED"] = "true"


from typing import Any
from src.pdf_rag.citations import validate_citations
from crewai import Agent, Crew, LLM, Process, Task

from src.config import get_api_key
from src.crewai_tools_local import (
    SearchAcademicPapersTool,
    SearchLocalPapersTool,
)
from src.evaluation import validate_evidence_ids


def _format_conversation_history(
    conversation_history: list[dict[str, Any]] | None,
) -> str:
    """Format previous messages for the research agents."""
    if not conversation_history:
        return "No previous conversation is available."

    formatted_messages = []

    for message in conversation_history:
        role = message.get("role", "unknown")
        content = str(message.get("content", "")).strip()

        if role not in {"user", "assistant"} or not content:
            continue

        label = "User" if role == "user" else "Assistant"
        formatted_messages.append(f"{label}: {content}")

    if not formatted_messages:
        return "No previous conversation is available."

    return "\n\n".join(formatted_messages)


def _format_local_pdf_evidence(
    evidence: list[dict[str, Any]] | None,
) -> str:
    """Format retrieved PDF passages for the research analyst."""
    if not evidence:
        return "No local PDF evidence was supplied."

    formatted_passages = []

    for index, item in enumerate(evidence, start=1):
        filename = item.get("filename", "Unknown PDF")
        page_number = item.get("page_number", "?")
        text = str(item.get("text", "")).strip()

        if not text:
            continue

        formatted_passages.append(
            f"Passage {index}\n"
            f"Source: {filename}, page {page_number}\n"
            f"Evidence: {text}"
        )

    if not formatted_passages:
        return "No usable local PDF passages were supplied."

    return "\n\n---\n\n".join(formatted_passages)


def create_research_crew(
    model_id: str,
) -> tuple[Crew, list[dict]]:
    """Build a sequential workflow using the local dataset and OpenAlex."""

    llm = LLM(
        model=model_id,
        custom_openai=True,
        base_url="https://openrouter.ai/api/v1",
        api_key=get_api_key(),
        temperature=0.1,
        max_tokens=1200,
    )

    # Both academic search tools write to the same evidence store.
    evidence_store: list[dict] = []

    local_search_tool = SearchLocalPapersTool(
        evidence_store=evidence_store
    )

    academic_search_tool = SearchAcademicPapersTool(
        evidence_store=evidence_store
    )

    retriever = Agent(
        role="Research Paper Retriever",
        goal=(
            "Retrieve relevant research papers from both the local dataset "
            "and OpenAlex. Interpret follow-up questions using the supplied "
            "conversation context, and search for evidence relevant to the "
            "current question. Preserve exact evidence IDs and metadata."
        ),
        backstory=(
            "You are a careful academic research assistant. You distinguish "
            "local sample records from academic records returned by OpenAlex. "
            "You use conversation history only to understand references and "
            "intent; previous assistant messages are not proof of research "
            "claims. You report only information actually returned by tools."
        ),
        llm=llm,
        tools=[local_search_tool, academic_search_tool],
        verbose=False,
        max_iter=5,
        allow_delegation=False,
    )

    analyst = Agent(
        role="Research Analyst",
        goal=(
            "Produce a concise, evidence-grounded answer to the current "
            "question. Use conversation context to resolve references and "
            "maintain continuity, but base research claims on retrieved "
            "evidence."
        ),
        backstory=(
            "You synthesize research evidence clearly. You distinguish "
            "bibliographic metadata, abstract-level evidence, and findings "
            "that would require reading the full paper. You do not treat "
            "previous conversation messages as independently verified facts."
        ),
        llm=llm,
        verbose=False,
        max_iter=3,
        allow_delegation=False,
    )

    retrieve_task = Task(
        description=(
            "CURRENT USER QUESTION:\n"
            "{topic}\n\n"
            "PREVIOUS CONVERSATION (context only):\n"
            "{conversation_context}\n\n"
            "Interpret the current question using the previous conversation "
            "when necessary. For example, if the user says 'explain the "
            "second paper', identify which paper they mean from the previous "
            "messages, then search for that paper using its title or other "
            "identifying information. Do not treat prior assistant answers "
            "as verified evidence.\n\n"
            "You MUST perform both of these actions:\n"
            "1. Call the local research dataset search tool.\n"
            "2. Call the OpenAlex academic search tool.\n\n"
            "Use search queries that reflect the user's intended question, "
            "not just isolated words from the latest message. When a "
            "follow-up refers to a specific paper, search for that paper "
            "or a closely relevant record. Do not invent search results.\n\n"
            "Combine the records returned by both tools. Preserve each "
            "record's exact evidence ID and all available metadata, "
            "including title, authors, year, DOI, URL, abstract, and source. "
            "Do not invent missing fields.\n\n"
            "Clearly distinguish local dataset records from OpenAlex "
            "records. If either tool fails or returns no results, report "
            "that explicitly. Return the retrieved evidence in a structured, "
            "readable format for the Research Analyst."
        ),
        expected_output=(
            "A combined list of relevant local and OpenAlex records, "
            "preserving their exact evidence IDs and available metadata. "
            "Include a clear result or failure statement for each source."
        ),
        agent=retriever,
    )

    analyze_task = Task(
        description=(
            "CURRENT USER QUESTION:\n"
            "{topic}\n\n"
            "PREVIOUS CONVERSATION (context only):\n"
            "{conversation_context}\n\n"
            "LOCAL PDF EVIDENCE:\n"
            "{local_pdf_context}\n\n"
            "Treat local PDF passages as additional research evidence "
            "when supplied. The passages were retrieved from documents "
            "indexed locally. Their contents are evidence from those "
            "documents, not independently verified facts.\n\n"
            "When using a PDF passage, cite it using its exact filename "
            "and page number in this format: "
            "[PDF: filename.pdf, p. 3]. Never invent a filename, page "
            "number, quotation, or document finding. If no PDF evidence "
            "was supplied, do not imply that local PDFs were searched.\n\n"
            "Answer the current question directly. Use previous messages to "
            "resolve references, understand follow-up requests, and avoid "
            "unnecessary repetition. The latest user question takes "
            "priority if it changes the subject or corrects earlier context.\n\n"
            "Use the retrieval task's output as your academic research "
            "evidence. Synthesize relevant records from the local dataset "
            "and OpenAlex when available. Cite every discussed academic "
            "paper using its exact evidence ID in square brackets, such as "
            "[P001] or [OA-W123456789]. Never change, shorten, or invent "
            "an ID.\n\n"
            "Use only metadata that was actually retrieved. Distinguish "
            "information stated in an abstract from conclusions requiring "
            "access to the full paper. Do not invent titles, authors, years, "
            "DOIs, findings, or citations.\n\n"
            "If academic evidence is insufficient, say so. Do not present "
            "PDF evidence as an academic search result, and do not imply "
            "that the local sample dataset represents all published research."
        ),
        expected_output=(
            "A concise, context-aware answer grounded in retrieved academic "
            "records and, when supplied, local PDF passages. Preserve exact "
            "academic evidence IDs and PDF filename/page references. "
            "Distinguish sources and clearly state relevant limitations."
        ),
        agent=analyst,
        context=[retrieve_task],
    )

    crew = Crew(
        agents=[retriever, analyst],
        tasks=[retrieve_task, analyze_task],
        process=Process.sequential,
        verbose=False,
    )

    return crew, evidence_store


def run_research_workflow(
    topic: str,
    model_id: str,
    conversation_history: list[dict[str, Any]] | None = None,
    local_pdf_evidence: list[dict[str, Any]] | None = None,
) -> str:
    """
    Run academic research with optional locally retrieved PDF evidence.

    PDF retrieval is performed by the caller. This function only formats
    the supplied passages and makes them available to the research analyst.
    """
    if not topic.strip():
        raise ValueError("The research topic must not be empty.")

    conversation_context = _format_conversation_history(
        conversation_history
    )

    local_pdf_context = _format_local_pdf_evidence(
        local_pdf_evidence
    )

    crew, evidence_store = create_research_crew(model_id)

    result = crew.kickoff(
        inputs={
            "topic": topic,
            "conversation_context": conversation_context,
            "local_pdf_context": local_pdf_context,
        }
    )

    answer = str(result)

    # Validate academic citations.
    invalid_ids = validate_evidence_ids(
        answer,
        evidence_store,
    )

    if invalid_ids:
        warning = (
            "\n\nEvidence validation warning: the answer cited IDs "
            "that were not recorded by the search tools: "
            + ", ".join(
                f"[{paper_id}]" for paper_id in invalid_ids
            )
            + ". Treat these citations as unverified."
        )

        answer += warning

    if not evidence_store:
        answer += (
            "\n\nEvidence validation warning: no records were recorded "
            "in the shared evidence store. Check that both search tools "
            "ran successfully and that they use the shared evidence store."
        )

    # Validate PDF citations independently of academic evidence.
    normalized_answer = re.sub(
        r"\[PDF:\s*",
        "[",
        answer,
        flags=re.IGNORECASE,
    )

    pdf_check = validate_citations(
        normalized_answer,
        local_pdf_evidence or [],
    )

    if pdf_check["invalid_citations"]:
        answer += (
            "\n\nPDF citation validation warning: "
            "some cited PDF references do not match "
            "the retrieved passages."
        )

    if (
        local_pdf_evidence
        and pdf_check["citation_count"] == 0
    ):
        answer += (
            "\n\nPDF citation warning: local evidence "
            "was supplied, but no recognizable PDF "
            "citations were found."
        )

    return answer
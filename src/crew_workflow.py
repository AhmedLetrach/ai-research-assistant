
from crewai import Agent, Crew, LLM, Process, Task

from src.config import get_api_key
from src.crewai_tools_local import (
    SearchAcademicPapersTool,
    SearchLocalPapersTool,
)
from src.evaluation import validate_evidence_ids


def create_research_crew(model_id: str) -> tuple[Crew, list[dict]]:
    """Build a sequential research workflow using local data and OpenAlex."""

    llm = LLM(
        model=model_id,
        custom_openai=True,
        base_url="https://openrouter.ai/api/v1",
        api_key=get_api_key(),
        temperature=0.1,
        max_tokens=1200,
    )

    # Shared evidence store: both tools add their retrieved records here.
    evidence_store: list[dict] = []

    local_search_tool = SearchLocalPapersTool(
        evidence_store=evidence_store
    )

    academic_search_tool = SearchAcademicPapersTool(
        evidence_store=evidence_store
    )

    # Agent 1: retrieve evidence from both sources.
    retriever = Agent(
        role="Research Paper Retriever",
        goal=(
            "Retrieve relevant research papers from both the local dataset "
            "and OpenAlex. Use both search tools, preserve exact evidence "
            "IDs and metadata, and never invent records or citations."
        ),
        backstory=(
            "You are a careful academic research assistant. You distinguish "
            "local sample records from academic records returned by OpenAlex. "
            "You report only information actually returned by your tools."
        ),
        llm=llm,
        tools=[local_search_tool, academic_search_tool],
        verbose=True,
        max_iter=5,
        allow_delegation=False,
    )

    # Agent 2: synthesize only the evidence retrieved by Agent 1.
    analyst = Agent(
        role="Research Analyst",
        goal=(
            "Produce a concise, evidence-grounded research overview using "
            "the records retrieved by the Research Paper Retriever."
        ),
        backstory=(
            "You synthesize research evidence clearly. You distinguish "
            "bibliographic metadata, abstract-level evidence, and findings "
            "that would require reading the full paper."
        ),
        llm=llm,
        verbose=True,
        max_iter=3,
        allow_delegation=False,
    )

    # Task 1: explicitly require calls to BOTH tools.
    retrieve_task = Task(
        description=(
            "Research the following topic: '{topic}'.\n\n"
            "You MUST perform both of these actions:\n"
            "1. Call the local research dataset search tool using the topic.\n"
            "2. Call the OpenAlex academic search tool using the same topic.\n\n"
            "Combine the records returned by both tools. Do not skip either "
            "source just because the first source returns results.\n\n"
            "For every retrieved paper, preserve its exact evidence ID and "
            "all available metadata, including title, authors, year, DOI, "
            "URL, abstract, and source. Do not invent missing fields.\n\n"
            "Clearly distinguish local dataset records from OpenAlex "
            "records. If either tool fails or returns no results, report "
            "that explicitly. Do not claim that a search succeeded unless "
            "the tool returned results.\n\n"
            "Return the retrieved evidence in a structured, readable format "
            "for the Research Analyst."
        ),
        expected_output=(
            "A combined list of relevant local and OpenAlex records, "
            "preserving their exact evidence IDs and available metadata. "
            "Include a clear result or failure statement for each source."
        ),
        agent=retriever,
    )

    # Task 2: cite exact IDs and avoid unsupported conclusions.
    analyze_task = Task(
        description=(
            "Answer the user's research topic: '{topic}', using the "
            "retrieval task's output as your evidence.\n\n"
            "Synthesize the relevant records from both the local dataset "
            "and OpenAlex when available. Cite each discussed paper using "
            "its exact evidence ID in square brackets, such as [P001] or "
            "[OA-W123456789]. Never change, shorten, or invent an ID.\n\n"
            "Identify the source of each paper. Use only metadata that was "
            "actually retrieved. Distinguish information stated in an "
            "abstract from conclusions requiring access to the full text.\n\n"
            "Do not invent titles, authors, years, DOIs, findings, or "
            "citations. If one source returns no records, mention that "
            "limitation. Do not imply that the local sample dataset "
            "represents all published research."
        ),
        expected_output=(
            "A concise research summary with evidence-based observations, "
            "exact evidence-ID citations, source distinctions, and clear "
            "limitations where appropriate."
        ),
        agent=analyst,
        context=[retrieve_task],
    )

    crew = Crew(
        agents=[retriever, analyst],
        tasks=[retrieve_task, analyze_task],
        process=Process.sequential,
        verbose=True,
    )

    return crew, evidence_store


def run_research_workflow(topic: str, model_id: str) -> str:
    """Run the research workflow and flag citations absent from retrieved evidence."""

    if not topic.strip():
        raise ValueError("The research topic must not be empty.")

    crew, evidence_store = create_research_crew(model_id)

    result = crew.kickoff(inputs={"topic": topic})
    answer = str(result)

    invalid_ids = validate_evidence_ids(answer, evidence_store)

    if invalid_ids:
        warning = (
            "\n\nEvidence validation warning: the answer cited IDs "
            "that were not recorded by the search tools: "
            + ", ".join(f"[{paper_id}]" for paper_id in invalid_ids)
            + ". Treat these citations as unverified."
        )
        answer += warning

    if not evidence_store:
        answer += (
            "\n\nEvidence validation warning: no records were recorded "
            "in the shared evidence store. Check that both search tools "
            "ran successfully and that they use the shared evidence store."
        )

    return answer


# if __name__ == "__main__":
#     topic = input("Research topic: ").strip()

#     # Replace this with the model ID selected in your Streamlit interface.
#     model_id = "nvidia/nemotron-3-ultra-550b-a55b:free"

#     try:
#         print("\nResearch summary:\n")
#         print(run_research_workflow(topic, model_id))
#     except Exception as error:
#         print(f"\nWorkflow failed: {error}")

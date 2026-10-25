
from crewai import Agent, Crew, LLM, Process, Task

from src.config import get_api_key
from src.crewai_tools_local import SearchLocalPapersTool
from src.evaluation import validate_evidence_ids


# def create_research_crew() -> Crew:
def create_research_crew(model_id: str) -> tuple[Crew, list[dict]]:
    """Build a sequential research workflow."""

    llm = LLM(
        # model="openrouter/free",
        model=model_id,
        custom_openai=True,
        base_url="https://openrouter.ai/api/v1",
        api_key=get_api_key(),
        temperature=0.1,
        max_tokens=1200,
    )

    evidence_store = []
    search_tool = SearchLocalPapersTool(evidence_store=evidence_store)

    retriever = Agent(
        role="Research Paper Retriever",
        goal="Find relevant records in the local research-paper dataset.",
        backstory=(
            "You are careful about evidence. You search the provided "
            "dataset and report only the records the tool returns."
        ),
        llm=llm,
        tools=[search_tool],
        verbose=True,
        max_iter=5,
        allow_delegation=False,
    )

    analyst = Agent(
        role="Research Analyst",
        goal="Explain what the retrieved research records show.",
        backstory=(
            "You synthesize research evidence clearly and distinguish "
            "dataset findings from conclusions that cannot be established."
        ),
        llm=llm,
        verbose=True,
        max_iter=3,
        allow_delegation=False,
    )

    retrieve_task = Task(
        description=(
            "Search the local dataset for papers relevant to this topic: "
            "'{topic}'. Use the search tool. Report the matching records "
            "and their available fields. If none match, say so explicitly. "
            "Do not create or infer paper records."
        ),
        expected_output=(
            "The matching dataset records with their available metadata, "
            "or a clear statement that no records matched."
        ),
        agent=retriever,
    )

    analyze_task = Task(
        description=(
            "Using only the retrieval results provided as context, answer "
            "the user's topic: '{topic}'. For each paper discussed, cite its "
            "exact dataset ID in square brackets, for example [P1], and use "
            "its title and year only when those fields are available. "
            "Do not invent paper IDs, titles, years, results, or citations. "
            "If no records match, say so clearly. Do not claim this small "
            "local dataset represents all published research."
        ),
        expected_output=(
            "A concise research summary grounded in the retrieved records, "
            "including titles and years when available."
        ),
        agent=analyst,
        context=[retrieve_task],
    )

    return Crew(
    agents=[retriever, analyst],
    tasks=[retrieve_task, analyze_task],
    process=Process.sequential,
    verbose=True,
), evidence_store



# def run_research_workflow(topic: str) -> str:
def run_research_workflow(topic: str, model_id: str,) -> str:
    """Run the sequential crew and validate its evidence citations."""

    if not topic.strip():
        raise ValueError("The research topic must not be empty.")

    # crew, evidence_store = create_research_crew()
    crew, evidence_store = create_research_crew(model_id)
    result = crew.kickoff(inputs={"topic": topic})
    answer = str(result)

    retrieved_records = evidence_store
    invalid_ids = validate_evidence_ids(answer, retrieved_records)

    if invalid_ids:
        warning = (
            "\n\nEvidence validation warning: the answer cited IDs "
            "that were not returned by the search tool: "
            + ", ".join(f"[{paper_id}]" for paper_id in invalid_ids)
            + ". Treat these citations as unverified."
        )
        return answer + warning

    return answer


if __name__ == "__main__":
    topic = input("Research topic: ").strip()

    try:
        print("\nResearch summary:\n")
        # print(run_research_workflow(topic))
        print(run_research_workflow(topic, "NVIDIA"))
    except Exception as error:
        print(f"\nWorkflow failed: {error}")

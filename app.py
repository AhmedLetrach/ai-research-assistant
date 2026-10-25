
import streamlit as st
from src.crew_workflow import run_research_workflow

st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🔬",
    layout="wide",
)

st.title("🔬 AI Research Assistant")
st.caption("Research, analyze, and evaluate evidence with AI.")

st.sidebar.header("Research settings")

model_options = {
    "Free — NVIDIA Nemotron 3 Ultra": (
        "nvidia/nemotron-3-ultra-550b-a55b:free"
    ),
    "Paid — Gemini 3.8 Flash": (
        "google/gemini-3.8-flash"
    ),
    "Paid — Gemini Pro Latest": (
        "google/gemini-pro-latest"
    ),
}

selected_model = st.sidebar.selectbox(
    "Choose your AI model",
    options=list(model_options.keys()),
)

st.sidebar.info(
    "This research assistant uses a multi-agent workflow to search for academic papers, analyze their content, and provide a summary of findings."
    "It retrieves evidence from both a local dataset and OpenAlex, and flags any citations that were not found in the retrieved evidence."
    "Use the settings in the sidebar to select your preferred AI model and adjust other parameters as needed."
)

topic = st.text_area(
    "What would you like to research?",
    placeholder="Example: Methods for evaluating the reliability of LLM-generated code documentation",
    height=120,
)

run_button = st.button(
    "Run research",
    type="primary",
    disabled=not topic.strip(),
)

if run_button:
    model_id = model_options[selected_model]

    with st.spinner("Researching... This may take a little while."):
        try:
            answer = run_research_workflow(
                topic=topic,
                model_id=model_id,
            )

            st.subheader("Research summary")
            st.markdown(answer)

        except Exception as error:
            st.error(f"The research workflow failed: {error}")
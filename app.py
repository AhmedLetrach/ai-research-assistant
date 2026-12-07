
import logging
import tempfile
import uuid
from pathlib import Path

import streamlit as st

from src.chat_history import ChatHistory
from src.pdf_rag.lexical_retriever import rust_engine_available
from src.pdf_rag.multi_collection_retriever import MultiCollectionRetriever
from src.research_orchestrator import ResearchOrchestrator
from src.pdf_rag.pipeline import PDFRAGPipeline


# --------------------------------------------------
# 1. Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🔬",
    layout="wide",
)

st.title("🔬 AI Research Assistant")
st.caption(
    "Research, analyze, and evaluate evidence with AI."
)


# --------------------------------------------------
# 2. Shared configuration and services
# --------------------------------------------------

chat_history = ChatHistory()

if "current_conversation_id" not in st.session_state:
    st.session_state.current_conversation_id = None

if "selected_model_label" not in st.session_state:
    st.session_state.selected_model_label = (
        "Free — NVIDIA Nemotron 3 Ultra"
    )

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

# Initialize the PDF pipeline once per Streamlit session.
if "pdf_rag_pipeline" not in st.session_state:
    st.session_state.pdf_rag_pipeline = PDFRAGPipeline()

pdf_pipeline = st.session_state.pdf_rag_pipeline

if "research_orchestrator" not in st.session_state:
    st.session_state.research_orchestrator = ResearchOrchestrator(
        local_retriever=MultiCollectionRetriever(pipeline=pdf_pipeline)
    )
research_orchestrator = st.session_state.research_orchestrator

if "research_results" not in st.session_state:
    st.session_state.research_results = {}


# --------------------------------------------------
# 3. Helpers for uploaded PDF files
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
PDF_UPLOAD_DIR = (
    PROJECT_ROOT / "storage" / "pdf_rag" / "uploads"
)


def save_uploaded_pdfs(uploaded_files, destination: Path):
    """Save Streamlit uploads locally and return their file paths."""
    paths = []

    for uploaded_file in uploaded_files:
        # Each file gets its own directory to avoid name collisions.
        safe_filename = Path(uploaded_file.name).name

        if not safe_filename.lower().endswith(".pdf"):
            raise ValueError(
                f"Only PDF files are supported: {safe_filename}"
            )

        file_directory = destination / uuid.uuid4().hex
        file_directory.mkdir(parents=True, exist_ok=True)

        file_path = file_directory / safe_filename
        file_path.write_bytes(uploaded_file.getvalue())
        paths.append(file_path)

    return paths


def display_pdf_evidence(evidence):
    """Display retrieved passages and their ranking scores."""
    if not evidence:
        st.info("No passages are available to display.")
        return

    st.subheader("Retrieved evidence")
    st.caption("These passages were retrieved locally for your question.")

    for index, item in enumerate(evidence, start=1):
        filename = item.get("filename", "Unknown PDF")
        page_number = item.get("page_number", "?")
        title = f"{index}. {filename} — page {page_number}"
        collection_name = item.get("collection_name")
        if collection_name:
            title += f" · {collection_name}"

        if item.get("rrf_score") is not None:
            title += f" · RRF {item['rrf_score']:.4f}"
        elif item.get("bm25_score") is not None:
            title += f" · BM25 {item['bm25_score']:.3f}"
        elif item.get("similarity_score") is not None:
            title += f" · similarity {item['similarity_score']:.3f}"

        with st.expander(title):
            method = item.get("retrieval_method", "semantic")
            st.caption(f"Retrieval method: {method}")
            if method == "hybrid":
                scores = []
                if item.get("similarity_score") is not None:
                    scores.append(f"Cosine: {item['similarity_score']:.3f}")
                if item.get("bm25_score") is not None:
                    scores.append(f"BM25: {item['bm25_score']:.3f}")
                if scores:
                    st.caption(" · ".join(scores))
            st.markdown(item.get("text", ""))


def display_pdf_result(result):
    """Render an answer, its warnings, and its supporting evidence."""
    st.subheader("Answer")
    st.markdown(result.get("answer", "No answer was returned."))

    for warning in result.get("warnings", []):
        st.warning(warning)

    citation_check = result.get("citation_check")

    if citation_check is not None:
        if citation_check["all_citations_valid"]:
            st.success("Answer citations match the retrieved evidence.")
        else:
            st.warning(
                "Some citations could not be validated against the "
                "retrieved evidence, or the answer contains no citations."
            )

    display_pdf_evidence(result.get("evidence", []))


def get_model_id(label):
    """Return the configured model ID for a selected label."""
    return model_options[label]


# --------------------------------------------------
# 4. Sidebar: model settings and conversations
# --------------------------------------------------

st.sidebar.header("Research settings")

st.sidebar.selectbox(
    "Choose your AI model",
    options=list(model_options.keys()),
    key="selected_model_label",
)

st.sidebar.caption(
    "Academic research uses the existing research workflow. "
    "PDF evidence retrieval runs locally; online PDF generation "
    "requires a separate opt-in."
)

st.sidebar.divider()
st.sidebar.header("Your conversations")

if st.sidebar.button(
    "＋ New chat",
    use_container_width=True,
    type="primary",
):
    conversation_id = chat_history.create_conversation()
    st.session_state.current_conversation_id = conversation_id
    st.rerun()

conversations = chat_history.list_conversations()

if st.session_state.current_conversation_id is None:
    if conversations:
        st.session_state.current_conversation_id = (
            conversations[0]["id"]
        )
    else:
        st.session_state.current_conversation_id = (
            chat_history.create_conversation()
        )

current_conversation = chat_history.get_conversation(
    st.session_state.current_conversation_id
)

if current_conversation is None:
    st.session_state.current_conversation_id = (
        chat_history.create_conversation()
    )
    st.rerun()

for conversation in conversations:
    conversation_id = conversation["id"]
    title = conversation["title"]

    is_current = (
        conversation_id
        == st.session_state.current_conversation_id
    )

    button_label = f"● {title}" if is_current else title

    if st.sidebar.button(
        button_label,
        key=f"conversation_{conversation_id}",
        use_container_width=True,
    ):
        st.session_state.current_conversation_id = conversation_id
        st.rerun()


# --------------------------------------------------
# 5. Main application tabs
# --------------------------------------------------

chat_tab, pdf_tab = st.tabs(
    ["💬 Research Chat", "📚 PDF Research Workspace"]
)


# ==================================================
# TAB 1 — Unified research assistant
# ==================================================

with chat_tab:
    conversation_id = st.session_state.current_conversation_id
    current_conversation = chat_history.get_conversation(conversation_id)
    st.subheader(current_conversation["title"])
    st.markdown("#### Research sources")
    st.caption("Academic research uses OpenAlex and the local sample dataset. Questions are processed remotely.")

    use_local_files = st.toggle(
        "Use my local files", value=False,
        key=f"use_local_files_{conversation_id}",
        help="Search all saved PDF collections alongside academic sources.",
    )
    allow_remote = False
    top_k = 5
    retrieval_mode = "semantic"
    if use_local_files:
        collections = pdf_pipeline.collection_manager.list_collections()
        document_count = sum(len(c.get("documents", [])) for c in collections)
        st.caption(f"{len(collections)} saved collection(s) · {document_count} PDF(s)")
        if not collections:
            st.info("No saved PDF collections. Create one in the PDF workspace.")
        with st.expander("Retrieval settings"):
            top_k = st.slider("Maximum PDF passages", 1, 10, 5,
                              key=f"research_top_k_{conversation_id}")
            available_modes = ["semantic"]
            if rust_engine_available():
                available_modes.extend(["lexical", "hybrid"])
            else:
                st.caption("Install the optional Rust engine to enable lexical and hybrid retrieval.")

            mode_key = f"retrieval_mode_{conversation_id}"
            if st.session_state.get(mode_key, "semantic") not in available_modes:
                st.session_state[mode_key] = "semantic"

            retrieval_mode = st.selectbox(
                "Retrieval method",
                options=available_modes,
                format_func=lambda mode: {
                    "semantic": "Semantic — FAISS",
                    "lexical": "Lexical — Rust BM25",
                    "hybrid": "Hybrid — FAISS + BM25",
                }[mode],
                key=mode_key,
            )
        st.warning(
            "Retrieval runs locally. Your question, selected PDF passages "
            "and conversation history may be sent to OpenRouter and its "
            "model provider. Academic search queries may be sent to OpenAlex."
        )
        allow_remote = st.checkbox(
            "I authorize remote processing of selected PDF passages and conversation context.",
            value=False,
            key=f"research_consent_{conversation_id}_{st.session_state.selected_model_label}",
        )
        if not allow_remote:
            st.info("Consent is required before submitting a hybrid request.")
    else:
        st.caption("Academic mode: saved PDFs are not searched and potentially private history is excluded.")

    st.divider()
    messages = chat_history.get_messages(conversation_id)
    if not messages:
        st.info("Start a research conversation by entering a question below.")
    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                saved_result = st.session_state.research_results.get(message["id"])
                if saved_result:
                    metadata = saved_result["metadata"]
                    st.caption(
                        f"Research mode: {metadata['research_mode']} · "
                        f"PDF passages: {metadata['local_pdf_evidence_count']}"
                    )
                    if metadata.get("retrieval_mode"):
                        st.caption(f"PDF retrieval: {metadata['retrieval_mode']}")
                    for warning in saved_result["warnings"]:
                        st.warning(warning)
                    if saved_result["local_pdf_evidence"]:
                        display_pdf_evidence(saved_result["local_pdf_evidence"])

    prompt = st.chat_input(
        "Ask a research question...", key="academic_research_prompt",
        disabled=use_local_files and not allow_remote,
    )
    if prompt and prompt.strip():
        conversation_history = chat_history.get_messages(conversation_id)
        # Conservatively propagate private provenance across subsequent turns.
        private_context = use_local_files or any(
            m.get("contains_private_context", True) is not False
            for m in conversation_history
        )
        chat_history.add_message(
            conversation_id=conversation_id, role="user", content=prompt,
            contains_private_context=private_context,
        )
        model_id = get_model_id(st.session_state.selected_model_label)
        research_result = None
        with st.spinner("Searching academic sources and local PDFs..." if use_local_files
                        else "Searching academic sources..."):
            try:
                research_result = research_orchestrator.run(
                    question=prompt, model_id=model_id,
                    conversation_history=conversation_history,
                    use_local_files=use_local_files, allow_remote=allow_remote,
                    top_k=top_k,
                    retrieval_mode=retrieval_mode,
                )
                answer = str(research_result["workflow_result"])
            except PermissionError:
                answer = "Remote processing consent is required to use local PDF evidence."
            except Exception:
                logging.error("The research workflow failed.")
                answer = "I couldn't complete this research request. Please try again."
        assistant_message_id = chat_history.add_message(
            conversation_id=conversation_id, role="assistant", content=answer,
            contains_private_context=private_context,
        )
        if research_result is not None:
            st.session_state.research_results[assistant_message_id] = research_result
        st.rerun()


# ==================================================
# TAB 2 — PDF research workspace
# ==================================================

with pdf_tab:
    st.header("PDF Research Workspace")

    st.write(
        "Upload research papers, retrieve relevant passages, "
        "and inspect the evidence behind your answers."
    )

    st.info(
        "Privacy by default: PDF extraction, embeddings, and retrieval "
        "run locally. Offline mode returns retrieved passages rather "
        "than generating a new answer with a local LLM."
    )

    temporary_tab, collections_tab = st.tabs(
        ["⚡ Quick research", "🗂️ Saved collections"]
    )

    # --------------------------------------------------
    # 5A. Temporary research session
    # --------------------------------------------------

    with temporary_tab:
        st.subheader("Ask questions about uploaded papers")

        temporary_uploads = st.file_uploader(
            "Upload one or more research PDFs",
            type=["pdf"],
            accept_multiple_files=True,
            key="temporary_pdf_uploads",
        )

        if st.button(
            "Build temporary index",
            type="primary",
            key="build_temporary_pdf_index",
            disabled=not temporary_uploads,
        ):
            try:
                with tempfile.TemporaryDirectory(
                    prefix="ai_research_pdfs_"
                ) as temporary_directory:
                    paths = save_uploaded_pdfs(
                        temporary_uploads,
                        Path(temporary_directory),
                    )

                    with st.spinner(
                        "Extracting, embedding, and indexing PDFs locally..."
                    ):
                        session = pdf_pipeline.create_temporary_session(
                            paths
                        )

                # The index survives Streamlit reruns in session state.
                # The temporary PDF files have now been deleted.
                st.session_state.pdf_rag_session = session
                st.session_state.pdf_rag_session_label = (
                    "Temporary research session"
                )

                st.success(
                    f"Index ready: {session.vector_store.size} text chunks."
                )

            except Exception as exc:
                logging.exception(
                    "Could not build the temporary PDF index."
                )
                st.error(f"Could not process the PDFs: {exc}")

        active_session = st.session_state.get("pdf_rag_session")

        if active_session is not None:
            st.divider()
            st.markdown(
                f"**Active workspace:** "
                f"{st.session_state.get('pdf_rag_session_label', 'PDF session')}"
            )
            st.caption(
                f"{active_session.vector_store.size} indexed text chunks"
            )

            question = st.text_input(
                "Your question",
                placeholder="What methodology do these papers use?",
                key="temporary_pdf_question",
            )

            top_k = st.slider(
                "Number of passages to retrieve",
                min_value=1,
                max_value=10,
                value=5,
                key="temporary_pdf_top_k",
            )

            answer_mode = st.radio(
                "Answer mode",
                options=[
                    "Offline — retrieve evidence only",
                    "Online — generate an answer",
                ],
                index=0,
                key="temporary_pdf_answer_mode",
            )

            online_mode = answer_mode.startswith("Online")

            remote_consent = False

            if online_mode:
                st.warning(
                    "Online mode sends your question and the selected "
                    "retrieved passages to the configured remote model. "
                    "The complete PDF is not sent by this pipeline."
                )

                remote_consent = st.checkbox(
                    "I explicitly consent to sending my question and "
                    "retrieved passages to the remote model.",
                    value=False,
                    key="temporary_pdf_remote_consent",
                )

                st.caption(
                    "Your remote provider may process or retain submitted "
                    "data under its own policies. Review those policies "
                    "before sharing confidential research."
                )

            if st.button(
                "Ask about these PDFs",
                type="primary",
                key="ask_temporary_pdfs",
                disabled=not question.strip(),
            ):
                try:
                    with st.spinner("Retrieving relevant evidence..."):
                        result = pdf_pipeline.ask(
                            active_session,
                            question,
                            top_k=top_k,
                            answer_mode=(
                                "online" if online_mode else "evidence"
                            ),
                            allow_remote=remote_consent,
                            model_id=(
                                get_model_id(
                                    st.session_state.selected_model_label
                                )
                                if online_mode
                                else None
                            ),
                        )

                    display_pdf_result(result)

                except Exception:
                    logging.exception(
                        "PDF question-answering failed."
                    )
                    st.error(
                        "The PDF question could not be completed. "
                        "Check the application logs for details."
                    )

            if st.button(
                "Clear active PDF session",
                key="clear_temporary_pdf_session",
            ):
                st.session_state.pop("pdf_rag_session", None)
                st.session_state.pop("pdf_rag_session_label", None)
                st.rerun()

    # --------------------------------------------------
    # 5B. Persistent collections
    # --------------------------------------------------

    with collections_tab:
        st.subheader("Create a collection")

        st.write(
            "Save a named group of research papers so its index can "
            "be reopened in a future session."
        )

        new_collection_name = st.text_input(
            "Collection name",
            placeholder="e.g. Code Documentation Research",
            key="new_pdf_collection_name",
        )

        collection_uploads = st.file_uploader(
            "PDFs for the new collection",
            type=["pdf"],
            accept_multiple_files=True,
            key="new_collection_pdf_uploads",
        )

        if st.button(
            "Create collection",
            type="primary",
            key="create_pdf_collection",
            disabled=(
                not new_collection_name.strip()
                or not collection_uploads
            ),
        ):
            try:
                PDF_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

                paths = save_uploaded_pdfs(
                    collection_uploads,
                    PDF_UPLOAD_DIR,
                )

                with st.spinner(
                    "Building and saving the collection index locally..."
                ):
                    metadata = pdf_pipeline.create_collection(
                        new_collection_name,
                        paths,
                    )

                st.success(
                    f"Collection '{metadata['name']}' created with "
                    f"{len(metadata['documents'])} PDF(s)."
                )

                st.session_state.pdf_rag_session = (
                    pdf_pipeline.open_collection(
                        metadata["collection_id"]
                    )
                )
                st.session_state.pdf_rag_session_label = (
                    f"Collection: {metadata['name']}"
                )

                st.rerun()

            except Exception as exc:
                logging.exception("Could not create PDF collection.")
                st.error(f"Could not create collection: {exc}")

        st.divider()
        st.subheader("Your saved collections")

        collections = (
            pdf_pipeline.collection_manager.list_collections()
        )

        if not collections:
            st.info(
                "You don't have any saved PDF collections yet. "
                "Create one above to get started."
            )
        else:
            collection_labels = {
                f"{item['name']} ({len(item['documents'])} PDFs)": (
                    item["collection_id"]
                )
                for item in collections
            }

            selected_collection_label = st.selectbox(
                "Select a collection",
                options=list(collection_labels.keys()),
                key="selected_pdf_collection",
            )

            selected_collection_id = collection_labels[
                selected_collection_label
            ]

            selected_collection = pdf_pipeline.collection_manager.get_collection(
                selected_collection_id
            )

            with st.expander("Collection details"):
                st.write(
                    f"**Name:** {selected_collection['name']}"
                )
                st.write(
                    f"**Created:** {selected_collection['created_at']}"
                )

                for document in selected_collection["documents"]:
                    st.markdown(
                        f"- **{document['filename']}** — "
                        f"{document['page_count']} pages, "
                        f"{document['chunk_count']} chunks"
                    )

            if st.button(
                "Open collection for questions",
                type="primary",
                key="open_pdf_collection",
            ):
                try:
                    session = pdf_pipeline.open_collection(
                        selected_collection_id
                    )

                    st.session_state.pdf_rag_session = session
                    st.session_state.pdf_rag_session_label = (
                        f"Collection: {selected_collection['name']}"
                    )

                    st.success("Collection opened successfully.")

                except Exception:
                    logging.exception("Could not open PDF collection.")
                    st.error(
                        "Could not open the collection. "
                        "Check its local index files."
                    )

            st.markdown("#### Add papers to this collection")

            additional_uploads = st.file_uploader(
                "Choose additional PDFs",
                type=["pdf"],
                accept_multiple_files=True,
                key="additional_collection_pdf_uploads",
            )

            if st.button(
                "Add PDFs",
                key="add_pdfs_to_collection",
                disabled=not additional_uploads,
            ):
                try:
                    PDF_UPLOAD_DIR.mkdir(
                        parents=True,
                        exist_ok=True,
                    )

                    paths = save_uploaded_pdfs(
                        additional_uploads,
                        PDF_UPLOAD_DIR,
                    )

                    with st.spinner(
                        "Adding papers and updating the local index..."
                    ):
                        updated = pdf_pipeline.add_pdfs_to_collection(
                            selected_collection_id,
                            paths,
                        )

                    st.success(
                        f"Collection updated: "
                        f"{len(updated['documents'])} PDF(s)."
                    )

                    st.session_state.pdf_rag_session = (
                        pdf_pipeline.open_collection(
                            selected_collection_id
                        )
                    )
                    st.session_state.pdf_rag_session_label = (
                        f"Collection: {updated['name']}"
                    )

                    st.rerun()

                except Exception as exc:
                    logging.exception(
                        "Could not add PDFs to collection."
                    )
                    st.error(f"Could not add PDFs: {exc}")

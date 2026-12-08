# AI Research Assistant

A local-first research assistant combining academic search, agentic workflows and hybrid PDF retrieval, built with Python and Rust.

## Application Preview

### Research Chat

![Research Chat](docs/images/research-chat.png)

### Research Results

![Research Results](docs/images/research-results.png)


## Features

- **Fast Research:** direct evidence retrieval and LLM synthesis, with structured sources, citation checks and execution metrics.
- **Deep Research:** sequential CrewAI retriever and analyst agents.
- **Document Library:** local PDF extraction, persistent collections, document selection and page-level evidence.
- **Hybrid RAG:** MiniLM embeddings, FAISS semantic search, native Rust BM25 lexical search and reciprocal rank fusion (RRF).
- **MCP:** standalone stdio server exposing the local sample-paper search tool.
- **Research Chat:** persistent SQLite conversations and configurable OpenRouter models.
- **Privacy controls:** explicit consent before sending retrieved PDF passages to remote models.
- **Performance:** lazy imports and native lexical retrieval.

## Architecture

```mermaid
flowchart TD
    UI[Streamlit] --> O[Research orchestrator]
    UI --> L[Document library]
    UI --> DB[(SQLite chat history)]
    L --> P[pypdf extraction and chunking]
    P --> E[Local MiniLM embeddings]
    E --> V[(FAISS and chunk metadata)]
    O --> R[Selected document retrieval]
    V --> R
    R --> S[Semantic search]
    R --> B[Rust BM25]
    S --> H[Hybrid RRF]
    B --> H
    O --> F[Fast research]
    O --> D[Deep research / CrewAI]
    H -->|Hybrid evidence| O
    F --> A[OpenAlex and sample JSON]
    D --> A
    F --> M[OpenRouter]
    D --> M
    F --> C[Citation checks]
    D --> C
    C --> UI
    MCP[Standalone MCP server] --> J[Local sample JSON]
```

Semantic and lexical modes can also be selected independently. Local evidence is retrieved before the research workflow executes. The MCP server is a separate integration, not a required component of the Streamlit workflow.

## Installation

Tested on Windows 11 with Python 3.12.10. Install a recent stable Rust toolchain (edition 2024 support) and, on Windows, the MSVC C++ build tools.

```cmd
git clone https://github.com/AhmedLetrach/ai-research-assistant.git
cd ai-research-assistant
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install "maturin>=1.16,<2.0"
cd rust_engine
maturin develop --release --locked
cd ..
copy .env.example .env
```

On Linux/macOS, activate with `source venv/bin/activate` and use `cp` instead of `copy`. These platforms have not been manually validated.

Set `OPENROUTER_API_KEY` in `.env`. Obtain a key at https://openrouter.ai/keys. Model availability, pricing and rate limits depend on the provider. The first semantic retrieval may download the embedding model from Hugging Face.

```cmd
python -m streamlit run app.py
```

Open http://localhost:8501. Use Research Chat for academic or PDF-assisted research, or Document Library to create collections and inspect local evidence. Local evidence-only PDF retrieval does not require remote LLM generation. Semantic retrieval can operate without the Rust extension; lexical and hybrid retrieval require it.

To run the standalone MCP server:

```cmd
python -m src.mcp_server
```

## Retrieval and performance

PDF pages are extracted locally and split into overlapping chunks. Semantic search ranks normalized embeddings using FAISS; lexical search uses an inverted BM25 index implemented in Rust with PyO3 bindings. Hybrid search combines the rankings using reciprocal rank fusion. Document selection constrains eligible evidence.

### Native BM25 benchmark

| Synthetic documents | Index construction speedup | Search speedup |
|---:|---:|---:|
| 1,000 | 4.49x | 7.75x |
| 5,000 | 5.16x | 8.61x |
| 10,000 | 4.93x | 10.77x |

Previously measured against the project's equivalent pure-Python inverted-index implementation on the development machine. The benchmark uses 150 words per document, 100 seeded queries, median timings over three build and five search repetitions, and checks top-10 ranking and score equivalence. These results are not comparisons against optimized third-party search engines or measurements of end-to-end RAG quality or latency.

Reproduce with the release-built Rust extension installed:

```cmd
python benchmarks/benchmark_bm25.py
```

## Development and testing

```cmd
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The development environment passed 291 automated tests after the PDF migration. Tests cover retrieval, document selection, citation checks, privacy handling, orchestration, MCP, native BM25 and lazy imports.

```text
app.py                  Streamlit interface
src/                    Research workflows, search, MCP and chat history
src/pdf_rag/            PDF processing, indexing and retrieval
rust_engine/            Native BM25 implementation and Python bindings
benchmarks/             Reproducible BM25 benchmark
tests/                 Automated regression tests
```

## Privacy and limitations

Local-first does not mean fully offline. Academic search sends queries to OpenAlex; LLM generation sends prompts and authorized evidence to OpenRouter and its downstream provider. Eligible conversation history may also be transmitted. In Deep Research, agents can derive academic search queries from conversation context. Do not enter confidential information. Local chat history and document indexes are not encrypted by the application.

Citation checks verify evidence identifiers or PDF page references, not whether every generated claim is supported. The bundled JSON dataset is illustrative. Scanned PDFs require OCR, which is not included. Retrieval quality has not been comprehensively benchmarked. Deep Research does not expose the same structured evidence and token metrics as Fast Research.

## Security

A preliminary December 2026 audit reported zero Bandit findings across 3,410 lines and no RustSec findings across 15 crate dependencies. The installed Python environment audit reported five findings (four distinct advisory IDs) in ChromaDB 1.5.9, a required CrewAI dependency. No patched version was listed. The application's own PDF retrieval uses FAISS and Rust BM25, but indirect exposure through CrewAI has not been assessed. These checks do not establish production-grade security. See [SECURITY.md](SECURITY.md).

## License

Project license to be finalized by the author before public release. Third-party dependencies retain their respective licenses.

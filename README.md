# Leo: A Freed-Hardeman RAG System

Leo is an agentic RAG system designed to aggregate information from Freed-Hardeman University (FHU) news and policy sources into a single assistant for students, faculty, and staff. The repository does not include the full document corpus; instead, it provides an ingestion pipeline for building a searchable corpus from FHU web pages and local source documents. The system can also be adapted to a different corpus and ingestion sources.

Alongside the agentic assistant, Leo includes an automated ingestion pipeline and evaluation scripts for measuring retrieval and response quality.

Leo was originally designed for local/in-house use (e.g., a DGX Spark) with no external API dependencies. The codebase still contains local Ollama-based inference components, but the current agentic application entrypoint uses Anthropic for model inference and supports LangSmith tracing.

## Features

- **Agentic Q&A (LangGraph):** A tool-using assistant that answers FHU-related questions through an agent loop (`agent` <-> `tools`).
- **Hybrid RAG retrieval:** Dense semantic search (Chroma + Ollama embeddings) combined with BM25 keyword search, fused with Reciprocal Rank Fusion (RRF).
- **Optional reranking:** Local reranking with `Qwen/Qwen3-Reranker-0.6B` (Transformers/PyTorch) to improve passage selection.
- **Chunk context expansion:** A neighbor-chunk tool fetches the previous/next chunk from the same source when a retrieved excerpt is cut off.
- **Latest announcements integration:** A dedicated tool scrapes FHU announcements, caches them locally, and exposes them separately from the static RAG corpus.
- **Corpus ingestion pipeline:** Scripts for crawling FHU pages, parsing local documents, and rebuilding the Chroma index.
- **Evaluation utilities:** Retrieval hit-rate checks and LLM-as-a-judge response evaluation scripts.

## Project Structure

```text
.
├── main.py                         # Agentic CLI entrypoint (terminal REPL)
├── config/
│   └── llm.yaml                    # Local RAG/LLM settings and prompt used by rag_system.py
├── src/
│   ├── app/
│   │   └── leo.py                  # Builds initial agent state and invokes the graph
│   ├── agent/
│   │   ├── graph.py                # LangGraph state graph (agent + tools loop)
│   │   ├── nodes.py                # Agent system prompt and model invocation node
│   │   ├── model.py                # Chat model configuration/tool binding
│   │   └── state.py                # Agent state schema
│   └── tools/
│       ├── registry.py             # Tools exposed to the agent
│       ├── rag/
│       │   ├── tool.py             # rag_search / get_neighboring_chunk tool wrappers
│       │   └── rag_system.py       # Core RAG engine (chunking, indexing, retrieval, reranking)
│       └── announcements/
│           ├── tool.py                     # get_most_recent_announcements tool
│           ├── announcementCache.py        # Cache refresh/storage for announcements
│           └── announcementExtraction.py   # Scrapes and parses announcement content
├── ingestion_pipeline/
│   ├── scraper.py                  # Crawls fhu.edu and exports page text files
│   ├── raw_data_ingester.py        # Parses local PDF/MD/TXT files into normalized text
│   └── build_corpus.py             # Orchestrates scrape + parse + index rebuild
├── eval/                           # Retrieval and response evaluation scripts
├── chroma_db/                      # Local Chroma vector DB (generated/runtime data)
├── requirements.txt
└── pyproject.toml
```

## How Leo Works

### 1) Agentic runtime (primary app)
The main entrypoint is `main.py`.

1. Loads environment variables.
2. Builds the LangGraph application once.
3. Starts a terminal loop (`You:` prompt).
4. For each question, creates an initial agent state (message, timestamp, tracking fields) and invokes the graph.
5. The agent model decides whether to answer directly or call tools.
6. Tool results are returned to the agent until a final answer is produced.

The agent currently uses an Anthropic chat model (configured in `src/agent/model.py`) and exposes these tools:
- `rag_search(query)`: retrieves relevant chunks from the indexed FHU corpus
- `get_neighboring_chunk(id, direction)`: fetches adjacent chunks from the same document
- `get_most_recent_announcements()`: returns the latest cached announcements

### 2) RAG retrieval (core engine)
The RAG engine lives in `src/tools/rag/rag_system.py` and is used by the agent tools.

At query time it:
- embeds the query (Ollama embedding model)
- runs dense retrieval against Chroma and sparse retrieval with BM25
- fuses results with RRF
- optionally reranks fused candidates with a local reranker
- returns the top chunks (with metadata/source IDs) for grounding

The same module also contains indexing/rebuild utilities and a standalone local CLI/`answer()` path for Ollama-based generation (separate from the main agentic `main.py` flow).

## Ingestion Pipeline

The ingestion pipeline builds the corpus and Chroma index used by `rag_search`. The orchestrator is `ingestion_pipeline/build_corpus.py`.

### What the pipeline does

1. **Crawl FHU web content (`ingestion_pipeline/scraper.py`)**
   - Starts from `https://fhu.edu` and crawls same-host pages.
   - Skips non-HTML assets and configured ignored paths (for example, events and campus directory pages).
   - Removes non-content elements (nav/footer/scripts/etc.) and extracts visible text.
   - Preserves link targets inline in the extracted text.
   - Writes one `.txt` file per page to `ingestion_pipeline/webscrape_result/` with YAML frontmatter:
     - `source`: page URL
     - `last_updated`: extraction timestamp (regular pages)
     - `publish_date`: scraped post date for news pages (when available)

2. **Parse local raw documents (`ingestion_pipeline/raw_data_ingester.py`)**
   - Reads `.pdf`, `.md`, and `.txt` files recursively from `ingestion_pipeline/raw_data/`.
   - Extracts text (PyMuPDF for PDFs).
   - Writes normalized `.txt` files to `ingestion_pipeline/raw_data_parsed/` with YAML frontmatter (`source` = original filename).
   - Flattens output filenames and adds numeric suffixes to prevent collisions.

3. **Combine sources and rebuild the vector index (`ingestion_pipeline/build_corpus.py`)**
   - Runs the scraper and raw-document ingester.
   - Copies `raw_data_parsed/` and `webscrape_result/` into a temporary combined directory.
   - Calls `tools.rag.rag_system.rebuild_database(...)` to:
     - load `.txt`/`.md` documents
     - split them into chunks (heading-aware chunking with overlap)
     - generate embeddings
     - rebuild the local Chroma collection (`leo_chunks`) with chunk metadata

### Running the ingestion pipeline

From the repository root (with dependencies installed and project imports configured):

```bash
python ingestion_pipeline/build_corpus.py
```

Notes:
- The indexing step uses Ollama embeddings (`qwen3-embedding:0.6b` by default), so Ollama must be running and the embedding model must be available.
- The raw-document step expects source files in `ingestion_pipeline/raw_data/`.
- Rebuilds replace/recreate the Chroma collection used by retrieval.

## Running the Agentic App

Run the terminal assistant from the repository root:

```bash
python main.py
```

Setup notes:
- Install dependencies from `requirements.txt` (and/or install the project with `pip install -e .`).
- Configure required environment variables in `.env` (for example, Anthropic/LangSmith credentials as needed by your setup).
- The agentic app uses Anthropic for generation, but `rag_search` still depends on the local Chroma index and Ollama embeddings for retrieval.

## Local Ollama Components (Alternate/Legacy Path)

The repository retains local Ollama-based RAG components in `src/tools/rag/rag_system.py` (including `answer()` and a CLI flow) and model settings in `config/llm.yaml`. This local generation path is useful for experimentation, but it is separate from the primary LangGraph + Anthropic runtime launched by `main.py`.

## Evaluation

The `eval/` directory includes:
- `eval/retrieval_eval.py`: quick retrieval hit-rate checks against expected source fragments
- `eval/responseEval/responseEval.py`: batch response evaluation using an LLM-as-a-judge workflow

These scripts support regression checks as the corpus, prompts, retrieval settings, and tools change.

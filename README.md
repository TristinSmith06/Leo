# Leo: A Freed-Hardeman RAG System

Leo is RAG system designed to serve as an information aggregator for the various news and policy sources present on Freed-Hardeman's campus, providing a more unified information source for students. faculty, and staff. While the corpus for Leo is not stored inside this repo, the system can be repurposed to support a different corpus and different external ingestion methods.

This system is designed to run on an in-house DGX Spark and is able to perform all the steps of its pipeline locally, requiring no external dependencies, daemons, or APIs. The specific parameters inside this repo were optimized for the aforementioned DGX Spark, so these values may require modification if Leo is to be run on a wildly different system.


## How it works

**Indexing.** Leo reads every `.txt` and `.md` file under `data/`, extracts optional frontmatter,
splits the text at headings, and packs whole sentences into chunks of up to 500 characters. Each
chunk is stored with its metadata (source, header, and any other frontmatter fields) and embedded
with `qwen3-embedding:0.6b`. The result is saved to `index.json`.

Each chunk has two text forms: `content` (the bare chunk, which the LLM reads) and `text` (the
chunk prefixed with its folder, file, and section, which is used for searching).

**Answering a question.**

1. **Two searches.** Embedding (meaning-based) search and BM25 (keyword) search each return their
   top 30 chunks.
2. **Merge.** The two lists are combined with reciprocal rank fusion.
3. **Rerank.** `Qwen3-Reranker-0.6B` scores every merged chunk from 0 to 1. Chunks below `0.3` are
   dropped, and the best 8 are kept.
4. **Prompt.** The model gets the system prompt from `llm.yaml`, plus a user message containing the
   date, the announcements, the chunks, and the question.
5. **Answer.** The reply is streamed from Ollama.

If no chunk passes the cutoff, the prompt says `(No additional relevant document chunks were
retrieved.)` and the model still gets the date and announcements. With `USE_RERANKING = False`, the
top 8 by fusion score are used and there is no cutoff.

The user message looks like this:

```
<current_date>Friday, November 6, 2026</current_date>
<most_recent_announcements>...</most_recent_announcements>
<retrieved_context>
  <document>
    <source>housing/move-out.md</source>
    <date_extracted>2026-11-21T19:07:54-06:00</date_extracted>
    <header>Housing > Deadlines</header>
    <context>Residents must check out by noon...</context>
  </document>
  ...
</retrieved_context>
<student_question>...</student_question>
```

Every frontmatter field gets its own tag. The `<header>` tag appears only when the chunk has a
header, and a file with no frontmatter gets its file path as `<source>` and no date tag.

**Announcements.** `announcementCache.py` runs a background thread that fetches the latest
announcements at startup and then every 60 minutes. It rewrites its cache file (`announcements.md`)
only when the content has changed. The full text goes into every prompt.

---

## Setup

You need Python 3.10 or newer and a running Ollama.

```
pip install -U ollama numpy pyyaml
pip install torch transformers        # reranker (not needed if USE_RERANKING = False)
pip install pandas tqdm               # evaluation script only

ollama pull qwen3-embedding:0.6b
ollama pull qwen3:30b-a3b-instruct-2507-q4_K_M    # must match "model" in llm.yaml
ollama pull qwen3:8b                              # evaluation judge only
```

The reranker (`Qwen/Qwen3-Reranker-0.6B`, about 1.2 GB) downloads automatically from Hugging Face the
first time a question is reranked. Reranking is not required (Leo will default to straight RRF if reranking is disabled), but it does greatly increase retrieval quality.

**`config/llm.yaml`** is required. All keys below are read, and a missing one raises an error. The
values shown are examples:

```yaml
model: qwen3:30b-a3b-instruct-2507-q4_K_M
temperature: 0.2
top_p: 0.8
top_k: 20
min_p: 0.0
max_answer_tokens: 768
system_prompt: |
  Your rules for the assistant go here.
```

**GPU notes.** The reranker runs through PyTorch, not Ollama, and uses a GPU automatically when
PyTorch can run on it (otherwise it falls back to the CPU and prints a note).

- A plain `pip install torch` on Windows is often a CPU-only build.
- Recent PyTorch CUDA builds dropped GTX 10-series (Pascal) cards. The CUDA 12.6 build still works:
  `pip install torch==2.14.0 --index-url https://download.pytorch.org/whl/cu126`
- If loading the reranker quits silently on Windows, that is a known transformers 5 problem. The
  script already works around it; if it persists, try `pip install "transformers<5"`.

---

## Usage

**Chat in the terminal** (from the folder containing `rag/` and `external_ingestion/`):

```
python -m rag.leo_system
python -m rag.leo_system --reindex     # rebuild the index first
```

Each question prints the retrieved passages (source, rerank score, and RRF score x 100) and then
streams the answer. Press Enter on a blank line to quit.

**Reindexing.** The index rebuilds on its own only when the embedding model, chunk size, chunk
overlap, document prefix, or chunker version changes. It does not notice edited, added, or deleted
documents, so run with `--reindex` (or delete `index.json`) after changing anything in `data/`.

**From Python:**

```python
from rag.leo_system import answer, retrieve

answer("When is the cafe open on Fridays?")      # -> the full reply as a string, nothing printed

retrieve("When is the cafe open on Fridays?")
# -> chunks that would reach the LLM, best first (reranker order):
# [{"scores": {"rerank": 0.97, "rrf": 0.0328, "dense_rank": 1, "sparse_rank": 4},
#   "chunk":  {"metadata": {...}, "header": "...", "content": "...", "text": "..."}}, ...]
```

`answer()` runs exactly the same pipeline as the CLI. `retrieve()` returns an empty list if nothing
passes the cutoff, and `rrf` is the raw score. Both raise `ValueError` on a blank question. The
index loads on the first call and is then reused.

**Evaluating answers.** Put `LeoResponseEvalAnswerable.csv` next to `responseEval.py`, with the
columns `id`, `question`, and `ground_truth`, then run `python responseEval.py`. For each row it gets
Leo's answer and has a judge model (`qwen3:8b`) score it from 1 to 5 for correctness, relevance, and
completeness. Results go to `leo_response_evaluation_results.csv` (your columns, plus the answer,
scores, the judge's reasoning, an overall score, and any error), and averages are printed.

---

## Writing documents for Leo

Optional frontmatter at the very top of a file becomes metadata included in the chunk's XML tags:

```markdown
---
source: "https://www.example.edu/housing/move-out"
date_extracted: "2026-11-21T19:07:54-06:00"
---
# Housing
## Move-out
Residents must check out by noon on the last day of finals.
```

- **Every frontmatter field is shown to the LLM** exactly as written, so keep out anything you
  would not want repeated.
- **`source`** is what the model can cite. Without it, the source is the file's path inside `data/`.
- **Headings** are markdown `#` lines and short lines ending in `?`. Everything after a heading
  belongs to it until the next heading, so start a new heading at each topic change.
- **Write each passage to stand alone.** Name the subject every time ("The Writing Center is open
  Monday to Thursday...", not "It is open..."), use full sentences instead of tables, keep a rule
  with its exceptions, use real dates, and use the words students actually use.
- **Keep one source of truth per fact,** and remove outdated files.

---

## Settings you are most likely to change

Constants at the top of `leo_system.py` (each is commented there):

| Setting | Default | Effect |
|---|---|---|
| `TOP_K_DENSE`, `TOP_K_SPARSE` | 30, 30 | Candidates from each search; lower them for faster reranking |
| `TOP_K_FUSED` | 8 | Most chunks sent to the LLM |
| `USE_RERANKING` | `True` | Turn the reranker off to skip it entirely |
| `RERANK_MIN_SCORE` | 0.3 | Reranked chunks scoring below this are dropped |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | 500, 80 | Chunk length and overlap (changing them triggers a rebuild) |
| `NUM_CTX` | 16384 | LLM context window in tokens |
| `RERANK_DEVICE`, `RERANK_DTYPE`, `RERANK_BATCH` | auto, auto, 16 | Where and how the reranker runs |
| `EMBED_TASK`, `RERANK_TASK` | campus Q&A sentence | Instruction given to the embedder and reranker |

The model, temperature, sampling settings, answer length cap, and system prompt are in `llm.yaml`.

---

## Things to know

- **Announcements use context.** They are sent in full with every question, and Ollama silently
  truncates prompts that exceed `NUM_CTX`. To check, look at `prompt_eval_count` in the last
  streamed chunk (it should be well below `NUM_CTX`) and at `done_reason` (`length` means the answer
  hit the token cap).
- **`RERANK_MIN_SCORE` is tuned, not universal.** Scores depend on `RERANK_TASK` and the chunk text,
  so recheck the value after changing either, or after changing the documents.
- **Reranking is the slowest step.** Up to 60 chunks are scored per question, and the first question
  also loads the model.
- **The answer length cap is `max_answer_tokens` in `llm.yaml`.** The `MAX_ANSWER_TOKENS` constant in
  `leo_system.py` is not used.
- **Call it outside an event loop at first.** `load_index()` uses `asyncio.run()` to start the
  announcement worker, so the first `answer()`/`retrieve()` call fails inside a running event loop.
  Load the index at startup, or call through `asyncio.to_thread(...)`.
- **`announcementCache.py` run on its own exits immediately,** because its worker is a daemon thread.
  For a one-off refresh use `asyncio.run(refresh_announcements())`. Announcements may also be empty
  until the first background fetch finishes.
- **The evaluation judge never sees the retrieved chunks.** It grades answers against the ground
  truth, so it measures answer quality, not retrieval. Results also shift with the date and live
  announcements.
- Only `.txt` and `.md` files are indexed, and keyword search is English-only with no stemming.

---

## For LLMs and AI coding assistants

- **Prompt and model settings live in `config/llm.yaml`,** not in the code. Retrieval and prompt
  building are in `leo_system.py`.
- **Keep the CLI and the wrappers equivalent.** Put shared logic in `retrieve_chunks`,
  `build_messages`, and `generate_stream`, not in one caller.
- **`retrieve_chunks` and `retrieve` are different functions.** The first is internal and returns flat
  dicts (`rrf_score`, `rerank_score`, `dense_rank`, `sparse_rank`, plus the record). The second is the
  public wrapper that returns `{"scores": ..., "chunk": ...}`.
- **Record shape:** `{"metadata": {...}, "header": str, "content": str, "text": str}`, with
  `metadata["source"]` always present. `text` is for embedding, BM25, and reranking; `content` is for
  the LLM.
- **If you change chunking, frontmatter, or record logic, bump `"chunker"` in `index_meta()`** so old
  indexes rebuild. Changing `DOC_PREFIX` or the embedding model also rebuilds; changing `QUERY_PREFIX`
  does not.
- **The RRF score is stored raw.** It is multiplied by 100 only when the CLI prints it.
- **`format_document()` rules:** one tag per metadata field, `<header>` only for a non-empty header,
  and `document`, `header`, and `context` are reserved names (prefixed with `meta_` if a frontmatter
  key collides).
- **With `USE_RERANKING = False`, rerank scores are `None`;** never compare them to the cutoff.
- **Keep `torch` and `transformers` imports inside `get_reranker()` / `rerank_scores()`,** so the
  system runs without them when reranking is off. Keep the `HF_DEACTIVATE_ASYNC_LOAD` line; it is a
  Windows crash workaround.
- **Source files use Windows (CRLF) line endings.** Preserve them when editing.

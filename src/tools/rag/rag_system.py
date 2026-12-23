"""
    pip install -U ollama numpy chromadb
    pip install torch transformers
    ollama pull qwen3-embedding:0.6b
    ollama pull qwen3:30b-a3b-instruct-2507-q4_K_M

    Put .txt / .md files in ./data
    A file may start with YAML frontmatter (--- fenced); its fields go to the LLM, and "source" is the
    chunk source (a file without one uses its file path)
    python leo_system.py
    --reindex [directory]   (clear the vector db and re-ingest from a directory; default ./data)
"""

import json
import math
import re
import sys
from collections import Counter
from datetime import date, datetime
from pathlib import Path

import chromadb
import numpy as np
import ollama
import yaml
from chromadb.config import Settings

from tools.announcements.announcementCache import get_cached_announcements_content

# ---- Config ----------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[3]
DOCS_DIR = ROOT_DIR / Path("data")
CHROMA_DIR = ROOT_DIR / Path("chroma_db")   # where the local vector database is stored
CHROMA_COLLECTION = "leo_chunks"            # name of the collection holding every chunk
CHROMA_HOST = None                          # set (with CHROMA_PORT) to use a Chroma server instead of a local folder
CHROMA_PORT = 8000

EMBED_MODEL = "qwen3-embedding:0.6b"
# Qwen3-Embedding is instruction-aware: documents are embedded as-is, and every query gets
# a one-sentence task description in front of it (format: "Instruct: <task>\nQuery:<question>").
# Ollama does not add this for you. Keep the task in English and describe the real use case.
# If you switch embedding models, update these to match that model's card.
EMBED_TASK = "Given a student's question about campus services, people, or policies, retrieve the passages that answer it"
DOC_PREFIX = ""
QUERY_PREFIX = f"Instruct: {EMBED_TASK}\nQuery:"

MAX_ANSWER_TOKENS = 768   # cap on answer length; generation is the slow part on CPU
KEEP_ALIVE = "30m"        # keep models loaded in RAM between questions

CHUNK_SIZE = 500          # characters per chunk
CHUNK_OVERLAP = 80        # characters repeated between neighboring chunks of one section
TOP_K_DENSE = 20          # chunks taken from dense (embedding) retrieval
TOP_K_SPARSE = 20         # chunks taken from sparse (BM25 keyword) retrieval
TOP_K_FUSED = 5           # most chunks passed to the LLM (best by rerank score, or by RRF score if not reranking)
USE_RERANKING = True      # True: rerank every fused chunk; False: take the top TOP_K_FUSED by RRF score
RERANK_MIN_SCORE = 0.1    # reranked chunks scoring below this are not given to the LLM (ignored if USE_RERANKING is False)
RRF_K = 60                # reciprocal rank fusion constant: score = 1 / (RRF_K + rank)
BM25_K1 = 1.5             # BM25 term-frequency saturation
BM25_B = 0.75             # BM25 document-length normalization
NUM_CTX = 16384           # LLM context window (tokens); must fit the final chunks (~150 tokens each) plus the prompt
RERANK_MODEL = "Qwen/Qwen3-Reranker-0.6B"   # downloaded from Hugging Face on first use
# RERANK_TASK = "Given a student's question about campus services, people, or policies, retrieve the passages that answer it"
RERANK_TASK = "Given a student's question or search phrase about campus services, people, offices, or policies, retrieve passages that answer it or give information about the specific person, office, or topic it names"
RERANK_BATCH = 8         # chunks scored per forward pass; lower it if the GPU runs out of memory
RERANK_MAX_LENGTH = 1024  # max tokens per (instruction + question + chunk)
RERANK_DEVICE = "auto"     # "auto" uses a GPU if one is usable; or force "cuda" / "cpu"
RERANK_DTYPE = "auto"      # "auto" picks the best for your GPU; or "float32" / "float16" / "bfloat16"
EXTENSIONS = {".txt", ".md"}


# Load llm.yaml into a dictionary
with open(ROOT_DIR / "config" / "llm.yaml", 'r') as file:
    llm_config = yaml.safe_load(file)


# ---- Model calls (swap these functions when moving to AWS) ------------------
def _embed(texts: list[str]) -> np.ndarray:
    response = ollama.embed(model=EMBED_MODEL, input=texts, keep_alive=KEEP_ALIVE)
    return np.array(response["embeddings"], dtype=np.float32)


def embed_documents(texts: list[str]) -> np.ndarray:
    """Embed document chunks (adds the document prefix)."""
    return _embed([DOC_PREFIX + t for t in texts])


def embed_query(query: str) -> np.ndarray:
    """Embed a user question (adds the query prefix)."""
    return _embed([QUERY_PREFIX + query])[0]

def _trim_start(pieces):
    """Strip leading whitespace from the start of the whole reply."""
    started = False
    for piece in pieces:
        if not started:
            piece = piece.lstrip()
            if not piece:
                continue
            started = True
        yield piece

def generate_stream(messages: list[dict]):
    """Yield the LLM's reply piece by piece so text appears as it is produced."""
    stream = ollama.chat(
        model=llm_config['model'],
        messages=messages,
        stream=True,
        keep_alive=KEEP_ALIVE,
        think=False,
        options={
            "num_predict": llm_config['max_answer_tokens'],
            "temperature": llm_config['temperature'],
            "top_p": llm_config['top_p'],
            "top_k": llm_config['top_k'],
            "min_p": llm_config['min_p'],
            "num_ctx": NUM_CTX,
            "think": False
            },
        
    )
    yield from _trim_start(chunk["message"]["content"] for chunk in stream)


# ---- Ingestion --------------------------------------------------------------
# A file may start with YAML frontmatter: a block fenced by "---" lines at the very top, e.g.
#   ---
#   source: "https://example.edu/page"
#   date_extracted: "2026-11-21T19:07:54-06:00"
#   ---
FRONTMATTER = re.compile(r"\A---[ \t]*\n(?:(.*?)\n)??(?:---|\.\.\.)[ \t]*(?:\n|\Z)", re.DOTALL)


def _to_text(value) -> str:
    """A frontmatter value as plain text (dates keep ISO format, lists are comma-joined)."""
    if isinstance(value, date):  # also covers datetime; YAML turns unquoted timestamps into these
        return value.isoformat()
    if isinstance(value, (list, tuple)):
        return ", ".join(t for t in (_to_text(v) for v in value) if t)
    return "" if value is None else str(value).strip()


def extract_frontmatter(text: str) -> tuple[dict, str]:
    """Split YAML frontmatter from the body of a file.

    Returns ({field: text}, body). Fields with empty values are dropped. If the file has no
    valid frontmatter (no fence, bad YAML, or not a key/value block), returns ({}, text unchanged).
    """
    text = text.lstrip("\ufeff")  # drop a byte-order mark if the editor added one
    match = FRONTMATTER.match(text)
    if not match:
        return {}, text
    try:
        data = yaml.safe_load(match.group(1) or "")
    except yaml.YAMLError:
        return {}, text
    if data is None:  # an empty block between the fences
        data = {}
    if not isinstance(data, dict):
        return {}, text
    fields = {}
    for key, value in data.items():
        value = _to_text(value)
        if value:
            fields[str(key)] = value
    return fields, text[match.end():]


# Abbreviations that end in a period but do not end a sentence.
ABBREVIATIONS = {"a.m.", "p.m.", "dr.", "mr.", "mrs.", "ms.", "prof.", "st.", "ave.",
                 "blvd.", "rm.", "dept.", "e.g.", "i.e.", "vs."}
# A sentence break (. ! ? then whitespace then a capital/digit/quote) or any line break.
BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n")
MD_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


def split_units(text: str) -> list[tuple[int, int]]:
    """Return (start, end) spans of sentences/lines, keeping the original whitespace."""
    spans, start = [], 0
    for m in BOUNDARY.finditer(text):
        piece = text[start:m.start()]
        words = piece.split()
        # Don't split after an abbreviation such as "p.m." or "Dr." (a line break still splits).
        if "\n" not in m.group() and words and words[-1].lower() in ABBREVIATIONS:
            continue
        if piece.strip():
            spans.append((start, m.start()))
        start = m.end()
    if text[start:].strip():
        spans.append((start, len(text)))

    # Break any single run of text longer than a chunk at a word boundary.
    out = []
    for s, e in spans:
        while e - s > CHUNK_SIZE:
            cut = text.rfind(" ", s, s + CHUNK_SIZE)
            cut = cut if cut > s else s + CHUNK_SIZE
            out.append((s, cut))
            s = cut
        out.append((s, e))
    return out


def pack_chunks(body: str) -> list[str]:
    """Pack whole sentences/lines into chunks of up to CHUNK_SIZE characters.

    Neighboring chunks repeat up to CHUNK_OVERLAP characters, in whole sentences.
    """
    units = split_units(body)
    chunks, i = [], 0
    while i < len(units):
        j = i
        while j + 1 < len(units) and units[j + 1][1] - units[i][0] <= CHUNK_SIZE:
            j += 1
        chunks.append(body[units[i][0]:units[j][1]].strip())
        if j + 1 >= len(units):
            break
        nxt = j + 1  # step back over trailing units that fit in the overlap
        while nxt - 1 > i and units[j][1] - units[nxt - 1][0] <= CHUNK_OVERLAP:
            nxt -= 1
        i = nxt
    return chunks


def parse_sections(text: str) -> list[tuple[str, str]]:
    """Split a document into (heading, body) sections.

    A heading is a markdown '#' line or a short line ending in '?'. Markdown headings
    nest, so a section can be labeled 'Housing > Move-out > Deadlines'.
    """
    sections, trail, leaf, body = [], {}, "", []

    def label() -> str:
        return " > ".join([trail[k] for k in sorted(trail)] + ([leaf] if leaf else []))

    def flush():
        content = "\n".join(body).strip()
        if content:
            sections.append((label(), content))
        body.clear()

    for line in text.splitlines():
        stripped = line.strip()
        md = MD_HEADING.match(stripped)
        if md:
            flush()
            level = len(md.group(1))
            trail = {k: v for k, v in trail.items() if k < level}
            trail[level], leaf = md.group(2), ""
        elif 0 < len(stripped) <= 120 and stripped.endswith("?"):
            flush()
            leaf = stripped
        else:
            body.append(line)
    flush()
    return sections


def chunk_document(rel_path: Path, text: str, metadata: dict) -> list[dict]:
    """Chunk one file and pair every chunk with its metadata.

    Each record holds: metadata (source plus any other frontmatter fields), header (the section
    heading, "" if none), content (the bare chunk, shown to the LLM) and text (folder > file >
    section, then the chunk; this is what gets embedded, keyword-searched and reranked, so it
    still makes sense on its own).
    """
    where = [p.replace("-", " ").replace("_", " ") for p in rel_path.with_suffix("").parts]
    records = []
    for header, body in parse_sections(text):
        context = " > ".join(where + ([header] if header else []))
        for chunk in pack_chunks(body):
            records.append({"metadata": dict(metadata), "header": header,
                            "content": chunk, "text": f"{context}\n{chunk}"})
    return records


def index_meta() -> dict:
    """Settings that change the vectors; the database records them so a mismatch can be reported."""
    return {
        "embed_model": EMBED_MODEL,
        "doc_prefix": DOC_PREFIX,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "chunker": "sections-v3",  # bump when chunking logic changes
    }


# ---- Vector database (Chroma) ----------------------------------------------
def _get_client():
    """Open Chroma: a local folder, or a Chroma server if CHROMA_HOST is set."""
    settings = Settings(anonymized_telemetry=False)
    if CHROMA_HOST:
        return chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT, settings=settings)
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR), settings=settings)


def _new_collection(client):
    """Create the empty collection with cosine distance, recording the index settings on it."""
    try:  # newer Chroma versions
        return client.create_collection(CHROMA_COLLECTION, embedding_function=None, metadata=index_meta(),
                                        configuration={"hnsw": {"space": "cosine"}})
    except Exception:  # older versions take the distance function in the metadata
        return client.create_collection(CHROMA_COLLECTION, embedding_function=None,
                                        metadata={**index_meta(), "hnsw:space": "cosine"})


def read_documents(directory: Path) -> list[dict]:
    """Read and chunk every .txt / .md file under a directory (same chunking as always).

    Each record has: id, seq (global order), metadata, header, content, text.
    """
    records = []
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() not in EXTENSIONS:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        fields, text = extract_frontmatter(text)  # frontmatter, if any, is removed from the text
        rel_path = path.relative_to(directory)
        metadata = {"source": rel_path.as_posix(), **fields}  # the file's own "source" field wins
        for n, record in enumerate(chunk_document(rel_path, text, metadata)):
            record["id"] = f"{rel_path.as_posix()}#{n}"
            record["seq"] = len(records)
            records.append(record)
    return records


def rebuild_database(directory: str | Path = DOCS_DIR) -> int:
    """Clear the vector database and ingest every .txt / .md file under `directory`.

    Chunking, frontmatter handling and embeddings are exactly as before; only the storage changed.
    Everything is read and embedded BEFORE the old data is deleted, so an empty or missing directory
    (or a failed embedding call) leaves the existing database untouched. Returns the number of
    chunks stored. In this process the next question reloads automatically. Another running process
    reloads on its own only if the chunk count changed (or the collection was replaced), so restart
    it after a rebuild that happens to produce the same number of chunks.
    """
    global _index
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Directory not found: {directory}")
    records = read_documents(directory)
    if not records:
        raise ValueError(f"No {', '.join(sorted(EXTENSIONS))} files found in {directory}")

    print(f"Begin embedding {len(records)} chunks")

    vectors = []
    for i in range(0, len(records), 32):  # batch to keep requests small
        batch = [r["text"] for r in records[i:i + 32]]
        vectors.append(embed_documents(batch))

        embedded = min(i + 32, len(records))
        print(f"\rEmbedding chunks [{embedded} / {len(records)}] ({(embedded / len(records)) * 100:.2f}%)", end="", flush=True)

    print()  # newline when complete
    matrix = np.vstack(vectors)

    client = _get_client()
    try:
        client.delete_collection(CHROMA_COLLECTION)
    except Exception:
        pass  # nothing to delete on the first run
    collection = _new_collection(client)
    for i in range(0, len(records), 500):
        part = records[i:i + 500]
        collection.add(
            ids=[r["id"] for r in part],
            embeddings=matrix[i:i + 500].tolist(),
            documents=[r["text"] for r in part],  # "text" is what BM25 and the reranker use
            metadatas=[{"seq": r["seq"], "header": r["header"], "content": r["content"],
                        "metadata_json": json.dumps(r["metadata"], ensure_ascii=False)} for r in part],
        )

    _index = None  # readers in this process reload on their next call
    print(f"Stored {len(records)} chunks in Chroma collection '{CHROMA_COLLECTION}'")
    return len(records)


def _warn_if_settings_differ(collection) -> None:
    built = collection.metadata or {}
    differs = [k for k, v in index_meta().items() if str(built.get(k, "")) != str(v)]
    if differs:
        print(f"Warning: the database was built with different settings ({', '.join(differs)}); "
              "rebuild it with rebuild_database().")


def load_index() -> tuple[list[dict], "chromadb.Collection"]:
    """Open the Chroma collection and load its chunks into memory (BM25 needs the text).

    Returns (records, collection). The vectors stay in Chroma; dense search queries it directly.
    Raises RuntimeError if the database is missing or empty: build it with rebuild_database().
    """

    client = _get_client()  # problems here (version, locking, server down) show up as they are
    try:
        collection = client.get_collection(CHROMA_COLLECTION, embedding_function=None)
    except Exception as error:
        try:
            names = [getattr(c, "name", c) for c in client.list_collections()]
        except Exception:
            raise error  # can't even list collections, so the original error is the real problem
        if CHROMA_COLLECTION in names:
            raise  # the collection exists, so the original error is the real problem
        where = f"the Chroma server at {CHROMA_HOST}:{CHROMA_PORT}" if CHROMA_HOST else str(CHROMA_DIR)
        raise RuntimeError(f"No collection named '{CHROMA_COLLECTION}' in {where} (found: {names or 'none'}). "
                           "Build it with rebuild_database(<directory>) "
                           "(or: python rag_system.py --reindex <directory>).") from error
    total = collection.count()
    if total == 0:
        raise RuntimeError("The vector database is empty. Build it with rebuild_database(<directory>).")
    _warn_if_settings_differ(collection)

    records = []
    for offset in range(0, total, 1000):
        page = collection.get(include=["documents", "metadatas"], limit=1000, offset=offset)
        for id_, text, meta in zip(page["ids"], page["documents"], page["metadatas"]):
            records.append({"id": id_, "seq": meta["seq"], "text": text, "header": meta["header"],
                            "content": meta["content"], "metadata": json.loads(meta["metadata_json"])})
    records.sort(key=lambda r: r["seq"])  # back to file order
    return records, collection


# ---- Retrieval + answering --------------------------------------------------
# Common words that carry no keyword signal for BM25.
STOPWORDS = {"a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
             "how", "i", "in", "is", "it", "me", "my", "of", "on", "or", "the", "to", "what",
             "when", "where", "which", "who", "will", "with"}
TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric words with stopwords removed (no stemming)."""
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    """Okapi BM25 keyword scoring. The corpus is small, so no external library is needed."""

    def __init__(self, texts: list[str], k1: float = BM25_K1, b: float = BM25_B):
        self.k1, self.b = k1, b
        docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = np.array([sum(d.values()) for d in docs], dtype=np.float32)
        self.avg_len = max(float(self.lengths.mean()), 1.0) if docs else 1.0
        self.postings: dict[str, list[tuple[int, int]]] = {}  # term -> [(chunk index, count)]
        for i, d in enumerate(docs):
            for term, tf in d.items():
                self.postings.setdefault(term, []).append((i, tf))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}

    def scores(self, query: str) -> np.ndarray:
        """Return one BM25 score per chunk (0 for chunks sharing no term with the query)."""
        scores = np.zeros(len(self.lengths), dtype=np.float32)
        for term in set(tokenize(query)):
            for i, tf in self.postings.get(term, []):
                norm = 1 - self.b + self.b * self.lengths[i] / self.avg_len
                scores[i] += self.idf[term] * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return scores


_bm25_cache: dict = {}  # holds the records list it was built from and its BM25 index


def get_bm25(records: list[dict]) -> BM25:
    """Build the BM25 index once per loaded set of records (it is fast and not saved to disk)."""
    if _bm25_cache.get("records") is not records:
        _bm25_cache["bm25"] = BM25([r["text"] for r in records])
        _bm25_cache["records"] = records  # keeping the reference means a freed list's id is never reused
    return _bm25_cache["bm25"]


# ---- Reranking (Qwen3-Reranker-0.6B) -----------------------------------------
# Ollama has no rerank endpoint, so the reranker runs locally through transformers.
# It reads "<instruction> + query + chunk" and answers "yes" or "no"; the score is the
# probability of "yes" (0 to 1). Prompt format is from the model card.
RERANK_PREFIX = ("<|im_start|>system\nJudge whether the Document meets the requirements based on the "
                 "Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\"."
                 "<|im_end|>\n<|im_start|>user\n")
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"



def _gpu_usable(torch) -> bool:
    """True if a CUDA GPU exists AND this PyTorch build ships kernels that can run on it.

    Newer PyTorch CUDA builds dropped older GPUs (e.g. Pascal / GTX 10-series), and on those
    torch.cuda.is_available() is still True but every GPU call fails.
    """
    if not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(0)
    capability = major * 10 + minor
    for arch in torch.cuda.get_arch_list():  # e.g. "sm_60", "sm_90", "compute_120"
        kind, _, digits = arch.partition("_")
        digits = "".join(ch for ch in digits if ch.isdigit())
        if not digits:
            continue
        version = int(digits)
        # Compiled code runs on the same GPU generation (equal or newer minor version);
        # PTX ("compute_XX") also runs on any newer GPU.
        if (kind == "sm" and version // 10 == major and version <= capability) or \
           (kind == "compute" and version <= capability):
            return True
    return False


def _pick_device_and_dtype(torch):
    """Choose where and how to run the reranker (RERANK_DEVICE / RERANK_DTYPE can override)."""
    if RERANK_DEVICE == "cpu":
        device = "cpu"
    else:
        usable = _gpu_usable(torch)
        if RERANK_DEVICE == "cuda" and not usable:
            raise RuntimeError("RERANK_DEVICE is 'cuda' but no GPU this PyTorch build supports was found. "
                               "Install a PyTorch build that matches your GPU, or set RERANK_DEVICE = 'auto'.")
        if not usable and torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            print(f"Note: {name} is not supported by this PyTorch build, so the reranker will run on the CPU. "
                  "Install a PyTorch build that still includes your GPU's architecture.")
        elif not usable and torch.version.cuda is None:
            print("Note: this PyTorch is a CPU-only build, so the reranker will run on the CPU. "
                  "Install a CUDA build of PyTorch to use a GPU.")
        device = "cuda" if usable else "cpu"

    if RERANK_DTYPE != "auto":
        dtype = getattr(torch, RERANK_DTYPE)
    elif device == "cuda":
        major = torch.cuda.get_device_capability(0)[0]
        # bfloat16 on Ampere and newer; float16 on Volta/Turing; float32 on Pascal, whose float16 is very slow.
        dtype = torch.bfloat16 if major >= 8 else torch.float16 if major == 7 else torch.float32
    else:
        dtype = torch.float32
    return device, dtype




import threading

_reranker = None
_reranker_lock = threading.Lock()


def get_reranker():
    """Load the reranker once; the first question after startup pays the load time."""
    global _reranker

    if _reranker is None:
        with _reranker_lock:
            if _reranker is None:
                import os
                import torch

                # transformers 5 loads model weights on a thread pool, which hard-crashes
                # on some Windows setups. Force loading on the main thread instead.
                os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

                from transformers import AutoModelForCausalLM, AutoTokenizer

                device, dtype = _pick_device_and_dtype(torch)

                print(
                    f"Loading reranker {RERANK_MODEL} on {device} "
                    f"({str(dtype).replace('torch.', '')}), first question only..."
                )

                tokenizer = AutoTokenizer.from_pretrained(
                    RERANK_MODEL, padding_side="left"
                )
                model = (
                    AutoModelForCausalLM.from_pretrained(RERANK_MODEL)
                    .to(device=device, dtype=dtype)
                    .eval()
                )

                _reranker = (
                    tokenizer,
                    model,
                    tokenizer.convert_tokens_to_ids("yes"),
                    tokenizer.convert_tokens_to_ids("no"),
                )

    return _reranker


# Drop-in replacement for rerank_scores() in leo_system.py (get_reranker() is unchanged).
# It uses RERANK_PREFIX, RERANK_SUFFIX, RERANK_TASK, RERANK_BATCH and RERANK_MAX_LENGTH from that file.


def _score_batch(pairs: list[str], tokenizer, model, yes_id: int, no_id: int,
                 prefix: list[int], suffix: list[int]) -> list[float]:
    """Score one batch of "instruction + query + document" strings (probability of "yes")."""
    import torch
    inputs = tokenizer(pairs, padding=False, truncation="longest_first", return_attention_mask=False,
                       max_length=RERANK_MAX_LENGTH - len(prefix) - len(suffix))
    for j, ids in enumerate(inputs["input_ids"]):
        inputs["input_ids"][j] = prefix + ids + suffix
    inputs = tokenizer.pad(inputs, padding=True, return_tensors="pt", max_length=RERANK_MAX_LENGTH)
    inputs = {key: value.to(model.device) for key, value in inputs.items()}
    with torch.no_grad():
        # logits_to_keep=1 computes the vocabulary scores (about 152,000 per token) for the LAST
        # token only. The default computes them for every token in the batch, which takes
        # gigabytes of GPU memory (16 chunks x 350 tokens x 152k x 4 bytes is about 3.4 GB).
        logits = model(**inputs, logits_to_keep=1).logits[:, -1, :].float()
    pair_logits = torch.stack([logits[:, no_id], logits[:, yes_id]], dim=1)
    return torch.nn.functional.log_softmax(pair_logits, dim=1)[:, 1].exp().tolist()


def rerank_scores(query: str, texts: list[str]) -> list[float]:
    """Return one relevance score (probability of "yes", 0 to 1) per text for this query.

    Scores come back in the same order as `texts`. Texts are scored in batches of similar length
    to limit padding. If the GPU runs out of memory, the batch size is halved and the batch is
    retried. When finished, cached GPU memory is handed back so other programs sharing the GPU
    (such as Ollama) can use it.
    """
    import torch
    tokenizer, model, yes_id, no_id = get_reranker()
    prefix = tokenizer.encode(RERANK_PREFIX, add_special_tokens=False)
    suffix = tokenizer.encode(RERANK_SUFFIX, add_special_tokens=False)

    # Score similar-length texts together so a single long chunk doesn't pad a whole batch.
    by_length = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    pairs = [f"<Instruct>: {RERANK_TASK}\n<Query>: {query}\n<Document>: {texts[i]}" for i in by_length]

    scores, start, batch = [], 0, RERANK_BATCH
    while start < len(pairs):
        chunk = pairs[start:start + batch]
        try:
            scores += _score_batch(chunk, tokenizer, model, yes_id, no_id, prefix, suffix)
            start += len(chunk)
        except Exception as error:
            # Out of GPU memory is recoverable: free cached memory and try a smaller batch.
            if "out of memory" not in str(error).lower() or batch == 1:
                raise
            torch.cuda.empty_cache()
            batch = max(1, batch // 2)
            print(f"Reranker ran out of GPU memory; retrying with batches of {batch}.")

    if model.device.type == "cuda":
        torch.cuda.empty_cache()  # return cached memory to the driver

    ordered = [0.0] * len(texts)  # put the scores back in the caller's order
    for position, original_index in enumerate(by_length):
        ordered[original_index] = scores[position]
    return ordered


def retrieve_chunks(query: str, records: list[dict], collection,
             k_dense: int = TOP_K_DENSE, k_sparse: int = TOP_K_SPARSE,
             k_final: int = TOP_K_FUSED) -> list[dict]:
    """Hybrid retrieval, optionally followed by reranking.

    Dense (embeddings, searched in Chroma) and sparse (BM25) results are merged with reciprocal
    rank fusion (RRF). If USE_RERANKING, every fused chunk is reranked, chunks scoring below RERANK_MIN_SCORE are
    dropped, and the best k_final of the rest are returned (so fewer than k_final, or none, can come
    back); otherwise the k_final chunks with the highest RRF score are returned.
    """
    # Dense: Chroma returns the nearest chunk embeddings (cosine distance), best first.
    found = collection.query(query_embeddings=[embed_query(query).tolist()],
                             n_results=min(k_dense, len(records)), include=["distances"])
    position = {r["id"]: i for i, r in enumerate(records)}
    dense_top = [position[id_] for id_ in found["ids"][0] if id_ in position]

    # Sparse: BM25 keyword scores. Chunks sharing no query term (score 0) are left out.
    sparse_scores = get_bm25(records).scores(query)
    sparse_top = [int(i) for i in np.argsort(sparse_scores)[::-1][:k_sparse] if sparse_scores[i] > 0]

    # Reciprocal rank fusion: each list adds 1 / (RRF_K + rank) to a chunk's score.
    dense_rank = {i: r for r, i in enumerate(dense_top, start=1)}
    sparse_rank = {i: r for r, i in enumerate(sparse_top, start=1)}
    fused = {}
    for ranks in (dense_rank, sparse_rank):
        for i, r in ranks.items():
            fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + r)

    # Every fused chunk, best RRF first (so reranking ties keep their RRF order).
    candidates = sorted(fused, key=fused.get, reverse=True)
    if USE_RERANKING:
        relevance = rerank_scores(query, [records[i]["text"] for i in candidates])
        order = sorted(range(len(candidates)), key=lambda n: relevance[n], reverse=True)
        order = [n for n in order if relevance[n] >= RERANK_MIN_SCORE][:k_final]
    else:
        relevance = [None] * len(candidates)  # no rerank score without reranking
        order = list(range(len(candidates)))[:k_final]  # candidates are already in RRF order

    return [{**records[candidates[n]], "rrf_score": fused[candidates[n]], "rerank_score": relevance[n],
             "dense_rank": dense_rank.get(candidates[n]), "sparse_rank": sparse_rank.get(candidates[n])}
            for n in order]


RESERVED_TAGS = {"document", "header", "context"}  # tag names the prompt format already uses


def xml_tag(name: str) -> str:
    """Turn a frontmatter key into a safe XML tag name."""
    tag = re.sub(r"\W+", "_", name.strip()).strip("_") or "field"
    if tag[0].isdigit():
        tag = "_" + tag
    return "meta_" + tag if tag.lower() in RESERVED_TAGS else tag


def format_document(h: dict) -> str:
    """Wrap one chunk in XML tags for the LLM.

    Every metadata field (the source, plus any other frontmatter field the file defines) gets its
    own tag. A header tag is added only if the chunk has a header, then the chunk itself.
    """
    parts = [f"<{xml_tag(k)}>{v}</{xml_tag(k)}>" for k, v in h["metadata"].items()]
    if h.get("header"):
        parts.append(f"<header>{h['header']}</header>")
    parts.append(f"<context>{h['content']}</context>")
    return "<document>\n" + "\n".join(parts) + "\n</document>"


def current_date_string() -> str:
    """Today's date with the weekday, e.g. "Friday, November 6, 2026"."""
    now = datetime.now()
    return f"{now:%A}, {now:%B} {now.day}, {now.year}"


def build_messages(query: str, hits: list[dict]) -> list[dict]:
    context = "\n\n".join(format_document(h) for h in hits)

    if not context:
        context = "(No additional relevant document chunks were retrieved.)"

    user_content = f"""\
    <current_date>
    {current_date_string()}
    </current_date>
    
    <most_recent_announcements>
    {get_cached_announcements_content()}
    </most_recent_announcements>

    <retrieved_context>
    {context}
    </retrieved_context>

    <student_question>
    {query}
    </student_question>
    """
    

    return [
        {"role": "system", "content": llm_config['system_prompt']},
        {"role": "user", "content": user_content}
    ]


# ---- Public API (call these from other code instead of using the CLI) -------
_index = None  # (records, collection); loaded on first use, then reused for every call


def _get_index() -> tuple[list[dict], "chromadb.Collection"]:
    """Load the chunks from Chroma once and reuse them. Reloads if the database has been rebuilt."""
    global _index
    if _index is not None:
        try:
            if _index[1].count() == len(_index[0]):
                return _index
        except Exception:
            pass  # the collection was replaced by a rebuild; reload below
    _index = load_index()
    return _index


def _clean_question(question: str) -> str:
    question = question.strip()
    if not question:
        raise ValueError("question must be a non-empty string")
    return question


_positions_cache: dict = {}  # holds the records list it was built from and its id -> position map


def _positions(records: list[dict]) -> dict[str, int]:
    """Map chunk id -> position in `records` (built once per loaded set of records)."""
    if _positions_cache.get("records") is not records:
        _positions_cache["positions"] = {r["id"]: i for i, r in enumerate(records)}
        _positions_cache["records"] = records  # keeping the reference means a freed list's id is never reused
    return _positions_cache["positions"]


def _neighbor_ids(chunk_id: str) -> tuple[str, str] | None:
    """The ids of the chunks just before and after this one in the same file.

    Ids look like "<file path>#<n>", so changing only n can never leave the file. Returns None
    if the id does not have that form.
    """
    file_key, _, number = chunk_id.rpartition("#")
    if not file_key or not number.isdigit():
        return None
    n = int(number)
    return f"{file_key}#{n - 1}", f"{file_key}#{n + 1}"


def _chunk_view(record: dict, positions: dict[str, int]) -> dict:
    """What an agent sees for a chunk: id, metadata, header, content, and whether neighbors exist."""
    previous_id, next_id = _neighbor_ids(record["id"]) or ("", "")
    return {"id": record["id"], "metadata": dict(record["metadata"]), "header": record["header"],
            "content": record["content"], "has_previous": previous_id in positions,
            "has_next": next_id in positions}


def get_neighbor_chunk(chunk_id: str, direction: str = "next") -> dict:
    """Return the chunk immediately before or after a chunk, always within the same document.

    Use this when a retrieved chunk is cut off (it ends mid-sentence or mid-list, or its header
    suggests there is more) to read the text around it.

    Args:
        chunk_id: The "id" of a chunk returned by retrieve() or by this function.
        direction: "previous" or "next".

    Returns the neighbor in the same shape as retrieve(verbose=False) (id, metadata, header, content,
    has_previous, has_next) plus "same_section": True if it has the same header as the chunk you
    started from. Neighboring chunks can share up to a few dozen characters at the boundary.

    If there is no such chunk, returns {"message": ..., "id": chunk_id} instead (the start or end of
    the document was reached). If the id or direction is invalid, returns {"error": ...}.
    """
    chunk_id = str(chunk_id).strip()
    direction = str(direction).strip().lower()
    if direction not in ("previous", "next"):
        return {"error": f"direction must be 'previous' or 'next', not '{direction}'."}
    records, _ = _get_index()
    positions = _positions(records)
    if chunk_id not in positions:
        return {"error": f"Unknown chunk id '{chunk_id}'. Use an id returned by retrieve()."}

    origin = records[positions[chunk_id]]
    previous_id, next_id = _neighbor_ids(chunk_id) or ("", "")
    position = positions.get(previous_id if direction == "previous" else next_id)
    # The id already keeps us inside the file; comparing sources is a second safeguard.
    if position is None or records[position]["metadata"].get("source") != origin["metadata"].get("source"):
        edge = "first" if direction == "previous" else "last"
        return {"message": f"This is the {edge} chunk of the document, so there is no {direction} chunk.",
                "id": chunk_id}

    neighbor = records[position]
    result = _chunk_view(neighbor, positions)
    result["same_section"] = neighbor["header"] == origin["header"]
    return result


def retrieve(question: str, verbose: bool = True) -> list[dict]:
    """Run hybrid retrieval and reranking for a question and return the chunks.

    The list holds the chunks that would be given to the LLM, in the order the reranker chose
    (best first; RRF order if USE_RERANKING is False). Chunks the reranker scored below
    RERANK_MIN_SCORE are left out, so the list can be empty.

    With verbose=False, each item holds only what an agent needs to answer, cite a source, and
    read the text around a chunk:

        {"id": "housing/move-out.md#2",
         "metadata": {"source": "...", "date_extracted": "...", ...},
         "header": "...",
         "content": "...",
         "has_previous": True,
         "has_next": True}

    With verbose=True (default), each item also carries the scores (useful for debugging and
    evaluation), and the chunk dict has the same fields plus "text":

        {"scores": {"rerank": 0.97, "rrf": 0.0328, "dense_rank": 1, "sparse_rank": 4},
         "chunk":  {"id": "...", "metadata": {...}, "header": "...", "content": "...", "text": "...",
                    "has_previous": True, "has_next": True}}

    "id" identifies the chunk for get_neighbor_chunk(). "has_previous" / "has_next" say whether the
    document has a chunk before / after this one. "header" is the section heading ("" if the chunk
    has none) and "content" is the bare chunk. "text" (verbose only) is the chunk preceded by a line
    giving its location (folder > file > section header); it is what is embedded, keyword-searched
    and reranked. "rrf" is the raw RRF score (not multiplied by 100). "rerank" is None when
    reranking is off, and a rank is None if that retriever did not return the chunk.

    Args:
        question: The question to search for. Must not be blank (raises ValueError).
        verbose: If True, return the full dicts with scores. Defaults to True.
    """
    records, collection = _get_index()
    hits = retrieve_chunks(_clean_question(question), records, collection)

    if len(hits) == 0:
        return [{'Retrieval Failed' : f'0 relevant documents found after searching ({question})'}]

    positions = _positions(records)
    if verbose:
        return [{"scores": {"rerank": h["rerank_score"], "rrf": h["rrf_score"],
                            "dense_rank": h["dense_rank"], "sparse_rank": h["sparse_rank"]},
                 "chunk": {**_chunk_view(h, positions), "text": h["text"]}}
                for h in hits]
    return [_chunk_view(h, positions) for h in hits]


def answer(question: str) -> str:
    """Answer one question and return the full reply as a string (nothing is streamed or printed).

    Runs the same pipeline as the CLI: the same retrieval and reranking, prompt and model settings.
    """
    records, collection = _get_index()
    question = _clean_question(question)
    hits = retrieve_chunks(question, records, collection)
    return "".join(generate_stream(build_messages(question, hits))).strip()


# ---- CLI --------------------------------------------------------------------
def main():
    if "--reindex" in sys.argv:  # optional directory after the flag; defaults to DOCS_DIR
        i = sys.argv.index("--reindex")
        has_dir = i + 1 < len(sys.argv) and not sys.argv[i + 1].startswith("--")
        rebuild_database(sys.argv[i + 1] if has_dir else DOCS_DIR)
    records, collection = load_index()
    print(f"Loaded {len(records)} chunks.")
    while True:
        query = input("\nInput >> ").strip()
        if not query:
            break

        # Retrieval is fast, so show what was found right away...
        hits = retrieve_chunks(query, records, collection)
        print(f"\n{len(hits)} Most relevant passages:")
        print("(Note: RRF scores are multiplied by 100 for readability.)")
        if not hits:
            print(f"  None scored at or above RERANK_MIN_SCORE ({RERANK_MIN_SCORE}); no document chunks go to the LLM.")
        for h in hits:
            preview = " ".join(h["text"].split())[:50]
            rerank = f"rerank {h['rerank_score']:.2f} | " if h["rerank_score"] is not None else ""
            print(f"  [{h['metadata']['source']}] ({rerank}RRF {h['rrf_score'] * 100:.2f}) {preview}...")
            print("")

        # ...then stream the generated answer as it is produced.
        print("\nOutput >> ", end="", flush=True)
        for piece in generate_stream(build_messages(query, hits)):
            print(piece, end="", flush=True)
        print()
        print("** Answer Complete **")

if __name__ == "__main__":
    main()
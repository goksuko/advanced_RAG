# Still an ongoing project

## CLI

The command-line interface is invoked through Python Fire:

```powershell
uv run python -m src <command> [options]
```

Build an index from raw files:

```powershell
uv run python -m src index --max_chunk_size 500
```

Search or answer one query:

```powershell
uv run python -m src search "your query" --k 5
uv run python -m src answer "your query" --k 5
```

Expose the local index over a localhost HTTP API:

```powershell
uv run python -m src serve --host 127.0.0.1 --port 8000
```

The API provides `GET /health`, `POST /query`, and `POST /answer`.
Query and answer requests use a JSON body with `query`, optional `k`, and
optional `retrieval_method` (`bm25`, `semantic`, `hybrid`, or
`token_overlap`):

```powershell
Invoke-RestMethod http://127.0.0.1:8000/query `
  -Method Post -ContentType "application/json" `
  -Body '{"query":"How are adapter weights loaded?","k":5}'
Invoke-RestMethod http://127.0.0.1:8000/answer `
  -Method Post -ContentType "application/json" `
  -Body '{"query":"How are adapter weights loaded?","k":5}'
```

The server uses `data/processed/index.json` by default; select another index
with `--index_path`. It binds to `127.0.0.1` by default and does not provide
authentication, so do not expose it on an untrusted network.

Run a dataset and save its results:

```powershell
uv run python -m src search_dataset --dataset_path data/questions.json --k 5 --save_directory data/processed
uv run python -m src answer_dataset --student_search_results_path data/processed/StudentSearchResults.json --save_directory data/processed
```

Evaluate retrieved sources against a ground-truth dataset:

```powershell
uv run python -m src evaluate --student_search_results_path data/processed/StudentSearchResults.json --dataset_path data/questions.json
```

The index command also accepts `--raw_directory` and `--processed_directory`.
It writes `index.json` with the chunks, maximum chunk size, and a SHA-256
fingerprint for each indexed file. Use `--incremental` to reuse chunks from
unchanged files, re-index changed or new files, and remove chunks for deleted
files:

```powershell
uv run python -m src index --raw_directory data/raw --incremental
```

Incremental indexing compares file fingerprints, so it still reads files to
detect content changes but only chunks files that changed. The first run, an
older index without file fingerprints, or a changed chunk-size setting causes
a full rebuild and writes metadata for subsequent incremental runs. Omitting
`--incremental` always performs a full rebuild.
Search commands accept `--index_path`, so input and output locations can be
changed without modifying the source code. Long-running commands display
progress bars with `tqdm`.

## Lexical retrieval choice

The required classic lexical retrieval method is **BM25**.

BM25 is a good fit for this vLLM documentation and source-code corpus because
it gives strong results for exact technical terms such as
`load_lora_adapter`, `skip_sampler_cpu_output`, class names, and configuration
keys. It also handles chunks with different lengths more reliably than a
simple term-frequency score.

BM25 (Best Matching 25) is a classic probabilistic lexical search algorithm
that ranks documents by how relevant they are to a search query. Unlike
semantic search, which uses vector embeddings to match concepts and synonyms,
BM25 relies on exact term matches.

### How BM25 works

BM25 scores a document using three main signals:

- **Term frequency:** how often query terms appear in the document, with
  diminishing returns for repeated occurrences.
- **Term rarity:** how informative each query term is across the collection.
- **Document length:** how the document's length compares with the collection's
  average, so longer documents are not automatically favored.

### Key parameters

BM25 commonly uses two parameters:

- **`k1`** controls how quickly the benefit of repeated term occurrences
  saturates.
- **`b`** controls how strongly document length affects the score.

### BM25 vs. semantic search

| Feature | BM25 (lexical / sparse) | Dense vector search (semantic) |
| --- | --- | --- |
| Matching | Exact keyword or token matches | Concepts, synonyms, and paraphrases |
| Speed and cost | Low compute cost; no embedding generation | Higher compute cost for embeddings and vector search |
| Interpretability | Transparent term-based scoring | Less transparent neural similarity scores |
| Blind spot | May miss synonyms or conceptual phrasing | May miss exact IDs, rare SKUs, or specific jargon |

BM25 improves on basic TF-IDF in two important ways:

1. **Term-frequency saturation:** seeing a term many times does not make a
   chunk proportionally more relevant.
2. **Document-length normalization:** long source-code or documentation chunks
   do not automatically score higher just because they contain more text.

TF-IDF is simpler and may be useful as an educational or diagnostic baseline,
but implementing both methods would add separate indexes, scoring paths,
evaluation cases, and cache invalidation rules without much practical benefit
for the first version.

The planned retrieval progression is:

```text
token-overlap search  -> comparison baseline
BM25                  -> required lexical retrieval
all-MiniLM-L6-v2      -> semantic retrieval
BM25 + semantic       -> hybrid retrieval
```

BM25 and semantic retrieval are complementary: BM25 preserves precision for
exact identifiers, while semantic embeddings improve matching for paraphrases
and conceptually similar questions.

## Semantic retrieval

Indexing also builds a CPU vector index with
`sentence-transformers/all-MiniLM-L6-v2`. The chunk metadata remains in
`index.json`; normalized embeddings and their chunk IDs are stored beside it
in `index.semantic.npz`. The model is downloaded on first use and must be
available locally for offline indexing.

Select dense cosine-similarity retrieval for one query or a dataset with
`--retrieval_method semantic`:

```powershell
uv run python -m src search "How are adapter weights loaded?" --k 5 --retrieval_method semantic
uv run python -m src search_dataset --dataset_path data/questions.json --k 5 --retrieval_method semantic
```

BM25 remains the default. Semantic requests report an error if the model or
vector index is unavailable rather than falling back to lexical retrieval.

Select hybrid retrieval to combine BM25 and dense rankings using reciprocal
rank fusion (RRF). RRF contributes `1 / (60 + rank)` from each ranking, so the
two different score scales do not need normalization. Hybrid retrieval uses
the same semantic model and vector index as semantic-only retrieval and
reports an error if they are unavailable:

```powershell
uv run python -m src search "How are adapter weights loaded?" --k 5 --retrieval_method hybrid
uv run python -m src search_dataset --dataset_path data/questions.json --k 5 --retrieval_method hybrid
uv run python -m src answer "How are adapter weights loaded?" --k 5 --retrieval_method hybrid
```

BM25 remains useful for exact identifiers, while semantic retrieval can
surface conceptually related chunks. Hybrid scores are RRF scores, not BM25
scores or cosine similarities.

## Retrieval caching

Search, dataset-search, and answer commands persist query results in a
SQLite cache beside the selected index (for example,
`data/processed/index.query-cache.sqlite3`). The cache keeps up to 500
least-recently-used results and keys them by query, `k`, retrieval method, and
the current index-file generation. Semantic and hybrid entries also depend
on the semantic vector index. Updating either relevant index file therefore
causes a cache miss. Successful full or incremental indexing also clears the
query cache immediately; changes made outside the index command are handled
by the generation key, with stale entries removed as the cache fills. Delete
the SQLite file to clear the cache manually. Cache hits and misses are
available at debug log level.

Within a running process, BM25 tokenization/index state is reused for the two
most recently searched chunk collections, and the sentence-transformer model
is loaded once and reused for semantic queries.
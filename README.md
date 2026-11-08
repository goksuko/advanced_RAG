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
Search commands accept `--index_path`, so input and output locations can be
changed without modifying the source code. Long-running commands display
progress bars with `tqdm`.
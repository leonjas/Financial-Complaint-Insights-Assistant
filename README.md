# Financial Complaint Insights Assistant

Explore the prepared 2025 credit-card complaint dataset using PostgreSQL statistics and Chroma narrative retrieval. The current ingestion summary records **89,978 complaints**, including **41,516 eligible narratives**. These are snapshot counts, not hardcoded quotas or a training dataset.

## How the components fit together

```text
data/raw/*.csv
  → data_processing.py → PostgreSQL complaints + dataset_metadata
                         ├─ semantic.py / semantic_model.yaml → analytics views
                         └─ rag.py --index-only → Chroma narrative index

User → app.py → tool_calling.py
                ├─ tools.py → predefined, parameterized PostgreSQL calculations
                ├─ text_to_sql.py → semantic context → sql_validation.py → PostgreSQL
                └─ rag.py → question embedding → filtered Chroma search → narratives
              → answer validation/rendering → Streamlit
```

| File | Responsibility |
| --- | --- |
| `data_processing.py` | Read one CSV or all CSVs in a folder; validate IDs, scope and duplicates; transactionally replace the prepared population. |
| `dataset.py` | Shared connection, path, revision, coverage and eligible-narrative access. It does not repeat ingestion. |
| `semantic_model.yaml`, `semantic.py` | Define/install approved analytical views and supply typed schema, definitions, examples and current category values to SQL generation. |
| `tools.py` | Execute parameterized counts, distributions, trends, category discovery and flexible grouped analytics. |
| `text_to_sql.py`, `sql_validation.py` | Generate a SQL plan, validate it, execute under restricted permissions, and describe supported population scopes. |
| `rag.py` | Synchronize the vector index, apply metadata filters, retrieve sources and prepare evidence within a token budget. |
| `llm.py` | Shared embedding client, bounded embedding retries, token counting and a separate direct-RAG answer helper. |
| `tool_calling.py` | Define tools, run the outer agent, preserve conversation scope, and validate/compose answers. |
| `app.py` | Streamlit interface, conversation history and inspectable SQL/narrative results. |
| `tests/` | Deterministic application and evaluator regressions. See evaluation documentation for the distinction from live model evaluation. |

## Run an already prepared project

PostgreSQL is installed directly on macOS; Docker is not required.

```sh
cd "/Users/jasmineyen/Downloads/LLM Project"
source .venv/bin/activate
brew services start postgresql@17
python -m streamlit run app.py
```

Restart Streamlit after Python code changes. Starting the application does not rebuild embeddings.

## First-time setup

On a new machine, create the local PostgreSQL service and dedicated roles:

```sh
brew install postgresql@17
brew services start postgresql@17
"$(brew --prefix postgresql@17)/bin/createuser" --pwprompt --no-superuser --no-createdb --no-createrole complaints_app
"$(brew --prefix postgresql@17)/bin/createdb" --owner=complaints_app complaints
"$(brew --prefix postgresql@17)/bin/createuser" --pwprompt --no-superuser --no-createdb --no-createrole complaints_reader
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` only when `.env` does not already exist. Configure the OpenAI key and both PostgreSQL passwords. Changing `.env` does not change database-role passwords. Local PostgreSQL authentication must be configured separately; use password authentication for these roles rather than assuming a password in `.env` enforces it.

The normal application/ingestion connection uses `POSTGRES_*` settings or `DATABASE_URL`. Generated SQL uses the separate restricted reader, configured by `POSTGRES_READER_*` or `ANALYTICS_DATABASE_URL`. Never point the generated-SQL connection at the ingestion account. For deployment, separate ingestion and application runtime privileges as well.

Place the six source exports in `data/raw/`, then prepare the database and index:

```sh
python data_processing.py
python semantic.py --reader-role complaints_reader
python rag.py --dry-run
# The next command sends new/changed narratives to the embedding API and incurs usage.
python rag.py --index-only
```

`CSV_PATH` can name a folder or a single CSV. Defaults are `TARGET_PRODUCT=Credit card`, `START_DATE=2025-01-01`, `END_DATE=2025-12-31`. Narratives are selected by the stored eligibility flag; no random sample is used. Minimum length and placeholder checks are an eligibility heuristic, not a relevance or truth classifier.

## Data and index maintenance

Stop Streamlit and let active requests finish before ingestion/indexing. Run one index writer, wait for successful synchronization, then restart the app. Revision/fingerprint checks detect stale or incomplete indexes; they do not provide a transaction spanning PostgreSQL and Chroma.

Ingestion validates IDs and collapses identical scoped rows; conflicting duplicate IDs fail before replacing the database. Population replacement, metadata and semantic views commit together. PostgreSQL's `dataset_metadata` summary is authoritative; failure to export the human-readable `phase1_summary.json` produces a warning after a successful database commit.

Indexing reuses matching vectors, embeds new/changed source records, updates derived metadata and removes obsolete entries. An interrupted build remains marked incomplete and can be resumed. Authentication/quota failures stop embedding; transient failures have bounded retries.

| Storage | Keep it because |
| --- | --- |
| `data/raw/*.csv` | Reproducible source exports. They include products beyond the app's prepared credit-card scope. |
| PostgreSQL `complaints` | All scoped records, including complaints without usable narratives; the source for counts and RAG input. |
| PostgreSQL `dataset_metadata` | Revision and ingestion audit metadata, not a second complaint population. |
| `analytics.*` views | Approved SQL schema and metric definitions; ordinary views do not duplicate the dataset. |
| `data/processed/phase1_summary.json` | Convenient human-readable ingestion summary. |
| `data/processed/chroma_db/` | Vector index and source metadata/text. Keep **all** engine-managed files together, including `chroma.sqlite3`. |

The PostgreSQL server stores its files outside this repository, under Homebrew's PostgreSQL data directory. Do not delete that directory when cleaning the project.

## Query behavior and limits

The outer agent defaults to `gpt-4o-mini`. `OPENAI_TOOL_MODEL` can override only that agent; `OPENAI_SQL_MODEL` controls SQL generation and `OPENAI_EMBEDDING_MODEL` controls embeddings. A model comparison does not itself change production defaults.

Structured analytics supports exact filters, up to three grouping dimensions, counts and percentages. Text-to-SQL supports calculations beyond the fixed tools and receives approved table/column names, types/descriptions, metrics, business rules, example queries and bounded observed category catalogs. Incomplete catalogs are labeled. Ambiguous definitions should produce clarification.

Generated SQL is limited to approved analytical SELECT syntax and views. The executor requires a restricted reader, uses read-only repeatable-read transactions, an eight-second query timeout and a default 200-row result cap. It rejects writes, unsafe functions and unknown columns. SQL generation has at most two attempts. These controls restrict access and execution; they do not prove that every query answers its natural-language question correctly.

`monthly_metrics` fills calendar gaps and defines growth consistently. Growth is NULL for a first month, zero prior denominator or incomplete-month comparison. Counts cover the configured interval, including covered days with zero records. Unknown categories are not silently treated as zero.

RAG applies exact company, product, Issue and Sub-issue filters and inclusive dates before semantic search. Company aliases need resolution to stored labels. An empty filtered result never triggers an unfiltered fallback. Category-label counts and top-k examples do not establish narrative-theme prevalence.

The evidence budget defaults to 6,000 model tokens across narrative results in a user turn. Complete narratives are packed in semantic retrieval order; oversized sources can be skipped for complete sources that fit. Only if no complete source fits is a clearly labeled prefix used. IDs, metadata, offsets and completeness labels count toward this budget. System prompts, history, SQL results and tool envelopes are separate. There is no lexical passage selection or reranking.

The agent bounds history, tool rounds and executed tool calls. It checks retrieved citation IDs and matching SQL/RAG population scopes. Simple SQL shapes can provide scope proof; CTEs and other unsupported shapes may execute successfully but cannot authorize a combined explanation. Citation membership does not prove that a source supports each claim.

The answer renderer displays SQL counts and result tables directly from tool results. Combined answers add substantive cited narrative findings; dates, amounts, durations and supported paraphrases are preserved without numerical keyword filtering or mandatory quotations. Uncited prefatory text is not used to restate statistics. Citation membership does not establish semantic support for every finding, and generated prose can still contain unsupported claims; this is addressed by answer/faithfulness review, not a numerical text-pattern filter. Derived statistics must be returned by the selected SQL tool; the renderer does not perform arbitrary arithmetic. Streamlit exposes the full returned results in Analysis Details. Do not interpret successful tool execution or passing tool-selection scores as proof of final-answer quality.

## Local tests and model evaluation

```sh
python -m pip install -r requirements-evaluation.txt
python -m pytest tests -q -p no:cacheprovider
python -m evaluation.tool_calling_eval  # validate references and print a plan; no model calls
```

PostgreSQL tests skip without `TEST_DATABASE_URL`. To run them, set that variable to an **isolated test PostgreSQL administrator connection** with permission to create/drop temporary databases and roles. Use a disposable cluster to avoid changing roles on a production server. Fixtures use synthetic data and fake model/embedding responses.

Offline tests also need the tokenizer vocabulary cached beforehand. On a fresh installation, the following one-time command downloads tokenizer vocabulary, not complaint data:

```sh
python -c "import os,tiktoken; from dotenv import load_dotenv; load_dotenv(); tiktoken.encoding_for_model(os.getenv('OPENAI_CHAT_MODEL','gpt-4o-mini'))"
```

`requirements.txt` records dependency constraints; `requirements-evaluation.txt` adds the optional Ragas evaluator. The existing environment was exercised on Python 3.9.6 and PostgreSQL 17.11. The lower-bound dependencies are not a fully locked environment.

Only Tool-Calling Accuracy currently has a live evaluator. Read [evaluation/README.md](evaluation/README.md) for operation and [evaluation/reference-policy.md](evaluation/reference-policy.md) for reference acceptance/adjudication. Those files own evaluation instructions; historical scores do not belong in this setup guide.

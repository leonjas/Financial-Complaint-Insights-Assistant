# Local setup and operations

## First-time setup

The original local environment used Python 3.9.6 and PostgreSQL 17.11 on macOS. Run these commands from the repository root in a new environment. The dependency files specify compatible ranges for several packages.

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

On a fresh checkout, copy `.env.example` to `.env`. An existing installation can reuse its local configuration. Configure the OpenAI key and both PostgreSQL passwords. Changing `.env` does not change database-role passwords. Configure PostgreSQL to authenticate both roles with their assigned passwords.

The normal application/ingestion connection uses `POSTGRES_*` settings or `DATABASE_URL`. Generated SQL uses the separate restricted reader, configured by `POSTGRES_READER_*` or `ANALYTICS_DATABASE_URL`.

Place the CFPB CSV exports covering 2025 in `data/raw/`. Run the following commands to prepare the database and index. [CFPB data downloads](https://www.consumerfinance.gov/data-research/consumer-complaints/)

```sh
python data_processing.py
python semantic.py --reader-role complaints_reader
python rag.py --dry-run
# The next command sends new/changed narratives to the embedding API and incurs usage.
python rag.py --index-only
```

`CSV_PATH` can name a folder or a single CSV. Defaults are `TARGET_PRODUCT=Credit card`, `START_DATE=2025-01-01`, `END_DATE=2025-12-31`. The indexer selects narratives using the stored eligibility flag, which screens for minimum length and placeholder text.

Start the prepared app with `python -m streamlit run app.py`. Starting Streamlit opens the existing index. Initial indexing and later questions use the configured OpenAI account. With optional reranking enabled, the question and candidate narratives also go to Cohere.

## How the components fit together

```text
data/raw/*.csv
  → data_processing.py → PostgreSQL complaints + dataset_metadata
                         ├─ semantic.py / semantic_model.yaml → analytics views
                         └─ rag.py --index-only → Chroma narrative index

User → app.py → tool_calling.py
                ├─ tools.py → predefined, parameterized PostgreSQL calculations
                ├─ text_to_sql.py → semantic context → sql_validation.py → PostgreSQL
                └─ rag.py → question embedding → filtered Chroma Top 10
                           → reranking.py / Cohere → optional score threshold → up to Top 5
              → answer validation/rendering → Streamlit
```

## Retrieval and SQL settings

| Setting or component | Behavior |
| --- | --- |
| Chroma retrieval | Exact metadata filters and inclusive dates apply before similarity search. Up to ten candidates enter the reranking stage and up to five narratives per retrieval call reach the evidence packer. |
| Cohere reranking | With a configured key, the default uses `rerank-v5.0-pro`. Set `RAG_RERANK_ENABLED=false` for semantic search alone. If reranking is unavailable the app reports the fallback and preserves semantic order. |
| `RAG_RERANK_MIN_SCORE` | Blank by default. A configured threshold applies only to Cohere scores and can return zero qualifying examples. |
| Evidence budget | The default 6,000-token budget is shared across retrieval calls in a turn. Complete narratives take priority. If no complete narrative fits, the app can deliver a labeled prefix. |
| SQL execution | Generated SQL uses approved views through a restricted reader. Validation, read-only transactions, an eight-second timeout and a default 200-row execution limit bound the query. Analysis Details shows tables, definitions and any truncation. |
| SQL presentation | The app respects explicit result limits. Other tables preview up to 20 returned rows. Counts, changes and undefined percentages come from the tool response. |
| Complaint trends | A standalone trend shows a Python-generated summary and a chart for two or more periods. Two-period comparisons show both counts and the percentage change in cards. Expand Analysis Details for the tool arguments, raw rows and calculation definitions. |
| Models | `OPENAI_TOOL_MODEL` controls the outer agent. `OPENAI_SQL_MODEL` and `OPENAI_EMBEDDING_MODEL` configure generated SQL and embeddings. `OPENAI_CHAT_MODEL` controls direct narrative answers and the SQL-model fallback. |

## Updating the data

Stop Streamlit and finish active requests before ingestion or indexing. Ingestion replaces the scoped population transactionally, checks duplicate IDs, and records the revision in PostgreSQL. Keep the matching source exports and the entire Chroma directory together. The indexer reuses matching vectors, updates changed sources and metadata, and removes obsolete records. An interrupted build can resume. Restart the app after synchronization finishes.

| Local resource | Role |
| --- | --- |
| `data/raw/` | CFPB source CSVs used for the snapshot |
| PostgreSQL `complaints` and `dataset_metadata` | Scoped population and authoritative ingestion metadata |
| `analytics.*` views | SQL definitions available to the restricted reader |
| `data/processed/phase1_summary.json` | Human-readable snapshot summary |
| `data/processed/chroma_db/` | Synchronized index and source metadata |

The regression suite uses a separate disposable database. [Evaluation setup and offline checks](../evaluation/README.md#reproduce-the-offline-checks)

# Financial Complaint Insights Assistant

This application uses **PostgreSQL for structured complaint records and statistics** and **Chroma for narrative embeddings and semantic search**. The configured scope is January–December 2025 credit-card complaints. All eligible narratives are selected for indexing; there is no random sample. Synchronize Chroma after each ingestion before serving narrative answers.

## Local setup

Install PostgreSQL directly on macOS with [Homebrew](https://formulae.brew.sh/formula/postgresql@17). Docker is not required. PostgreSQL runs as a local service on port 5432 and stores its files under Homebrew's `var/postgresql@17` directory (on Apple Silicon: `/opt/homebrew/var/postgresql@17`).

One-time setup on a new machine:

```sh
brew install postgresql@17
brew services start postgresql@17
"$(brew --prefix postgresql@17)/bin/createuser" --pwprompt --no-superuser --no-createdb --no-createrole complaints_app
"$(brew --prefix postgresql@17)/bin/createdb" --owner=complaints_app complaints
"$(brew --prefix postgresql@17)/bin/createuser" --pwprompt --no-superuser --no-createdb --no-createrole complaints_reader
```

Copy `.env.example` to `.env` only if `.env` does not exist. Set `OPENAI_API_KEY` and set `POSTGRES_PASSWORD` to the password chosen for `complaints_app`. Set `POSTGRES_READER_PASSWORD` to the separate password chosen for `complaints_reader`. Keep credentials local. The application connects to `127.0.0.1:5432`, database `complaints`, as the dedicated non-superuser `complaints_app`. Homebrew's default local authentication may be `trust`; to require the password, use `scram-sha-256` for that role's localhost entries in `pg_hba.conf` and reload PostgreSQL. This machine's setup already requires password authentication for the application role.

Run from the project directory using its virtual environment:

```sh
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 data_processing.py
python3 semantic.py --reader-role complaints_reader
python3 rag.py --index-only
python3 -m streamlit run app.py
```

Data preparation and indexing are needed for initial ingestion or source changes. For an already prepared project, start the PostgreSQL service and launch Streamlit directly.

### Dataset maintenance

This local application supports dataset updates during an offline maintenance window, not concurrent ingestion/indexing while users are asking questions. Stop Streamlit and wait for active requests to finish, run ingestion, synchronize the index with one indexing process, and restart Streamlit after indexing succeeds. Do not run simultaneous index writers. Existing revision/fingerprint checks detect stale or incomplete indexes; they are not a transaction spanning PostgreSQL and Chroma. Read-only PostgreSQL helpers use repeatable-read snapshots for multi-statement calculations.

The database summary is authoritative. If exporting `phase1_summary.json` fails after commit, ingestion reports a warning instead of implying that PostgreSQL rolled back.

### Answer safeguards and conversation

The interface renders the complete answer, including trailing limitations. Recent conversation text and previously resolved tool scopes are passed to the agent under a 12,000-character history budget; new requests must recompute statistics. Explicit new filters replace previous context. History is context, not newly retrieved evidence.

Narrative evidence uses complete stored complaint text, in Chroma semantic retrieval order, with no lexical passage selection or reranking. `RAG_EVIDENCE_TOKEN_BUDGET` defaults to 6,000 tokens for the direct RAG answer or, for tool calling, across all narrative retrieval results in one user turn. There is no per-complaint character limit. Token counts use `tiktoken` for `OPENAI_CHAT_MODEL` and include the serialized evidence rows, IDs, metadata, and completeness/truncation labels. The question, system prompt, conversation history, SQL results, and tool-envelope fields are separate from this evidence budget.

Each complete narrative is included if it fits; oversized narratives are skipped so later complete sources can fit. Only when no complete retrieved narrative fits is a verbatim prefix used as a last resort. Prefixes carry `evidence_status: truncated_prefix`, an explicit truncation note, source character offsets, and original character count. Complete sources carry `evidence_status: complete_narrative`. The LLM receives these labels and the interface displays them. Omitted sources cannot support citations. Existing embeddings, retrieval distances, metadata filters, and index revision checks are unchanged.

`tiktoken` needs its public tokenizer vocabulary cached locally. On a new machine, prepare it once before running offline tests (this downloads tokenizer data only, never complaints and never calls a model):

```sh
python3 -c "import os, tiktoken; from dotenv import load_dotenv; load_dotenv(); tiktoken.encoding_for_model(os.getenv('OPENAI_CHAT_MODEL', 'gpt-4o-mini'))"
```

Offline application tests block tokenizer downloads and fail clearly if this cache is missing. After a chat-model change, prepare the corresponding tokenizer again. A model unknown to `tiktoken` requires explicit tokenizer support; the application does not silently guess a token count.

Before displaying a narrative answer, the application checks that its Complaint ID citations belong to retrieved citable sources. For combined quantitative and narrative answers, tool results must have matching verified company/product/category/date scope. Simple generated SQL predicates and structured-tool filters provide that scope. Complex SQL remains executable, but a combined answer is withheld when its population scope cannot be established; inspect SQL results separately or request a simpler explicitly scoped analysis. These checks do not prove that a statement is entailed by a cited narrative.

SQL tools validate exact categorical values and use configured coverage rather than observed first/last complaint dates. A known category in an empty covered interval can return zero; unknown labels and requests extending beyond coverage do not. Text-to-SQL checks explicit calendar requests and literal date predicates, and requires standardized growth outputs to derive from `monthly_metrics.growth_pct`. These targeted rules do not prove arbitrary generated SQL analytically correct. Complex date expressions, implicit relative periods and question-to-query meaning remain subject to model accuracy checks.

Embedding requests use bounded retries for temporary rate limits, connection/time-out errors and retryable server responses. Authentication, quota and billing failures are not retried.

### Tested dependency versions

Local application tests were run on Python 3.9.6 with the following installed direct dependencies. This records the tested environment; `requirements.txt` remains the supported installation specification.

```text
pandas==2.3.3
python-dotenv==1.2.1
pytest==8.4.2
openai==2.48.0
chromadb==1.5.9
streamlit==1.50.0
psycopg==3.2.13
psycopg-binary==3.2.13
PyYAML==6.0.3
sqlglot==27.29.0
tiktoken==0.14.0
```

`data_processing.py` reads every CSV in the configured `data/raw` directory in chunks (or a single file if `CSV_PATH` points to one), validates the scope and complaint IDs, and writes all scoped complaints to PostgreSQL in one transaction. If loading fails, the previously committed population is preserved. It records a 0/1 `has_meaningful_narrative` flag and a processing summary. The database also has a small `dataset_metadata` table containing a revision and audit summary; this is not a duplicate complaint table. A revision trigger ensures that changed complaint records invalidate cached index checks.

Indexing reads every eligible narrative directly from PostgreSQL. It embeds missing/changed records, removes obsolete index entries, and checks the complete corpus fingerprint. A failed indexing run remains marked incomplete and can be resumed. Indexing uses the configured embedding API; data preparation does not make model API calls. Agent scope refreshes when the database revision changes. Restart Streamlit after Python code changes.

## Storage and configuration

```text
PostgreSQL (native Homebrew data directory)
  complaints             # all scoped records, narrative text and eligibility flag
  dataset_metadata       # current revision and ingestion summary

data/processed/
  phase1_summary.json    # human-readable processing report
  chroma_db/             # existing vector index, including engine-managed files
reports/                 # evaluation results generated on demand
```

Chroma may still contain `chroma.sqlite3`; that file belongs to Chroma, not the application SQL backend. Do not delete individual files inside `chroma_db/`. The CSV in `data/raw/` remains the reproducible source dataset. Your current full-year data contains 89,978 complaints and 41,516 eligible narratives; these are observed counts, not hardcoded quotas.

Local connection settings are `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_DB`, `POSTGRES_USER`, and `POSTGRES_PASSWORD`. An optional `DATABASE_URL` overrides them for a different PostgreSQL service. Data paths resolve relative to the project directory. `SQLITE_PATH` and all `RAG_SAMPLE_*` variables are obsolete.

The local `complaints_app` role owns only this development database and is not a PostgreSQL superuser. App query connections start in read-only mode; ingestion uses a write connection. For a hosted deployment, provision separate least-privilege ingestion and runtime roles.

```sh
brew services list                  # check the service
brew services stop postgresql@17    # stop without deleting data
brew services start postgresql@17   # restart and start at login
```

Do not delete Homebrew's PostgreSQL data directory; it contains your SQL records. Changing a password in `.env` does not automatically change the database role's password; keep both synchronized.

## Text-to-SQL and executable semantics

The primary quantitative path is `query_complaints`: the model generates a structured SQL plan using `semantic_model.yaml`, current dataset coverage, metric definitions and verified example queries. `text_to_sql.py` allows at most two generation attempts; ambiguous questions return clarification instead of invented SQL. Existing structured tools remain available for category discovery and simpler computations.

`semantic.py` executes the view SQL in the YAML model. These ordinary PostgreSQL views do not duplicate the complaint dataset:

- `analytics.complaint_facts`: readable column names and approved dimensions, without narrative text.
- `analytics.dataset_info`: actual counts, configured/observed date coverage, and data revision.
- `analytics.monthly_metrics`: product/month counts, calendar gap filling, and standardized month-over-month growth. Growth is NULL for the first month, a zero prior count, or incomplete-month comparisons.

Ingestion creates/updates these views transactionally. After changing semantic definitions, run `python3 semantic.py --reader-role complaints_reader` to apply them and refresh view grants. Run the checks below before using changed definitions.

`sql_validation.py` parses generated PostgreSQL using SQLGlot, permits one SELECT with approved analytical syntax/functions, resolves columns and CTEs, and restricts base relations to the semantic views. It rejects writes, SELECT INTO, locking, recursive CTEs, other tables, and unsafe functions. Execution uses the separate `complaints_reader` account with SELECT on those views only, a read-only transaction, eight-second query timeout, and 200-row output cap. The executor refuses administrator/ingestion accounts. A cap does not make a large scan cheap; the timeout bounds execution.

The reader account must have no direct access to `public.complaints` or write grants on the views. On this Mac it also uses password authentication and has read-only transactions configured by default. For a new installation, ensure localhost authentication for both application roles uses SCRAM as described in local setup. `ANALYTICS_DATABASE_URL` can override reader connection settings for another deployment. Never set it to the ingestion account.

The UI displays executed SQL, metric definitions, assumptions and truncated-result notices in Analysis Details. SQL/RAG tools can be combined. The outer agent allows at most six tool rounds and twelve executed calls; generated SQL gets at most two attempts per invocation.

## Structured analysis tools

The assistant can compose a structured query with `analyze_complaints`, rather than needing a separate function for every wording. It supports counts, eligible-narrative counts, percentages, rankings and comparisons using up to three grouping dimensions: company, product, sub-product, Issue, Sub-issue, company response, and day/week/month. Exact filters can combine multiple values. This structured tool compiles SQL from supported fields and bound values. The separate `query_complaints` path supports model-written SQL after validation.

Examples include “Which companies received the most complaints?”, “Compare company complaint counts by month”, and “What share of matching complaints falls in each Issue?”. Percentages use the complete filtered population before the output row limit. Limited results are marked as truncated. These counts describe this dataset, not company market share or customer complaint rates.

A keyword absent from Issue/Sub-issue labels now returns `category_definition_needed`, not a complaint count of zero. The response includes available category pairs and instructions to retrieve narrative examples or clarify an exact category definition. A category-label match is not a comprehensive classifier of narrative meaning. For example, counting every complaint that describes being ignored requires an explicit, evaluated classification method across the eligible corpus; top-k retrieval cannot establish that total. The assistant is instructed to explain this limitation rather than invent a count.

RAG supports exact company/product/Issue/Sub-issue metadata filters and inclusive start/end dates before vector search. The agent must use the same resolved scope for SQL and narrative examples. Invalid labels request clarification; empty scopes never fall back to global retrieval. Unsupported fields or computations are reported as limitations. Restart Streamlit to reload the updated tool definitions.

## Tests and evaluations

```sh
python3 -m pip install -r requirements-evaluation.txt
TEST_DATABASE_URL='dbname=postgres host=/tmp' python3 -m pytest tests -q
python3 -m evaluation.tool_calling_eval  # validate references and print an API/cost plan; no live calls
```

Set `TEST_DATABASE_URL` for the local PostgreSQL test administrator; the command above uses the native Homebrew development socket. Tests create/drop isolated databases and roles, so this administrator needs those permissions. Application queries use the restricted reader instead. Missing integration configuration is reported as skipped.

`evaluation/dataset.json` is the shared, versioned reference dataset for all five planned metrics. It currently contains 26 tool-routing cases, including four requiring manual reference review. Existing independent SQL references and known narrative IDs were preserved in optional future-metric fields. Live evaluation checks the PostgreSQL revision, scope, and counts against the reference snapshot.

Only **Tool-Calling Accuracy** is implemented in this phase, using pinned Ragas 0.4.3. The runner captures real model selections through an optional observer in the existing app, scores names/arguments/order, and reports missing/extra calls, argument differences, execution failures, and manual-review needs. The default command makes no model calls. Live execution requires approval and both `--live --approve-api-calls`; it writes timestamped reports under `evaluation/results/`. Read `evaluation/README.md` and review the reference cases and cost plan first. The other four metrics are reserved, not scored.

The tests include query authorization attacks, column validation, real reader-role permissions, result caps, semantic definitions, calendar gaps, bounded SQL repair, ingestion/RAG behavior, and deterministic tests of the evaluator itself. These fixture scores are not live model-quality results. RAG uses complete narratives within its token budget, with labeled prefixes only as a last resort; top-k examples cannot establish narrative-theme prevalence. No orchestration framework or tracing platform was added; Ragas' transitive dependencies are isolated to optional evaluation setup and tracing is disabled by the evaluator.

Implementation references: [OpenAI Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs?api-mode=chat), [PostgreSQL views](https://www.postgresql.org/docs/current/sql-createview.html), [SQLGlot](https://github.com/tobymao/sqlglot).

The superseded mixed-metric evaluator, watch runner, split evaluation datasets, and old generated report were removed. Use pytest for local regressions and `python3 -m evaluation.tool_calling_eval` for the phase-one evaluation plan. Running `rag.py` without `--index-only` prints help and does not trigger API calls.

### SQL-generation schema context

Every approved column has an explicit PostgreSQL type and description in `semantic_model.yaml`; these are included in the SQL model's system message, and types also feed SQLGlot schema validation. Before generation, the restricted reader loads current distinct product/sub-product pairs, product/Issue/Sub-issue combinations, companies and company-response values. Each list is bounded by the executor row cap, prioritizes matches to question tokens and declares whether it is complete. Missing values in an incomplete list cannot justify a zero count. Dataset revision checks reject context assembled across dataset changes. These catalogs use the whole prepared population so a valid label with no records in a requested month is not treated as an invalid label. They contain no complaint narrative text.

Date filtering uses numeric `date_received_day` metadata. Existing vectors are preserved when this derived metadata is added via `rag.py --index-only`; the index must finish synchronization before serving queries. Company aliases are not silently guessed: resolve them to stored labels through SQL discovery and clarify ambiguous matches. Evidence details include company, product and received date.

### Full-year ingestion and integration checks

`CSV_PATH=data/raw`, `START_DATE=2025-01-01` and `END_DATE=2025-12-31` combine the six 2025 exports while preserving the Credit card scope. Duplicate IDs are checked across files: identical rows collapse, conflicting records fail before the database replacement. The audit report lists every source file and its raw row count. A single-file path remains supported.

Use `python3 rag.py --dry-run` to inspect new/changed/reusable records without API calls or index-record changes, then `python3 rag.py --index-only` to synchronize after authorizing API usage as required by your environment. Existing matching embeddings are reused. The application refuses to serve an index whose fingerprint differs from the prepared PostgreSQL corpus.

Full-year evaluation labels were independently recalculated from all six CSVs. January is now the first-month growth case; a 12-month series check verifies calendar coverage. Isolated integration tests exercise CSV-folder ingestion → semantic views → generated SQL → filtered Chroma retrieval → agent tool dispatch, using fake model/embedding clients. This proves component wiring and deterministic behavior, not natural-language model accuracy.

Full-year index synchronization completed on November 10, 2026: 41,516 narratives indexed, including 33,958 newly embedded records and 7,558 original vectors verified unchanged. The build can resume saved batches after interruptions. Embedding requests retry temporary rate limits with bounded delays/attempts and respect server retry hints; quota/billing failures remain actionable errors. Live filtered retrieval was checked for January, August and December. These checks do not establish generated-answer accuracy.

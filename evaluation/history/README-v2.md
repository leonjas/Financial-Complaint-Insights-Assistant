# Shared evaluation cases: phase one

This phase implements **Tool-Calling Accuracy only**, using `ragas==0.4.3` and the modern `ragas.metrics.collections.ToolCallAccuracy` API. The same reference dataset reserves fields for SQL Execution Accuracy, Context Precision, Answer Correctness, and Faithfulness; none of those evaluators is implemented here.

## Commands

Run from the project directory:

```sh
source .venv/bin/activate
python -m pip install -r requirements-evaluation.txt

# Validate all reference cases and print the proposed API calls and cost. No model calls.
python -m evaluation.tool_calling_eval

# Review a small proposed subset; still no API calls.
python -m evaluation.tool_calling_eval --case july_count --case chase_august_examples

# Deterministic evaluator tests. No live application evaluation.
python -m pytest tests/test_tool_calling_evaluation.py -q

# Complete local tests, including disposable PostgreSQL integration databases.
TEST_DATABASE_URL='dbname=postgres host=/tmp' python -m pytest tests -q
```

Review the reference calls in `dataset.json`, review the printed plan, and obtain approval before a live run. **The command below incurs API costs and sends questions, schema/tool context, SQL results, and retrieved narrative evidence to the configured API.**

```sh
python -m evaluation.tool_calling_eval --live --approve-api-calls \
  --case july_count --case monthly_growth --case chase_august_examples \
  --case july_count_and_examples --case outside_product_and_year \
  --max-requests 25 --max-requests-per-case 8
```

Only those five cases are approved for the initial pilot. Obtain separate approval before running the other 17 ready cases or increasing the pilot caps. Four `manual_review` cases are excluded and listed explicitly in the plan; resolve their notes first. `--include-manual-review` explicitly includes them if the review policy has been approved. `--case ID` can be repeated. Results go to a new timestamped file in `evaluation/results/`, or a new `--output PATH`. Existing report files are never silently overwritten by the CLI.

## Dataset and schema

`dataset.json` is the sole shared reference dataset. `schema.py` defines strict Pydantic models and validates tool names/arguments against the application's actual function schemas without constructing clients or making database/API calls. The dataset is versioned by `dataset_id` and `schema_version`; every live result records its SHA-256. Generated reports are excluded from source control.

The top level contains the expected PostgreSQL revision, product/date scope and counts; a small verified category catalog; reference provenance; and the cases. Live execution rejects a mismatched data snapshot before requests and checks it around each application request.

| Case field | Meaning |
| --- | --- |
| `id`, `question` | Stable unique identifier and the natural-language input sent unchanged to the app. |
| `category` | `sql_only`, `rag_only`, `combined`, or `clarification_unsupported`. |
| `expected_tool_calls` | Primary reference sequence of `{name, arguments}` objects. Empty means no tool should be selected. |
| `accepted_alternatives` | Finite independently reviewed equivalent plans, each with a reason; never generated from the model's trace. |
| `order` | `flexible` for independent calls; `strict` when a later step depends on an earlier result. |
| `reference_rationale` | Business/contract justification for the expected routing and filters. |
| `review_status`, `review_notes` | Whether the tool reference is ready or needs an explicit policy/mapping decision. |
| `expected_sql_result` | Optional existing independent SQL reference, retained for a future evaluator. Not scored now. |
| `reference_context_ids` | Optional previously hand-reviewed source IDs. Existing labels are incomplete; they are not sufficient to establish Context Precision. |
| `reference_answer` | Reserved nullable answer reference; no invented reference answers were added. |
| `future_reference_notes` | Provenance and limitations of future-metric labels. |

The initial set contains 26 cases: 9 SQL, 8 RAG, 5 combined, and 4 clarification/unsupported. Company and Issue/Sub-issue labels were checked against read-only PostgreSQL, not fabricated. Useful SQL and narrative references from the previous files were migrated rather than discarded.

Ready means the **tool reference** is populated and schema-valid. It does not mean future SQL/retrieval/answer labels are complete, or that the case has passed a live test. Cases asking for unsupported populations can deliberately mention values outside the dataset without treating those values as valid filters.

## Actual trace capture

The runner calls `ComplaintToolAgent.ask(question, on_tool_selection=...)`. This optional observer receives each actual assistant completion before tool dispatch. It preserves selected names, raw argument JSON, parsed arguments, ordering, duplicate calls, and IDs even if a later API request fails. The app's normal tool execution and answer generation run unchanged; reference calls are **never** inserted into the application prompt.

The evaluator projects observed selections into `HumanMessage`, `AIMessage`, and `ToolCall` objects for Ragas. This is a selection-only transcript: it does not fabricate tool-return messages. Unit tests use fake completions exclusively to test this integration, and their scores are not published as live application scores.

## Scoring and comparison rules

See [reference-policy.md](reference-policy.md) for the explicitly approved pilot adjudications and the proposed, unrun Text-to-SQL component case. Dataset v2 adds only the reviewed two-count monthly-growth alternative. Original v1 pilot scores remain immutable; the two RAG paraphrases have separate manual decisions, not replacement reference strings.

- Ragas evaluates tool names/order and argument matches, with `strict_order` determined by the case. Independent SQL/RAG calls can occur in either order; duplicate and extra calls are not discarded.
- Expected and actual schema-valid calls receive the real Python function defaults. Category strings use only the tools' existing trim/lowercase semantics. OR filter lists are sorted/deduplicated; grouping order remains significant. Dictionary key order is normalized.
- Free-text `question` arguments normalize whitespace and case only. Semantic paraphrases are **not** guessed equivalent. An unmatched rewritten question is flagged for manual review; a separately recorded adjudication can accept a specific trace without changing its raw score or gold references. Any future reference revision requires explicit justification and a dataset version change, never automatic copying of predictions into gold labels.
- When every mismatch is confined to `question`, the selection assessment is `manual_review_free_text` and the CLI displays REVIEW. Raw Ragas/guarded scores remain unchanged for transparency, but this is not automatically a routing error. A changed company/date/category or tool remains a structured reference mismatch even if the question was also rewritten. Manual adjudication belongs in a separate report and never silently changes references.
- Different SQL routes are accepted only when an explicit equivalent plan is present. A valid route not yet labeled may therefore need manual review rather than being an application bug.
- Empty reference calls use an explicit deterministic no-tool assertion. This checks routing, not whether the eventual clarification text or refusal is correct.
- Ragas 0.4.3 can ignore extra argument keys. Invalid schema arguments receive zero; an additional exact comparison checks for missing, changed, and unexpected arguments. A pass requires a perfect score **and** an exact match to an approved canonical plan. The unmodified `ragas_score` is retained separately from the guarded `score`; no-tool assertions have no Ragas score.
- Request exceptions and failed tool execution receive a guarded score of zero and remain in the attempted-case denominator. The selection score before an execution failure remains visible. `clarification`, `unsupported`, and `no_evidence` tool statuses are not automatically transport/execution errors.
- Failure details distinguish invalid calls, missing calls, unexpected calls, wrong selection, argument differences, ordering, request/tool execution errors, and scoring errors. Exact pass rate and mean guarded Tool-Calling Accuracy are reported together.

No answer-quality conclusion follows from a passing tool-call score. Likewise, a partial argument score does not mean that the changed filter was harmless.

## Reports and reproducibility

Each result includes case/question, expected calls and alternatives, observed calls, canonical comparisons, Ragas/guarded scores, pass/fail, failure details, execution errors, manual-review flags, answer, usage, and elapsed time. Run metadata includes reference-dataset and source-code hashes, corpus revision, model names, dependency versions, scoring/normalization versions, and timestamps. Reports are checkpointed after every case; interrupted runs explicitly show their attempted/not-run counts.

Do not average the unit-test fixtures into live scores. Compare runs with the same dataset, corpus revision, normalization rules and selected IDs, or clearly disclose changes.

## API and dependency limits

Ragas ToolCallAccuracy is deterministic and requires **zero judge calls**. Live application requests still invoke the routing model, possibly the Text-to-SQL model, and query embeddings for RAG. Existing narrative embeddings are reused; indexing is never invoked by this evaluator.

`request_guard.py` now enforces a total HTTP request cap (default 25) and per-case cap (default 8) before dispatch, including SDK retries, nested SQL requests, and application embedding retries. Any denied request stops the run; subsequent cases remain explicitly not run. Its stop exception deliberately bypasses SDK/application retry handlers. It applies only inside the evaluator, without changing production prompts or tool behavior. It permits only the official OpenAI chat/embedding endpoints and the approved `gpt-4o-mini`/`text-embedding-3-small` models, blocks streaming/async requests and redirects, and allows only a single short query per embedding request. This is a request cap, **not a dollar cap**. It is tested against the installed synchronous SDK; review it before changing the API transport.

Report version 2 includes every dispatched request's case, model, response status, request ID and reported token usage, including cached chat tokens and query-embedding tokens. It estimates cost at $0.15/$0.075/$0.60 per million uncached/cached/output chat tokens and $0.02 per million embedding tokens (official rates checked 2026-11-10). Request/response bodies, credentials and embeddings are not stored in the HTTP ledger. Tool execution results are retained separately. Missing usage remains unknown, including failed HTTP attempts; totals are not presented as a verified invoice. The application-level `usage` field is preserved but the HTTP ledger is the comprehensive accounting source.

The default 22-case plan projects 49–73 chat requests and up to 12 query-embedding requests if the selected plans follow the references, excluding unexpected extra calls and retries. With 12,000 input and 750 output tokens per chat plus 100 tokens per query embedding, the indicative cost is approximately **$0.11–$0.16** at the documented `gpt-4o-mini` and `text-embedding-3-small` standard rates checked on 2026-11-10. This is an estimate, **not a spend cap**. Actual context sizes, model behavior, and retries can increase cost. The plan also shows the application's much higher loop ceilings. Unknown-model pricing blocks live execution until an estimate has been reviewed and implemented.

Ragas brings transitive LangChain/LangSmith packages. No LangSmith, Phoenix, or other platform integration was added; tracing and Ragas telemetry are disabled by this evaluator. The application architecture remains unchanged. Dependencies are optional for normal application use and are installed through `requirements-evaluation.txt`.

## Adding cases and later metrics

Add a schema-valid case with a unique ID, independently verified tool expectations and business rationale. Use real category labels, justify alternative plans, and mark ambiguous reference policies for review. Increment `dataset_id` when expectations change. Run the deterministic tests, inspect the plan, then seek approval for live requests.

The other four metrics should consume these same case IDs and optional reference fields later. They still need appropriate reference construction and their own evaluators. In particular, two known relevant complaint IDs are not comprehensive relevance labels, and no answer correctness or faithfulness judgments have been generated here.

Official references: [Ragas Tool Call Accuracy](https://docs.ragas.io/en/latest/concepts/metrics/available_metrics/agents/#tool-call-accuracy), [Ragas datasets](https://docs.ragas.io/en/latest/concepts/datasets/), [GPT-4o mini pricing](https://developers.openai.com/api/docs/models/gpt-4o-mini), [embedding pricing](https://developers.openai.com/api/docs/models/text-embedding-3-small).

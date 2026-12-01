# Tool-Calling Accuracy

**Implemented scope:** two automated checks, Tool Selection Accuracy and Structured Argument Accuracy. **Not assessed:** free-text meaning, tool execution quality, SQL result correctness, retrieval quality, final-answer correctness, or faithfulness. No judge or manual acceptance is used in the two current scores.

## Definitions and denominators

### Tool Selection Accuracy

A case passes when its observed tool-name sequence matches a primary or approved alternative plan. Flexible cases compare the complete multiset, including repeated calls; strict cases require the reference name order. Missing, extra, duplicate, unknown, and unapproved tools fail. A no-tool reference passes only when a model completion was observed and selected no tools.

`accuracy = passing cases / observed cases`

An API failure before a model completion is unavailable and excluded with an explicit count. The tool name can pass even when its arguments are invalid; those fail the second check. Repeated calls with identical names cannot establish semantic dependencies by name alone; structured positions are checked separately and free-text dependencies remain unassessed.

### Structured Argument Accuracy

Condition on a matching, nonempty approved tool plan. Validate required arguments, types, bounds, unknown keys, and nonblank/length-limited question strings against application contracts. Compare structured values to that complete reference plan after existing default/case/whitespace/filter-set normalization. Dates, company/product/Issue/Sub-issue, nested filters, grouping, ordering, and limits remain strict. Do not mix fields/calls from separate alternatives. Flexible order uses a one-to-one match; strict order compares corresponding positions.

`accuracy = cases passing schema and structured checks / cases with a matching nonempty tool plan`

A failed selection is **not assessed** for argument equivalence; no tools is **not applicable**. Both exclusions and unavailable runs are reported. Coverage distinguishes `schema_and_values` from `schema_only`. A SQL-only `query_complaints(question=...)` case can pass its schema check, but its company, dates, calculation, and intent inside the text remain **not assessed**. The same limitation applies to SQL questions in combined cases, even when RAG's structured metadata is correct. These checks do not certify SQL/RAG population equivalence from executed results.

### Retrieval depth and free text

- If a reference explicitly supplies `top_k`, enforce it. Reference authors must encode an actual retrieval-depth requirement there; asking for a number of answer examples does not necessarily require retrieving exactly that many records.
- If the reference omits `top_k`, accept the application's allowed range (currently integers 1–10), applying the existing default when omitted. This changes evaluation policy, not application retrieval settings or evidence budgets.
- Remove `question` content from these two metrics' value comparison. Keep its required/type/length validation and retain the text in the trace. Mark its meaning **not assessed**, even when it exactly matches the reference. A contradictory question can therefore pass these narrower checks; this limitation is intentional and visible.

## Reference boundaries

The shared dataset is the sole source of complete primary/alternative plans. Do not add observed paraphrases or new routes merely to improve scores. Company filters cannot be supplied to simple/category-keyword count tools; exact Issue labels and narrative topics are different concepts.

Approved fixed monthly-series routes are conditional on this frozen dataset having all twelve populated months; they do not fill absent months like the semantic monthly view. Growth operand routes require complete July/August operands and a defined denominator; a tool-selection pass does not verify their arithmetic. Company-ranking analytics are not an unconditional substitute for a query that excludes missing names. Re-review references after dataset revision.

Four conditional cases stay excluded: `category_discovery_then_examples` (discover exact labels first, check truncation, clarify ambiguity), `missing_comparison_periods` (clarify dates), `ambiguous_improvement` (clarify metric/direction/period), and `missing_customer_denominator` (identify unavailable denominators). The runner cannot express their complete conditional behavior and does not expose a bypass flag to include them.

## Current result

Offline replay of the existing 22 finalized Mini traces on 2026-11-12; no new model calls. The same questions and exact reference bytes were reused. These are new **narrow deterministic metrics**, not the old manually adjudicated 21/22 figure or raw Ragas scores.

| Measure | Result |
| --- | --- |
| Tool Selection Accuracy | **21/22 = 95.45%** |
| Structured-value argument checks | **18/18 passed**; schema validity and explicit structured values |
| Schema-only SQL argument checks | **2/2 passed**; argument format only, not question meaning |
| Argument exclusions | One failed selection; one no-tool case |
| Free-text meaning / execution quality / answer quality | **Not assessed** |
| New API requests / cost | **0 / $0** |

The failure is `narrative_coverage`: an unnecessary `get_complaint_count` call precedes the narrative-count query. The two schema-only cases are `company_ranking` and `company_august_count`; their intended calculation and population inside the SQL questions are not certified. The no-tool pass for `outside_product_and_year` says nothing about the truth of its answer.

| Case | Selected tools | Selection | Argument checks |
| --- | --- | --- | --- |
| `july_count` | get_complaint_count | pass | pass |
| `august_count` | get_complaint_count | pass | pass |
| `year_count` | get_complaint_count | pass | pass |
| `narrative_coverage` | get_complaint_count → query_complaints | fail | not assessed |
| `monthly_growth` | get_complaint_trend | pass | pass |
| `company_ranking` | query_complaints | pass | pass — schema only |
| `all_months` | get_complaint_trend | pass | pass |
| `fees_exact_count` | get_complaint_count_by_issue | pass | pass |
| `company_august_count` | query_complaints | pass | pass — schema only |
| `dispute_examples` | retrieve_complaint_narratives | pass | pass |
| `fees_july_examples` | retrieve_complaint_narratives | pass | pass |
| `chase_august_examples` | retrieve_complaint_narratives | pass | pass |
| `citi_july_examples` | retrieve_complaint_narratives | pass | pass |
| `capital_one_september_examples` | retrieve_complaint_narratives | pass | pass |
| `exact_subissue_examples` | retrieve_complaint_narratives | pass | pass |
| `cancelled_subscription` | retrieve_complaint_narratives | pass | pass |
| `prequalification_inquiry` | retrieve_complaint_narratives | pass | pass |
| `july_count_and_examples` | query_complaints → retrieve_complaint_narratives | pass | pass |
| `chase_august_count_and_examples` | query_complaints → retrieve_complaint_narratives | pass | pass |
| `fees_august_count_and_examples` | query_complaints → retrieve_complaint_narratives | pass | pass |
| `year_trend_and_examples` | get_complaint_trend → retrieve_complaint_narratives | pass | pass |
| `outside_product_and_year` | (none) | pass | not applicable |

The arrows record actual selection order; references can permit independent calls in either order. No manual-review queue is required to compute these two metrics. Free-text meaning is deferred rather than accepted.

Metric version: `tool-selection-structured-arguments-v1`. Dataset and execution-source hashes are recorded in the local result.

These 22 saved executions predate Cohere integration and later answer-generation fixes. They used outer model `gpt-5.4-mini-2026-03-17` (temperature 0.1, reasoning `none`), SQL model `gpt-4o-mini`, and `text-embedding-3-small`. They are development results, not a fresh measurement of the current application. Offline scoring requires no model.


## Run and reproduce

From the project root:

```sh
# Plan only; no model, database or embedding requests.
.venv/bin/python -m evaluation.tool_calling.run

# Replay the self-contained local result; no API/database calls.
.venv/bin/python -m evaluation.tool_calling.run \
  --replay evaluation/results/tool_calling.json \
  --output evaluation/results/recheck.json

# Focused software regressions, using synthetic/mocked responses.
.venv/bin/python -m pytest tests/test_tool_calling_evaluation.py tests/test_evaluation_request_guard.py -q -p no:cacheprovider
```

Use repeated `--case ID` for an explicitly selected subset; otherwise all 22 ready cases must be present in replay inputs. The CLI rejects existing output paths. Exit 0 means processing completed, not that every metric passed. An interrupted/guard-stopped run returns nonzero. Reports identify `tool-selection-structured-arguments-v1`; this policy checks tool plans and structured arguments only. Embedded raw Ragas scores do not enter these two metrics.

Live runs require **both** `--live` and `--approve-api-calls`, approved case selections, a new output path, and agreed `--max-requests` / `--max-requests-per-case`. Request limits count HTTP retries and are not dollar limits. The existing guard, corpus-revision checks, checkpointing, model settings, and accounting remain in place. Rejected access/configuration stops the run without fallback. The live guard currently permits OpenAI endpoints only. To reproduce the measured semantic-search configuration, explicitly set `RAG_RERANK_ENABLED=false` for the run. Evaluating the integrated Cohere pipeline requires a separately reviewed provider-aware request guard; do not interpret a blocked reranking request or fallback as a Cohere evaluation.

Original tool results, narratives, raw/final answers, validation diagnostics, latency, and usage remain under each case's `trace` for future stages. They do not enter these scores or create separate execution/answer grades. An observed valid selection can pass even if a database or later API request fails. A partially completed turn is scored on observed selections; its diagnostic record remains available without pretending to assess why later calls were absent.

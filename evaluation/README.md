# Tool-Calling Accuracy evaluation

This runner evaluates the application's actual tool selections using pinned `ragas==0.4.3`. **SQL Execution Accuracy, Context Precision, Faithfulness and Answer Correctness are not implemented or scored here.** Their optional reference fields are reserved in the shared dataset.

## Which files to read

| File | Purpose |
| --- | --- |
| `dataset.json` | Active v3 questions, primary tool plans, approved alternatives, exact filters and review notes. Start here when checking reference quality. |
| `reference-policy.md` | Canonical acceptance rules, conditional routes and historical adjudication policy. |
| `schema.py` | Validates reference structure and arguments against actual application tool contracts. |
| `tool_calling_eval.py` | Captures model selections, runs deterministic Ragas scoring and saves results. |
| `request_guard.py` | Caps actual outbound HTTP requests, including retries, and records usage/cost estimates. |
| `references/`, `history/` | Preserved v1/v2 datasets and pre-v3 documentation/hashes. These are provenance, not competing active references. |
| `results/` | Default destination for new live reports; the directory appears when needed and is ignored by Git. |

The dataset contains 26 cases: 9 SQL, 8 RAG, 5 combined and 4 clarification/unsupported cases. Of these, 22 are ready and four remain excluded pending policy review. “Ready” describes the tool reference, not final-answer quality or completeness of future-metric labels. V3 contains reviewed post-run reference improvements; it is not an independent held-out benchmark.

## Local commands

From the project root:

```sh
source .venv/bin/activate
python -m pip install -r requirements-evaluation.txt
python -m evaluation.tool_calling_eval
python -m evaluation.tool_calling_eval --case july_count --case chase_august_examples
python -m pytest tests/test_tool_calling_evaluation.py tests/test_evaluation_request_guard.py -q -p no:cacheprovider
```

The first two evaluator commands validate references and print a plan; they make no model calls. General setup and isolated PostgreSQL testing are documented in the [project README](../README.md).

Live runs require explicit approval for the selected cases, models, transmitted data and request caps. Pass both `--live` and `--approve-api-calls`, repeat `--case ID` for the approved cases, set `--max-requests` and `--max-requests-per-case`, and choose a new `--output` path. The CLI refuses an existing output path. Do not reuse historical approval to rerun a case. The four manual-review cases remain excluded unless their conditional policies are resolved and their inclusion is separately authorized.

The v1 five-case pilot, v2 remaining 17 cases, and later v3 nine-case regressions/model comparison and four-case verification have already run. Prior statements that no v3 live run had occurred were outdated. Their original reports and adjudications remain separate historical artifacts; this documentation update grants no new live-run approval. Reports may reside outside this folder when a custom output path was used.

## What scores mean

The observer captures actual selected tool names, raw/parsed arguments, selection order, IDs and duplicates before dispatch. References are never inserted into the application's prompt. Ragas scores a selection-only transcript; it does not judge SQL results, retrieved evidence or the final answer.

| Report field | Interpretation |
| --- | --- |
| `ragas_score` | Unmodified Ragas score for the selected approved comparison plan. Invalid calls/scoring failures can leave it unavailable. No-tool cases use a separate deterministic assertion. |
| `score` | Guarded score; extra argument keys or execution failures can reduce it. It is not pure tool-selection accuracy. |
| `passed` | Exact canonical match to an approved plan, with no request/tool execution failure. It does not check final-answer usefulness. |
| `failure_details` | Reference differences, invalid calls, order problems or execution/scoring errors. A difference needs diagnosis before being called a model failure. |
| `manual_review_required`, `free_text_only_mismatch` | Review flags, not automatic acceptance of rewritten questions. Changes only to retrieval depth do not currently receive the free-text-only label. |
| `tool_execution_errors`, `execution_error` | Tool/backend failures or request-level exceptions, separately retained. |
| `raw_model_answer` | Original final model text captured before application rendering. Missing text remains null, not reconstructed. |
| `answer_validation_errors`, `final_answer` | Application validation messages and the answer after rendering. A blank validation list is not a faithfulness judgment. |

Canonical comparison applies actual tool defaults and permitted case/whitespace/filter-list normalization. Free-text questions are otherwise compared literally. Equivalent paraphrases and unlabeled routes may therefore have low scores. Keep company, product, dates, Issue/Sub-issue and task intent strict; never ignore the question argument or automatically accept all retrieval depths. Follow `reference-policy.md` for adjudication, retaining raw scores and recording judgments separately.

The summary's `mean_tool_call_accuracy` is the mean guarded score. It includes execution effects. Exact pass rate, raw scores, manual adjudications, execution failures and answer usability should be reported distinctly. A no-tool match verifies only that no tool was chosen, not that the clarification was correct.

Report version 3 retains the original final model text as `raw_model_answer`, separately from `final_answer`, using the existing completion observer. No additional API call is made. Historical reports remain unchanged and do not acquire this field retroactively. A failure before the final completion leaves the raw answer null; the selection trace can survive even when a turn fails before returning its execution log.

## Request limits and accounting

Ragas ToolCallAccuracy itself is deterministic and makes **zero judge requests**. A live application turn can call the outer model, the SQL model and query embeddings. It reuses existing narrative embeddings; this evaluator does not index narratives.

The guard enforces total and per-case HTTP caps before dispatch, counting SDK and application retries. Any denial stops the run. It blocks unexpected endpoints, redirects, streaming and asynchronous requests, and permits only a single short query per embedding request. Defaults are 25 total and 8 per case; each approved run must use its agreed limits. These are request limits, **not a dollar cap**.

The production default remains `gpt-4o-mini`. The approved comparison configuration supports the outer-agent snapshot `gpt-5.4-mini-2026-03-17` with reasoning `none` and temperature `0.1`; SQL remains `gpt-4o-mini` and embeddings remain `text-embedding-3-small`. During that comparison, rejected access/configuration stops the run without a fallback model.

The HTTP ledger records requests, response model/status, reported input/output/cached tokens, latency and estimated cost. It stores no credentials or HTTP request/response bodies. Tool results, including retrieved evidence, are retained in the case report. Missing usage stays unknown, including unsuccessful requests. Cost estimates use the explicit pricing snapshot in `request_guard.py`; they are not invoices and must be reviewed before a new live approval.

Tracing and Ragas telemetry are disabled by the evaluator. Transitive LangChain/LangSmith dependencies are evaluation dependencies; the application is not built on those frameworks.

## Reproducibility and later work

Each live report records dataset/source hashes, corpus revision, models, selected cases, package versions and scoring/normalization versions. The runner checks corpus revision, coverage and counts around each case and checkpoints reports after each completed case. Interrupted runs list attempted and unrun cases.

Preserve dataset v1/v2/v3, original raw reports and adjudication history. Do not combine scores from different model/reference/source versions into one headline accuracy. Deterministic test fixture scores are not live performance measurements.

Future cases need independently justified reference plans and held-out questions. Future SQL/retrieval/answer metrics need their own valid labels and implementation. Existing source IDs are not exhaustive relevance judgments, and the nullable answer references are not yet gold answers. The reserved Text-to-SQL component candidate remains documented in `reference-policy.md`; it is not part of the current tool-selection run.

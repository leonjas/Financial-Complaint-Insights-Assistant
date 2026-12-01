# Evaluation

## Four evaluation areas

| Evaluation area | Metric | Recorded result and scope |
| --- | --- | --- |
| **1. Tool Calling** | [Tool-Calling Accuracy](tool_calling/README.md) | **19/22** tool selections matched an approved plan. **15/17** structured argument checks passed on matching plans with value references. An earlier tool-use run scored 21/22 and 18/18 respectively. |
| **2. SQL Accuracy** | [SQL Execution Accuracy](sql_execution/README.md) | **13/13** eligible end-to-end results matched independent numerical expectations. A separate review of query conditions passed **12/13**. The standalone generated Text-to-SQL benchmark is pending. |
| **3. RAG Retrieval** | [RAG Context Precision](retrieval_quality/README.md) | **0.8457** mean LLM-based context precision (10 questions, 82 passages). **0.7500** mean ID-based precision (4 questions, 28 reviewed pairs). These scores use traces collected before Cohere reranking. |
| **4. Response Quality** | [Answer Correctness](response_quality/answer_correctness/README.md) | **0.6684** mean Ragas score across **22** saved answers. The judge compared each displayed answer with a reference. A broad reference can omit other valid examples. |
| **4. Response Quality** | [Faithfulness / Groundedness](response_quality/faithfulness/README.md) | **0.9775** mean Ragas score across **12** saved answers using narratives. Both focused answers scored 1.0000 for support in the supplied evidence, yet each included complaints outside the requested scenario. |

The November 16, 2026 end-to-end diagnostic covered 22 development questions (20 fresh executions and two verified reused answers). Four conditional questions were excluded. The expanded response-quality evaluation scored those saved answers. The retrieval scores come from an earlier cohort. Ragas reports mean scores on a 0–1 scale. [Shared dataset](dataset.json)

## Current version and decision

**915 local tests passed**, including PostgreSQL integration tests. The offline checks used saved evidence or the local database. Separate manual observations are labeled below.

| Case | Verified on the updated code | Still open |
| --- | --- | --- |
| July 2025 credit-card count and difficulties | The manual run returned 8,105 complaints and five narratives. All three proposed pairs of quotations failed verification. With the same five narratives and manually selected sentence numbers, the app displayed the count and passages from #14918438, #14394509 and #14904052. | Whether a fresh model selects sentences that actually describe the difficulties. The replay tested citation and display with fixed selections. |
| Q2 · Charges after cancellation | Replaying the exact saved model selection and five retrieved complaints displayed both clear matches (#11878362 and #18218201), up from one. Each displayed passage came from its cited complaint. The ambiguous renewal (#15616817) and the other two near misses stayed out. | The wording check can miss valid timelines expressed differently. Future model selections can differ. |
| Requested cancellation went unprocessed | A single selection in #13645581 reproduced the request-only answer. With a manually supplied start and end phrase, the app displayed the request together with the merchant’s failure to cancel and the continuing charges. The same approach showed a declined card followed by a shipping notice in #14391826. | The model still chooses the passage. A genuine single sentence can omit a requested outcome. These two cases test display using controlled selections. |
| Q3 · August 2025 Chase count and examples | **Partial in a subsequent manual Streamlit test.** The user observed 488 complaints, 274 eligible narratives and two retrieved accounts. The answer cited #15332663 (closures after returned payments). It omitted #15374663 (payment access and late fees). Earlier PostgreSQL checks independently verified the count and company scope. | The raw draft for this manual test was unavailable during review. The earlier capped run below stopped before final generation. |

In a controlled replay using the two indexed narratives, literal source phrases displayed both citations. A paraphrased second phrase reproduced the one-citation warning. Selecting only the first complaint and appending commentary also reproduced it. The warning does not identify which event occurred in the manual test. To inspect a session, open **Analysis Details → Technical Details → Model draft before citation checks** and compare the selection with the delivered narrative. The app keeps the draft in that chat session.

All 22 archived answers and their validation results matched the pre-change replay exactly. All 13 saved SQL numerical checks passed. The full suite also exercised ambiguous company names, abstention, broad answers and source attribution. [Evidence tests](../tests/test_targeted_evidence.py) · [PostgreSQL tests](../tests/test_postgres.py)

### Final live verification, December 1, 2026

Before the two changes above, each question ran once with empty chat history through the same agent Streamlit uses, with the current PostgreSQL database, Chroma index and configured providers. The cap was seven provider requests per question, including retries. The review used the final answer returned for display and inspected the delivered source passages. A request stopped before final generation counts as an incomplete answer.

| Live question | Observed result | Provider requests | Estimated USD |
| --- | --- | ---: | ---: |
| Q2 · Show complaints where the merchant continued charging after subscription cancellation. | **Correct citation, incomplete coverage.** One of two clear retrieved matches appeared. #11878362 explicitly reports continued charges by the same merchant after cancellation. The ambiguous #15616817 was omitted. | 4 | $0.00591 |
| Q3 · Count August 2025 Chase credit-card complaints and give two cited examples. | **Correct intermediate count, incomplete run.** SQL returned 488 complaints, including 274 with eligible narratives. The request cap stopped the run before a final answer or either example could be displayed. | 7 | $0.00572 |

**Q2.** `retrieve_complaint_narratives` searched all companies for credit cards from January 1 through December 31, 2025, with `top_k=5`. Cohere ranked the results. The model nominated all five complaints. Its selection for Barclays #18218201 copied genuine, contiguous words across a sentence boundary. The validator at the time required a phrase within one sentence and discarded that clear match. #13645581 describes an unprocessed cancellation request and #16862017 describes cancellation after renewal. The omission notice appeared alongside the Wells Fargo example. This run had qualifying evidence, so a no-match answer was not exercised.

**Q3.** `query_complaints` first attempted to combine the count and example problems in an unsupported SQL aggregation. `analyze_complaints` and `retrieve_complaint_narratives` then requested the company label `Chase`, which required clarification. With the stored label `JPMORGAN CHASE & CO.`, the credit-card filter and the full August date range, `analyze_complaints` returned 488. The corrected two-example retrieval reached query embedding on request seven. No Cohere rerank or final generation followed. The source CSV independently contained 488 distinct matching complaints. Passage verification for Q3 remains demonstrated only in the controlled replay below.

Total estimated usage was **$0.01163 for 11 requests**. All 11 returned usage. Q2 used two chat requests, one query embedding and one rerank. Q3 used four agent chat requests, two SQL-planner requests and one query embedding. The local run records retain the exact Q2 answer, raw model outputs and per-request accounting. These two development questions do not establish an overall quality score.

### Manual questions replayed offline

Before that live verification, the following checks used retrieved complaints and controlled model drafts with the validators under comparison at the time. The original failed Chase draft was unavailable.

| Case | Before | After |
| --- | --- | --- |
| Subscription cancellation followed by billing | Both a prose draft and a source-selection draft displayed all three nominated IDs, including one with ambiguous timing. | Both displayed #11878362 and #18218201. Adding a cancellation request the merchant did not process and a cancellation after renewal produced the same two IDs. The wording check can miss valid accounts, particularly when the sequence spans sentences. |
| Chase complaints in August 2025 | A reconstructed selection with introductory prose and fenced JSON displayed the verified count of 488 and withheld both examples. | The same selection displayed 488 and source-owned passages from #15374663 and #15293102. The precise trigger in the original live draft remains unknown. |

Replaying 22 archived answers preserved all displayed citation sets and validation statuses. In 21 cases the displayed answer matched exactly. In one case a comma moved outside a quotation to match the source. All 13 saved numerical checks passed. These replays measure validation and display on fixed inputs. [Regression cases](../tests/test_targeted_evidence.py)

The last live comparison used identical evidence for each pair. Both earlier versions met the primary requirement on **8/19** questions. Broad answers improved from **1/10 to 7/10**, while historical focused answers fell from **1/2 to 0/2** and correct no-match explanations fell from **3/3 to 1/3**. The project kept independent passage validation and restored the simpler focused-answer instructions. In offline replay, three of six withheld broad drafts recovered passages. Stricter attribution also withheld two previously useful narrative sections. [Paired comparison and partial-revert replay](studies/targeted_rag/live-results-2026-12-01.md) · [Earlier eight-case synthetic comparison](studies/stabilization/live-results-2026-12-01.md)

The earlier end-to-end review rated relevance **10/12**, factual support **6/11** and claim-to-source support **7/11**. One additional case remained uncertain on each support measure. These were AI-assisted case reviews. The historical comparisons reused development questions and included synthetic scenarios without independent human labels.

## Reproduce the offline checks

From the repository root, activate the project environment and install the evaluation dependencies. On a fresh machine, prepare the tokenizer vocabulary once. For the full PostgreSQL suite, point `TEST_DATABASE_URL` at a disposable test administrator connection with permission to create databases and roles. Those integration tests skip when the variable is absent. [Setup guide](../docs/setup.md)

```sh
python -m pip install -r requirements-evaluation.txt
python -c "import os,tiktoken; from dotenv import load_dotenv; load_dotenv(); tiktoken.encoding_for_model(os.getenv('OPENAI_CHAT_MODEL','gpt-4o-mini'))"
python -m pytest tests -q -p no:cacheprovider
python -m evaluation.tool_calling.run
```

The last command prints the tool-evaluation plan. A checkout with the retained local evidence can also rescore historical tool calls and check the 13 archived SQL results. Choose an unused output filename for each tool rescore.

```sh
python -m evaluation.tool_calling.run --replay evaluation/results/tool_calling.json --output evaluation/results/recheck.json
python -m evaluation.studies.stabilization.replay after
```

`replay after` applies the current answer validator to the saved 22-case review. The historical `before` replay and the stabilization comparison's `baseline` mode require the original `evaluation/results/stabilization/before-source.zip`. That archive is unavailable in this checkout, so both commands stop before evaluating any answers. The later partial-revert backup belongs to a different version.

## Shared code and historical studies

| File or folder | Why it is kept |
| --- | --- |
| [request_guard.py](request_guard.py) | Caps API requests and records usage across evaluators, including retries. |
| [answer_audit.py](answer_audit.py) | Captures end-to-end tool evidence, compares SQL results and summarizes case reviews. The offline SQL replay uses its comparison logic. |
| [answer_quality.py](answer_quality.py) | Shares the input preparation and scoring code used by Faithfulness and AnswerCorrectness. |
| [studies/](studies/) | Holds the two historical comparisons, their fixed scenarios, runners and written results. The original `evaluation.stabilization` and `evaluation.targeted_rag` module names are retained for compatibility. |

## Current local artifacts

The reviewed pilot reference file at `evaluation/response_quality/answer_correctness/references.json` stays local because it includes original complaint narratives. Restore it at that path to prepare the historical response-quality pilot. [Pilot reference details](response_quality/answer_correctness/README.md#references)

The Git-ignored `evaluation/results/` holds the historical tool traces, retrieval labels and scores, four-answer pilot results, the reviewed 22-case evidence, and the request ledgers. The pre-revert source snapshot is `results/partial-revert/before-source.zip` relative to this guide. The expanded Ragas run used the separately frozen bundle `expanded-ragas-saved22-v1-2026-11-16`. Raw generation drafts and earlier baseline snapshots were removed during a previous cleanup, so exact replay of those live comparisons is unavailable. The published reports retain the results, case judgments and scoring rules.

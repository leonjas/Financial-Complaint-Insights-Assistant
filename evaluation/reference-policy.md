# Tool-selection reference policy — v3, 2026-11-10

## Current status and provenance

The five-case v1 pilot and remaining 17-case v2 run are complete (22 executed cases). The latter had 75 total / 8 per-case HTTP request caps including retries. All original reports, raw scores and adjudications are preserved. The post-run review found 15 ordinary accepted routing outcomes, one snapshot-conditional company-ranking outcome and six routing-problem traces (one recovered). These are reviewed outcomes, not replacement Ragas scores. Four additional manual cases remain unrun and excluded.

The user approved this v3 reference update and deterministic validation only. No live regression or next metric is authorized by this update. `dataset.json` is the active `credit-card-2025-shared-v3`; exact original datasets are archived under `references/`. Original pre-v3 README/policy bytes and their manifest are under `history/`. The v2 policy's statements about unrun cases describe its historical point in time, not current run status.

## Approved v3 additions

Preserve all primary Text-to-SQL plans, original question strings, existing alternatives and future-metric labels. Add only these eleven independently contract-justified plans:

| Case | Additional plan(s) |
| --- | --- |
| narrative_coverage | Ungrouped full-year/product analytics; read matched_narrative_total or narrative_count, not matched_total. |
| fees_exact_count | Ungrouped July/product/exact-Issue analytics. |
| july_count_and_examples | Keyword-free filtered count + RAG; ungrouped July/product analytics + RAG. |
| chase_august_count_and_examples | Ungrouped exact company/product/August analytics + identically scoped RAG. |
| fees_august_count_and_examples | Exact-Issue count + RAG; ungrouped exact Issue/product/August analytics + RAG. |
| year_trend_and_examples | Monthly full-year/product trend + identically scoped RAG, subject to the snapshot condition below. |
| all_months | Month-grouped full-year/product analytics, group_asc, limit 12, subject to the snapshot condition. |
| monthly_growth | July–August monthly trend; month-grouped July–August analytics, group_asc, limit 2. Both supply the two full-month operands under the previously approved arithmetic policy. |

Exact dates, company/product/Issue/Sub-issue, grouping and ordering remain material. Independent SQL/RAG calls may be reversed; required calls may not be omitted, duplicated or supplemented by unrelated tools. Neither simple count nor category-keyword count supports company filters. A literal category substring is not an exact Issue definition or a narrative classifier.

## Meaning and retrieval-depth review

Each RAG case now has intent guidance in review_notes. Review the complete plan and both free text and structured arguments: preserve the task, specific narrative concepts, exclusions and comparisons. Exact metadata filters may carry a category or population that need not be repeated verbatim in the vector query. They do not excuse losing a separate concept such as cancelled subscription/continued fees or prequalification/unwanted card/hard inquiry. Do not invent additional category restrictions.

Keep the raw question comparison (case/whitespace only) and manual review for unlisted paraphrases. Do not copy observed phrases into accepted_alternatives just to improve scores, remove question from scoring, or auto-accept changed meaning. Review of meaning does not establish equal embeddings, ranking, Context Precision or faithfulness.

The default top_k=5 is not itself a user-specified evidence requirement. A schema-valid different depth can be manually reviewed when the user gave no depth, with evidence budget and sufficient examples considered. It is not automatically accepted; an explicit user requirement remains material. Similarly, order/limit can be incidental to an ungrouped total but are essential to rankings and ordered series. No global argument suppression or scoring change is made.

## Snapshot-dependent routes

Fixed trend and month-grouped analytics aggregate observed rows; unlike the semantic monthly view they do not fill empty calendar months. The frozen 2025 independent reference has all twelve populated months. The recorded all-months and year-trend routes are therefore valid for this snapshot, and new month-grouped alternatives retain all twelve rows in chronological order. Re-review after any dataset revision; the live runner's revision guard remains mandatory. A call-only score does not verify returned bucket completeness.

Growth operand routes require both full July/August counts and a defined prior denominator; do not generalize them to missing/partial months or zero denominators. Arithmetic/answer correctness is separate. Generated SQL must still use standardized monthly_metrics.growth_pct.

Company ranking has NO new unconditional analytics alternative. Its recorded five nonmissing, correctly ordered tool rows matched the independent reference, but the contract includes null groups and NULLS LAST is only a tie-breaker. Snapshot acceptance does not guarantee exclusion on other data. Its final answer's reversal of TransUnion/Synchrony remains a separate answer-quality observation.

Less-direct distribution totals and conditional category-discovery routes remain review candidates, not new automatic plans. Inspect the actual returned fields and completeness; never sum a truncated distribution as a population total.

## Four cases remain manual and excluded

| Case | Conditional requirement not enforced by a call-only metric |
| --- | --- |
| category_discovery_then_examples | Discover first, use returned exact labels, disclose the mapping, and check capped-result completeness. If mapping remains ambiguous, clarify; the current combined fixed-plan schema cannot encode conditional branching. Do not mark ready or add unconditional discovery substitutes. |
| missing_comparison_periods | Ask for periods; delegation is only a candidate if the planner clarifies without inventing dates or calculating a comparison. No new automatic alternative. |
| ambiguous_improvement | Existing delegated candidate must return clarification about metric/direction/periods, not an invented computation. |
| missing_customer_denominator | Existing delegated candidate must identify unavailable customer denominators, not substitute count or complaint share. |

No-tool assertions do not validate the clarification text. Likewise matching query_complaints does not establish clarification/unsupported behavior. Keep review_status=manual_review for all four; no held-out cases are added.

## Historical records and future scoring

The archived [v2 policy](history/reference-policy-v2.md) retains the original pilot decisions, original hashes and the proposed `company_narrative_coverage_ranking` SQL Execution Accuracy component case. That component test remains reserved and unrun. The current revision does not authorize it or any other metric.

Raw scores and manual outcomes must remain separate. Any later offline rescore must use a new output file, identify v3 and the reused historical traces, and be labeled retrospective. It is not a new model run or an independent held-out benchmark. Existing exact-reference failures may remain because question strings deliberately have not been replaced.

# SQL Execution Accuracy

**Status: the 22-case end-to-end development diagnostic matched independent numeric expectations in 13/13 eligible cases. The standalone generated Text-to-SQL component evaluation below remains pending.** These are different evaluation scopes. Tool Selection Accuracy does not measure whether SQL returns the right numbers, and numeric agreement does not establish correct predicates or presentation. The later missing-name/view and headline-rendering fixes passed local regression checks without regenerating these answers.

## Intended method

Use a declared subset of shared case IDs requiring SQL calculations. Independently author reference SQL and execute it with read-only PostgreSQL access against the frozen dataset. Review the expected results before generating model SQL. Existing `expected_sql_result` fields are starting references, not a complete verified oracle for every case.

Call `TextToSQL.ask` directly with normal semantic context, SQL validation, permissions, and limits to exercise the Text-to-SQL component independently of routing. Capture generated SQL, attempts, execution status, and returned rows. Compare result sets, types/nulls, calculation precision, and ordering where requested. Declare numerical tolerance and tie-breaking before scoring. Equivalent SQL may pass through equivalent results; string equality is not the metric.

The proposed case-level score is correct results / attempted eligible cases. Generation, validation, execution, or incorrect-result failures are failures with distinct diagnostics; explicitly aborted infrastructure runs must be reported rather than silently dropped. A successful query is not automatically correct. Predefined-tool SQL tests and generated-SQL component results should be labeled separately.

## References and trace reuse

Reuse `dataset.json` IDs and independently validated result fields. Saved `trace.executed_tool_calls` contains prior SQL/results where present, but those outputs cannot define their own expected answers. Snapshot consistency is necessary when reusing an old trace.

The reserved future component candidate `company_narrative_coverage_ranking` is not an active case: among companies with at least 100 Credit card complaints received in 2025, exclude missing names and return the ten highest eligible-narrative percentages. Return company, total count, narrative count, and percentage rounded to two decimals. Rank by unrounded percentage descending, total count descending, then company ascending. Fixed count-ranked analytics cannot generally establish this global ratio ranking. Independently establish its reference SQL/results before adding or running it.

## Results to record when implemented

Record case IDs, reference/query/result hashes, corpus revision, generated SQL/attempts, expected versus actual rows, pass/failure reason, and overall numerator/denominator. The standalone Text-to-SQL component evaluation remains future work; the current diagnostic reuses the production end-to-end workflow.

## Original 22-case diagnostic oracle

`oracle.py` independently scans the six original CFPB CSV exports, using only the 2025 Credit card scope and unique complaint IDs. It cross-checks the new counts, monthly counts and company ranking with an in-memory SQLite query, without invoking application SQL. `expected_results.json` records all 13 applicable case expectations, source hashes and SQL queries. Existing independently verified eligible-narrative count (41,516) is reused explicitly; it was not redefined by a new narrative-quality rule.

Exact Issue `Fees or interest`: **July 664; August 620**. The raw population remains 89,978, with July 8,105 and August 7,919; July-to-August change is −2.2948797…%. Growth result equivalence permits 0.005 percentage-point absolute error (two-decimal reporting); integer counts require equality. Company ordering is count descending, then trimmed company name ascending, with NULL and blank names excluded and exactly five results. Synthetic null/blank/tie tests verify the policy even when the frozen top-five population has no cutoff tie.

The 22-case review separates numeric result equivalence, SQL predicates/ordering requirements, and the displayed answer. Matching numbers alone do not certify that a generated query correctly excludes missing company names or expresses the intended filters. Generated SQL and actual rows remain available for that review. In particular, a correct raw five-row result and an incorrect 20-row display are different failure stages.

To reproduce independently (no API calls):

```sh
.venv/bin/python -m evaluation.sql_execution.oracle \
  --raw-dir data/raw --dataset evaluation/dataset.json \
  --output /absolute/path/new-oracle.json
```

Do not overwrite the frozen oracle or use application-generated SQL results as its source. This preparatory work does not create a new SQL accuracy score or approve additional Ragas reference answers.

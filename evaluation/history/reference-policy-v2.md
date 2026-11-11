# Tool-selection reference policy — adjudication 2026-11-10

This policy implements the user's explicit review of the five-case pilot. It makes no live requests and does not change production behavior. Agreement with one reference string is distinct from selection of an appropriate tool plan.

## Preserve history

The original run used `credit-card-2025-shared-v1`, SHA-256 `6f3e182235ca1958cda0542cd06375a3194f92e05df0d00e4702f30251fe485a`.
Its raw report SHA-256 is `1c43062583a2dc2246cea2617dbc49e9986292b55bccb382f2044ac37f79d54a`. Do not overwrite that report, its scores, or its review flags. Separately recorded manual adjudication is not a new Ragas score or a new live run.

`credit-card-2025-shared-v2` retains all 26 cases and adds one manually approved alternative plan to `monthly_growth`. This is a disclosed post-pilot policy revision, not an independently held-out label. The original primary plan, two RAG reference questions, all other expectations and future-metric references remain unchanged. Do not compare v1/v2 aggregate scores as if the reference policy were identical.

## Decisions

| Case | Original raw Ragas | Adjudicated tool selection | Outstanding question |
| --- | ---: | --- | --- |
| monthly_growth | 0.0 | Accept the two successful, correctly scoped SQL count calls | Derived arithmetic remains a separate answer/calculation assessment |
| chase_august_examples | 0.875 | Accept the observed retrieval intent with exact company/product/August scope | Broader query may change ranking; Context Precision pending |
| july_count_and_examples | 0.9375 | Accept the count plus retrieval intent with identical product/July scope | Broader query may change ranking; Context Precision pending |

### Monthly growth

The requested July and August periods determine two independent counts, each including complaints without narratives. The recorded tools returned 8,105 and 7,919, both successfully. They provide the required operands; no tool-selection requirement mandates Text-to-SQL for this question. The original query_complaints plan remains acceptable. Either order of the two independent counts is valid; missing, repeated, extra or incorrectly scoped calls do not satisfy this alternative.

Accepting this route does not guarantee correct model-side arithmetic. It also does not change the semantic model's requirement that generated SQL use the standardized growth_pct view for that metric. First-month, zero-denominator and incomplete-period handling are not generalized from this one full-month comparison.

The runner already sets the guarded result to zero for execution failures even when selected calls match. A successful call with unusable or inconsistent operands needs review rather than a claim that it supports the calculation; this is not a new SQL Execution Accuracy implementation.

### RAG paraphrases

For the observed Chase query, “difficulties in credit card complaints” retains the broad qualitative intent; company and August constraints are supplied explicitly as structured filters. For the combined July query, “difficulties consumers describe in credit card complaints” retains the requested qualitative intent, while July/product scope matches the count tool. These are accepted as tool-selection decisions after review of the recorded arguments and successful scoped retrieval.

This does **not** establish identical embeddings, ranking, relevance, Context Precision or Faithfulness. Both cases retain a future retrieval-quality review flag. Do not add the observed phrases to accepted_alternatives merely to improve scores; they remain manual adjudications of these specific traces.

Future free-text differences continue to receive raw scores and REVIEW flags. A reviewer must check the intended task, named problem, exclusions, comparisons and every structured filter. For example, changing a dispute question to a rewards question is not equivalent despite identical metadata filters. Never globally remove `question` from scoring, automatically accept paraphrases, or accept a broadened query that loses a requested concept.

## Invariants

- Preserve exact company, product, date, Issue and Sub-issue requirements; extra filters can be as wrong as missing filters.
- Preserve required tools, multiplicity and dependencies. Flexible ordering applies only to independent calls; dependent workflows stay strict.
- Preserve schema validation and error accounting. Execution success and selection correctness remain separate recorded facts.
- Record manual decisions with the source report hash, original scores, rationale and remaining metric-specific flags. Do not rewrite historical results or claim a new Ragas accuracy from adjudications.
- The remaining 17 ready cases and four manual-reference cases remain unrun. This decision does not authorize additional requests or a pilot rerun.

## Proposed independent Text-to-SQL case — not executed

Proposed ID: `company_narrative_coverage_ranking`. This is a proposal, not an added active dataset case.

> Among companies with at least 100 Credit card complaints received from 2025-01-01 through 2025-12-31 inclusive, which ten have the highest percentage of complaints with an eligible narrative? Exclude missing company names. Return company, total complaint count, eligible narrative count and percentage rounded to two decimals. Divide each company's eligible narrative count by all its complaints in that period. Rank by the unrounded percentage descending, then total complaint count descending, then company ascending.

This definition comes from the existing company/date/product/has_narrative fields and complaint_count, narrative_count and share_pct metrics. It does not invent category mappings or imply that a narrative is accurate or relevant.

The fixed analyze_complaints tool returns counts but offers only count_desc/count_asc/group_asc ordering, at most 100 groups, and no HAVING or ratio-ranking parameter. Taking its first 100 companies cannot generally establish the global top ten by this ratio. Dynamic SQL can apply the minimum-count condition and ratio ranking before LIMIT.

After separate approval, exercise **TextToSQL.ask directly as a component coverage test**, using the ordinary semantic context, validator and restricted executor. Record generated SQL, attempts, result status and evidence of an actual generation request. This guarantees testing that component without forcing the normal tool router or scoring a legitimate alternative route as wrong. If later added as an end-to-end routing case, query_complaints is a natural reference, but independently justified complete alternatives still need review. No new runner/metric is implemented here.

Independently authored reference SQL shape (not executed against production and no expected numeric rows asserted):

```sql
WITH company_totals AS (
    SELECT company,
           COUNT(*) AS complaint_count,
           COUNT(*) FILTER (WHERE has_narrative) AS narrative_count
    FROM analytics.complaint_facts
    WHERE product = 'Credit card'
      AND received_date BETWEEN DATE '2025-01-01' AND DATE '2025-12-31'
      AND company IS NOT NULL
    GROUP BY company
    HAVING COUNT(*) >= 100
)
SELECT company, complaint_count, narrative_count,
       ROUND(100.0 * narrative_count / NULLIF(complaint_count, 0), 2) AS narrative_coverage_pct
FROM company_totals
ORDER BY 100.0 * narrative_count / NULLIF(complaint_count, 0) DESC,
         complaint_count DESC, company ASC
LIMIT 10
```

A later SQL-execution evaluation would need an independently checked result oracle; none is fabricated here. A query result or a tool-selection pass alone does not establish the other four metrics.

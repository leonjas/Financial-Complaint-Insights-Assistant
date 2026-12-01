# Retrieval Quality — Context Precision

Latest measured results: **LLM-Based Context Precision 0.8457** on 10 questions / 82 contexts, and **ID-Based Context Precision 0.7500** on four questions / 28 reviewed pairs. All **82 metadata checks passed**.

This is a revised development evaluation on frozen, pre-Cohere retrieval traces. The current application has since integrated reranking; it has not been rescored here. See the [scorecard](../README.md) for the other evaluation areas.

## Method

Ragas **0.4.3** supplies both metrics; they are reported separately.

- **`LLMContextPrecisionWithReference`:** assess each saved context's usefulness for the reviewed reference answer, preserving retrieval order. The input includes the question (the qualitative subquestion for combined requests), narrative, and verified company/product/receipt-date/Issue/Sub-issue. Complaint IDs remain outside judge-facing text. The standard average-precision formula is unchanged: average precision at ranks judged useful. It is not the fraction of relevant documents.
- **`scenario_v1` judge customization:** focused scenarios require their defining narrative conditions; broad questions need substantive support for at least one reference theme. Metadata establishes scope, not the consumer experience. These instructions are appended using Ragas' public prompt interface; schemas, examples and scoring remain standard. The exact instructions and hash are in `results/retrieval_quality.json`.
- **`IDBasedContextPrecision`:** compare unique retrieved IDs against reviewed positive IDs using topic relevance. Every retrieved candidate in the four scored questions has an approved label. Unreviewed contexts are not negatives. The metric measures the fraction of retrieved IDs labeled relevant, not ranking.
- **Metadata diagnostic:** independently check company, product, dates and categories; matching metadata alone does not establish topic relevance.

Both aggregate scores weight questions equally. Inputs are saved **post-budget evidence**, not all Chroma candidates. All narratives in the four ID cases were included in full, so truncation does not explain their scores.

Judge: `gpt-5.4-mini-2026-03-17`, temperature `0.1`, reasoning `none`. Approved references and the `scenario_v1` criteria were fixed before this run. They were developed using prior observations, so this is not a held-out benchmark.

## LLM results

| Case | Contexts | Context Precision | Judge-useful contexts |
| --- | ---: | ---: | ---: |
| `dispute_examples` | 8 | 1.0000 | 8/8 |
| `fees_july_examples` | 10 | 0.9765 | 9/10 |
| `chase_august_examples` | 10 | 0.6883 | 6/10 |
| `citi_july_examples` | 7 | 1.0000 | 7/7 |
| `capital_one_september_examples` | 10 | 1.0000 | 9/10 |
| `exact_subissue_examples` | 5 | 0.8875 | 4/5 |
| `cancelled_subscription` | 5 | 0.2500 | 1/5 |
| `prequalification_inquiry` | 10 | 1.0000 | 2/10 |
| `july_count_and_examples` | 9 | 0.6544 | 5/9 |
| `fees_august_count_and_examples` | 8 | 1.0000 | 8/8 |
| **Mean** | **82 across 10 questions** | **0.8457** | |

For example, prequalification scores 1.0000 with only two useful contexts because both appear first. Later negative verdicts do not lower this average-precision score. Cancelled subscription's sole useful context appears fourth, producing 0.2500.

Usage: **82 HTTP attempts**, 144,707 input / 9,699 output tokens, zero cached input, estimated **$0.15217575**, elapsed **173.02 seconds**. All requests succeeded; no retries, missing usage or guard stops. Enforced limits were 100 total and 12 per question. Costs use recorded run-time rates, not a spending guarantee.

## ID results and interpretation

| Case | Reviewed relevant / retrieved | ID Context Precision |
| --- | ---: | ---: |
| `chase_august_examples` | 10/10 | 1.0000 |
| `exact_subissue_examples` | 4/5 | 0.8000 |
| `cancelled_subscription` | 1/5 | 0.2000 |
| `fees_august_count_and_examples` | 8/8 | 1.0000 |
| **Equal-question mean** | **28 pairs across four questions** | **0.7500** |

The 23 relevant / 28 reviewed pairs give pooled precision of 82.14%, a different weighting, not the reported metric. The 54 remaining contexts have no approved topic label and are excluded from ID scoring.

In the saved cancellation trace, relevant complaint `14382970` ranks fourth. The other four describe nearby disputes without the defining cancelled-subscription experience. In the exact Sub-issue case, `15370001` matches category metadata but describes payment/billing-reporting errors rather than a substantive unresolved purchase dispute. These findings reflect the approved topic-based policy, not broken metadata filters. A purely category-membership question would need a different, explicitly defined labeling policy.

`results/id_context_precision.json` retains the existing scores, retrieved/reference IDs, reviewed explanations and provenance. The full source text remains in `results/retrieval_review.json`; no judge or label changes were used to produce this separate file.

## Limits and judge review

- Broad references are illustrative, not an exhaustive list of valid themes. A relevant complaint can fail usefulness-to-reference judgment.
- The judge agrees with **24/28 topic labels**: 19/23 relevant accepted and all 5 irrelevant rejected. These labels measure topic relevance, not precisely reference usefulness, so this is not judge accuracy. The eight selected reference-usefulness diagnostic pairs agreed 8/8, but informed prompt development and are not independent validation.
- Chase `15551997`, Capital One `15767295` and July `14737996` show potentially over-strict partial-support judgments. Prequalification `14882146` was accepted without clearly establishing the complete requested scenario. Raw verdicts are retained, not corrected to match a preferred score.
- Reference sources overlap evaluated results for cancellation `14382970` and prequalification `14391826`. Both were independently checked against source data; overlap can still bias evaluation.
- Four purposefully selected ID cases and ten LLM cases cannot establish production reliability. Reranking can improve ordering without eliminating distractors or guaranteeing citation support; the integrated pipeline needs its own evaluation.

## Files and reproduction

Current local artifacts under `evaluation/results/`:

| File | Contents |
| --- | --- |
| `tool_calling.json` | Frozen source traces |
| `retrieval_review.json` | Approved inputs, references, contexts, labels and provenance |
| `retrieval_quality.json` | Raw LLM results, embedded input pool, exact prompt and usage |
| `id_context_precision.json` | Four unchanged ID scores and label evidence |

Generated files are Git-ignored; this README publishes the results and limitations. Exact reproduction needs the matching local bundle and shared dataset. No archived drafts or earlier judge reports are required.

Offline validation, with no API calls:

```sh
.venv/bin/python -m evaluation.retrieval_quality.run --judge-criteria scenario_v1
.venv/bin/python -m pytest tests/test_retrieval_evaluation.py tests/test_evaluation_request_guard.py -q -p no:cacheprovider
```

`scenario_v1` is the CLI default. A separately authorized LLM-only run can reuse the approved pool:

```sh
.venv/bin/python -m evaluation.retrieval_quality.run \
  --approved-live --llm-only --judge-criteria scenario_v1 \
  --pool evaluation/results/retrieval_review.json \
  --output evaluation/results/retrieval-next.json
```

The runner enforces 100 total / 12 per-question HTTP attempts including retries, rejects existing output paths, and records exact judge outputs and usage. Omitting `--llm-only` also runs local ID scoring on fully reviewed cases. `--consistency` is an optional diagnostic for approved pairs, not another metric. None of these commands reruns retrieval or generates application answers. For new input preparation, `prepare.py` creates a review pool; references and labels must be reviewed before scoring.

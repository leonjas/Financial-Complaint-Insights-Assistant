# Answer Correctness

Latest completed development evaluation: **0.6684**, **22/22 scored** saved answers, frozen set `expanded-ragas-saved22-v1-2026-11-16` (2026-11-16). This evaluates the original saved final user-visible answers from Mini + Cohere, not newly generated answers from today's code. Later SQL/view and presentation fixes are not reflected. The four-answer pilot remains separately below; scores across these cohorts are not a controlled before/after comparison.

## Expanded saved-answer results

| Case | Score |
| --- | ---: |
| `july_count` | 0.9381 |
| `august_count` | 0.3697 |
| `year_count` | 0.8335 |
| `narrative_coverage` | 0.5736 |
| `monthly_growth` | 0.5056 |
| `company_ranking` | 0.9326 |
| `all_months` | 0.7112 |
| `fees_exact_count` | 0.7086 |
| `company_august_count` | 0.2372 |
| `dispute_examples` | 0.8034 |
| `fees_july_examples` | 0.6241 |
| `chase_august_examples` | 0.8402 |
| `citi_july_examples` | 0.7551 |
| `capital_one_september_examples` | 0.8288 |
| `exact_subissue_examples` | 0.8502 |
| `cancelled_subscription` | 0.3738 |
| `prequalification_inquiry` | 0.6900 |
| `july_count_and_examples` | 0.6622 |
| `chase_august_count_and_examples` | 0.5407 |
| `fees_august_count_and_examples` | 0.7748 |
| `year_trend_and_examples` | 0.7303 |
| `outside_product_and_year` | 0.4211 |
| **Mean (22/22)** | **0.6684** |


Category means: SQL-only **0.6456 (9/9)**, RAG-only **0.7207 (8/8)**, combined **0.6770 (4/4)**, out-of-scope **0.4211 (1/1)**. Focused subset **0.5319 (2/2)** and broad/reference-sensitive subset **0.7410 (10/10)** overlap the task categories.

Usage: **110 successful requests** (66 judge + 44 embedding); 73,992 judge input tokens, 31,161 output tokens, and 7,277 embedding input tokens; zero cached input; estimated **US$0.19586404**. No retries, missing usage or unscored eligible answers.

All 22 expanded references were explicitly accepted and frozen separately. Nine numerical references use independent SQL expectations; two focused references require complete scenarios; ten broad/combined references use independently source-checked examples from delivered evidence; one describes dataset boundaries. The ten broad references are not independent or exhaustive ground truth, and must not be copied from the generated answers or treated as mandatory exhaustive theme lists.

Important disagreements preserved in the raw scores:

- August's correct **7,919** and Chase's correct **488** receive low scores partly because date, product, narrative-count and implementation notes are absent from short references. This does not invalidate the separate 13/13 SQL numerical check.
- Monthly growth includes **−186 / −2.29%** in the saved table, but the judge calls them missing because they are not phrased as decreases. The old prominent combined-total headline is a separate, subsequently fixed presentation issue.
- **5/22 cases** contain identical statements in both TP and FP: `dispute_examples`, `fees_july_examples`, `citi_july_examples`, `fees_august_count_and_examples`, `year_trend_and_examples`. Other labels also contradict their reasons. These are judge-consistency failures; scores were not manually repaired.
- The focused answers' off-reference additions are partly detected, but reference mismatch is not a complete scenario classifier. Correctness accepts the unsupported Chase frequency and Capital One causal connection; pooled fact comparison does not verify each citation.
- Broad examples and suitable caveats can be penalized for differing wording or omitted reference details. The out-of-scope answer's explicit coverage also receives inconsistent FP/FN classifications.

Do not present **0.6684 as 66.84% accuracy**, replace source-level diagnosis with this average, or rewrite references after seeing scores to improve the result.

## Method

Ragas **0.4.3** `ragas.metrics.collections.AnswerCorrectness` uses its standard prompts and defaults: factual comparison weight **0.75**, embedding similarity weight **0.25**, factuality beta **1.0**. Inputs are the original question, displayed `final_answer` as `response`, and an approved reference answer (independence and coverage depend on the reference set). The raw model answer is retained for diagnosis rather than substituted for the answer users saw.

Judge: `gpt-5.4-mini-2026-03-17`, temperature `0.1`, reasoning `none`, maximum completion tokens `4096`. Similarity uses `text-embedding-3-small` for the answer/reference; it does not regenerate retrieval embeddings. Exact prompts, extracted statements, TP/FP/FN judgments, responses and usage are in the result.

Missing answers, references and approvals are explicit statuses. If either extracted statement list is empty, the runner retains the Ragas raw output but publishes no score (`unscorable_no_claims`), avoiding the installed implementation's misleading factuality of 1 in that case. The standard formula is not changed. Means cover scored cases only, with denominators reported.

## References

The pilot reports used the former path `evaluation/answer_correctness/references.json`. The same file is kept locally at `evaluation/response_quality/answer_correctness/references.json` because it contains verbatim complaint narratives. Its SHA-256 digest is `9e1e2d23178fd5e01bcf94c56b59a879183d04ddbf2c73dd0519a6f0cde644c8`.

The pilot approved four reference answers (`monthly_growth`, `chase_august_examples`, `cancelled_subscription`, `july_count_and_examples`). Six remained drafts (`july_count`, `fees_july_examples`, `prequalification_inquiry`, `exact_subissue_examples`, `chase_august_count_and_examples`, `outside_product_and_year`). These statuses apply to the pilot. The expanded evaluation used its own approved set of 22 references.

Independent source-data checks established July **8,105**, August **7,919**, Chase August **488**, and monthly change **−186 / −2.2948797%**. Twenty-four unique reference-source narratives were checked against CSV text/metadata and hashes. These expectations were not derived from generated answers.

Broad and combined references give illustrative examples. Other factually supported themes can be valid answers. Reference `review_guidance` supports human interpretation and is **not sent to the standard judge**. Thus a low score can reflect limited reference coverage, not an incorrect application answer. Focused questions still require their defining conditions and chronology; combined answers require both the requested statistic and useful narrative findings.

Cancellation and prequalification reference sources overlap evaluated retrieval results. Independent source verification does not remove that development-sample bias. References and raw scores are not changed to fit outputs.

## Historical four-answer pilot results

Source: `evaluation/results/answer-correctness-pilot.json`.

| Case | Raw score | Judge TP / FP / FN |
| --- | ---: | ---: |
| `monthly_growth` | 0.4119 | 2 / 4 / 4 |
| `chase_august_examples` | 0.8392 | 28 / 0 / 6 |
| `cancelled_subscription` | 0.6024 | 7 / 9 / 3 |
| `july_count_and_examples` | 0.4888 | 9 / 13 / 15 |
| **Mean (4/4 scored)** | **0.5856** | |

Usage: **20 HTTP attempts** (12 chat + 8 embedding); 13,486 judge input + 1,351 embedding input tokens, 5,890 output, zero cached tokens; estimated **$0.03664652**. Limits were 24 total / 6 per case. All succeeded with usage; no retries or guard stops. Combined with the separate Faithfulness pilot: 28 attempts and $0.06997277.

Review findings:

- **Monthly growth:** the metric detected the missing displayed percentage, a rendering failure in the evaluated version. That renderer issue is now fixed locally; this saved score was not recomputed. Some FP penalties also concern true information absent from the reference.
- **Chase:** supported alternative themes were inconsistently classified. Claim extraction changed a credit-limit reduction while traveling into account closure while traveling. Optional reference themes were penalized as missing. A high score does not certify every extracted statement.
- **Cancelled subscription:** the promotional-interest complaint is grounded but off-scenario. The judge partly detected that mismatch; it also accepted blurred chronology and penalized some reasonable caveats.
- **July combined:** the exact 8,105 count was accepted. Several valid themes were rejected because they were absent from the reference, alongside genuine payment-versus-fee wording and citation-support problems.

This trace review is diagnostic, not a replacement score. Review final-answer completeness, chronology and claim-to-citation support alongside the standard metric, especially for broad questions. The pilot does not establish general judge reliability.

## Original pilot runner and reproduction

The commands below operate on the original pilot input path; they do **not** reproduce the expanded 22-case set automatically. Expanded scoring used the isolated `run_evaluation.py` with the frozen bundle, unchanged `evaluation.answer_quality.run`, and hash verification. Keep that bundle for exact reproduction; the source tree does not include its raw narratives/traces. See the [evaluation index](../../README.md#current-local-artifacts). No new run is implied by publishing these results.

Original pilot offline readiness (no API calls), using the matching saved bundle:

```sh
.venv/bin/python -m evaluation.response_quality.answer_correctness.run
```

After separately approving references, data transmission and costs, an example bounded pilot command is:

```sh
.venv/bin/python -m evaluation.response_quality.answer_correctness.run --approved-live \
  --case monthly_growth --case chase_august_examples \
  --case cancelled_subscription --case july_count_and_examples \
  --max-requests 24 --max-per-case 6 \
  --output evaluation/results/answer-correctness-next.json
```

A normal case uses three judge and two embedding requests. The HTTP guard counts attempts, SDK retries are disabled, Instructor has one attempt, and errors stop the run. Existing output paths are rejected. Prices in reports are recorded estimates, not guaranteed spend caps.

The shared `answer_quality.py` validates dataset/question hashes and original execution reports before reusing final answers. It does not regenerate application answers, SQL, retrieval or Cohere results. Exact preparation needs `results/tool_calling.json` and its original reports at recorded paths. Preserve those source dependencies locally when using saved answers. See [Faithfulness](../faithfulness/README.md) for the logged-evidence boundary.

```sh
.venv/bin/python -m pytest tests/test_answer_quality_evaluation.py tests/test_evaluation_request_guard.py -q -p no:cacheprovider
```

Method reference: [Ragas Answer Correctness](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/answer_correctness/).

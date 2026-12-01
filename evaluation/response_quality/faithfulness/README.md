# Faithfulness / Groundedness

Latest completed development evaluation: **0.9775**, **12/12 scored** saved answers, frozen set `expanded-ragas-saved22-v1-2026-11-16` (2026-11-16). This evaluates the original saved final user-visible answers from Mini + Cohere, not newly generated answers from today's code. Later SQL/view and presentation fixes are not reflected. The four-answer pilot remains separately below; scores across these cohorts are not a controlled before/after comparison.

## Expanded saved-answer results

| Case | Score |
| --- | ---: |
| `dispute_examples` | 1.0000 |
| `fees_july_examples` | 1.0000 |
| `chase_august_examples` | 0.9231 |
| `citi_july_examples` | 0.8571 |
| `capital_one_september_examples` | 0.9500 |
| `exact_subissue_examples` | 1.0000 |
| `cancelled_subscription` | 1.0000 |
| `prequalification_inquiry` | 1.0000 |
| `july_count_and_examples` | 1.0000 |
| `chase_august_count_and_examples` | 1.0000 |
| `fees_august_count_and_examples` | 1.0000 |
| `year_trend_and_examples` | 1.0000 |
| **Mean (12/12)** | **0.9775** |


Coverage: eight RAG-only and four combined SQL + RAG answers. Nine SQL-only answers and one unsupported-scope answer were excluded by the approved scope, not failed. Means: RAG-only **0.9663**, combined **1.0000**. The focused subset is **1.0000 (2/2)**; broad/reference-sensitive subset **0.9730 (10/10)**. Subsets overlap categories.

Usage: **24 successful judge requests**, 71,610 input / 16,116 output tokens, no cached input, estimated **US$0.12622950**. No retries, missing usage or unscored eligible answers. The frozen run used the same metric, model settings and standard prompts described below.

The metric detected unsupported “most often” wording in Chase and the uncertain fraud/closure connection in Capital One. It missed off-scenario examples in both focused questions, accepted the Citi check-sender actor error, and missed July's payment-versus-fee heading implication. Citi's reduced score also includes debatable extraction of the “autopay or payment-channel” wording; source evidence supports payment-channel difficulties, but not necessarily autopay. A high score does not establish scenario relevance or per-citation semantic support.

## Method and evidence boundary

Ragas **0.4.3** `ragas.metrics.collections.Faithfulness` uses its standard prompts and formula: supported extracted claims / extracted claims. Inputs are the original question, displayed `final_answer` as `response`, and logged post-budget tool results as `retrieved_contexts`. `raw_model_answer` is retained for rendering diagnosis, not substituted for the displayed answer.

The shared `answer_quality.py` checks the dataset, question and original source-report hashes. Each tool result is serialized with the application's `json.dumps(result, ensure_ascii=False)`. This preserves SQL results, narrative excerpts, metadata, complaint IDs, completeness flags, offsets and error boundaries. It does not restore omitted narratives. This is the **logged tool-message evidence boundary**, not a complete HTTP-request capture or the whole system prompt.

Judge: `gpt-5.4-mini-2026-03-17`, temperature `0.1`, reasoning `none`, maximum completion tokens `4096`. This metric uses no embedding requests. Missing answers/evidence, execution failures and no extracted claims produce explicit statuses with no published score, not perfect scores. Means include only scored cases.

The original pilot runner's ten-case development sample is shared with [Answer Correctness](../answer_correctness/README.md). Nine have tool evidence; `outside_product_and_year` has none and is unscorable for Faithfulness. There is no authentic no-match RAG answer in this sample. Selector experiments do not fill that gap.

## Historical four-answer pilot results

Source: `evaluation/results/faithfulness-pilot.json`.

| Case | Raw score | Supported / extracted claims |
| --- | ---: | ---: |
| `monthly_growth` | 1.0000 | 6/6 |
| `chase_august_examples` | 1.0000 | 19/19 |
| `cancelled_subscription` | 0.7222 | 13/18 |
| `july_count_and_examples` | 1.0000 | 21/21 |
| **Mean (4/4 scored)** | **0.9306** | |

Usage: **8 HTTP attempts**, 22,145 input / 3,715 output tokens, zero cached input, estimated **$0.03332625**. Limits were 10 total / 3 per case. Every request succeeded with usage; no retries or guard stops. Exact claims, reasons, raw responses, evidence and provenance remain in the result.

## Interpretation

Faithfulness measures support in supplied evidence. It does not establish completeness, relevance to the question, correct SQL, real-world truth of allegations, or whether each attached citation supports its claim.

The pilot demonstrates these limits:

- The monthly answer's displayed figures were supported, yet the requested −2.29% calculation was missing. That rendering bug is fixed in current code; the saved score remains a measurement of its original input.
- A promotional-interest claim was supported by complaint `14901766` but did not satisfy the cancelled-subscription scenario. Off-topic content can still be faithful.
- The judge mistook a monthly payment increase in `14648003` for “fee increases.” The same source was attached to a credit-limit/closure claim it did not substantiate. Other supplied evidence supporting a theme does not validate every citation.
- The subscription source's first fee-bearing bill precedes the described online dispute; the judge accepted prose that blurred that sequence. Claim extraction also sometimes strengthened quantifiers or changed alternatives.

All 24 supplied narrative records passed metadata-scope checks. One July narrative was omitted by the application evidence budget and stayed omitted from judging; no observed failure was shown to depend on it.

Review questionable claims against the exact sources and keep raw scores separate from diagnostic judgments. Broad-reference limitations belong to Answer Correctness; citation membership alone never proves semantic support.

## Original pilot runner and reproduction

The commands below operate on the original pilot input path; they do **not** reproduce the expanded 22-case set automatically. Expanded scoring used the isolated `run_evaluation.py` with the frozen bundle, unchanged `evaluation.answer_quality.run`, and hash verification. Keep that bundle for exact reproduction; the source tree does not include its raw narratives/traces. See the [evaluation index](../../README.md#current-local-artifacts). No new run is implied by publishing these results.

Original pilot offline readiness (no API calls):

```sh
.venv/bin/python -m evaluation.response_quality.faithfulness.run
```

After separate data/API authorization, an example bounded pilot command is:

```sh
.venv/bin/python -m evaluation.response_quality.faithfulness.run --approved-live \
  --case monthly_growth --case chase_august_examples \
  --case cancelled_subscription --case july_count_and_examples \
  --max-requests 10 --max-per-case 3 \
  --output evaluation/results/faithfulness-next.json
```

A normal case uses two judge requests. SDK retries are disabled and Instructor gets one attempt; the HTTP guard counts attempts and stops on a limit or error. Existing outputs cannot be overwritten. Reports retain raw/final answers, exact prompts, claim decisions, usage and hashes. No retrieval, answer generation or Cohere call occurs.

Exact preparation requires the matching local `results/tool_calling.json` and original execution reports at their recorded paths for integrity checks. These generated files are Git-ignored; the README is the publishable summary.

```sh
.venv/bin/python -m pytest tests/test_answer_quality_evaluation.py tests/test_evaluation_request_guard.py -q -p no:cacheprovider
```

Method reference: [Ragas Faithfulness](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/).

# Final live stabilization evaluation

**Decision, December 1, 2026.** Proceed with SQL trend monitoring, anomaly detection and Power BI. The stabilization partially improved short, controlled answers. On archived complaint evidence, both focused questions still included ineligible examples, and six broad requests lost their narrative answers. Use the investigation feature for analyst inspection of source passages. Require a person to verify relevance, attribution and any proposed explanation before publishing it with an alert.

## Eight paired cases

Each version answered the same eight synthetic questions using the same evidence. I graded the displayed answers against the existing fixture rubrics and inspected the raw drafts when validation intervened. These are reviewer judgments by the assistant, without an additional model judge or independent human labels. A pass requires the requested content to reach the user.

| Measure | Eligible | Baseline pass / fail / uncertain | Candidate pass / fail / uncertain |
|---|---:|---:|---:|
| Complete answer meeting the fixture rubric | 8 | 4 / 4 / 0 | **7 / 1 / 0** |
| Focused scenario selection, including two no-match requests | 3 | 1 / 2 / 0 | 3 / 0 / 0 |
| Correctly communicated insufficient evidence on no-match requests | 2 | 0 / 2 / 0 | 2 / 0 / 0 |
| Support for all material claims where an affirmative answer was expected | 6 | 4 / 2 / 0 | 6 / 0 / 0 |
| Factual accuracy of those affirmative answers | 6 | 4 / 2 / 0 | 6 / 0 / 0 |
| Complete and accurate multi-example answers | 3 | 1 / 2 / 0 | 2 / 1 / 0 |

Dimensions overlap. A missing response component can fail completeness even when the statements displayed are correct. The two no-match cases are scored on abstention, with no requirement to cite a complaint that qualifies.

| Paired case | Baseline → candidate | Deciding observation |
|---|---|---|
| Replacement card at the old address | Pass → pass | Both selected only the complaint confirming the address change before delivery. |
| Temporary credit reversal | Fail → pass | The baseline draft understood the missing evidence, but the user saw a missing-citation error. The candidate displayed the scoped limitation. |
| Payment plan and late fee | Fail → pass | The same display improvement occurred when neither complaint met both conditions. |
| Card-delivery difficulties | Pass → pass | Both answers covered the delay and the wrong name using their respective sources. |
| Check sender | Pass → pass | Both correctly attributed mailing to the credit union’s bill-pay service and late posting to the issuer. |
| Reason for closure | Pass → pass | Both preserved the consumer’s uncertainty. |
| Promised and completed refunds | Fail → pass | The baseline added “the next day.” The source said “yesterday” and gave no time relative to the promise. The candidate preserved the timing and the two distinct outcomes. |
| Payments, fees and frequency | Fail → fail | The baseline ranked payment increases first despite one example of each change. The candidate quoted both accurately but omitted the answer to the frequency question. The examples cannot establish a population ranking. |

## Twenty-two historical questions with fresh candidate answers

The 22 candidate generations used the previously captured tool evidence. The earlier 22-answer evaluation supplies historical context. Only the eight synthetic cases had a new, paired baseline. Routing, query rewriting, retrieval, SQL execution and citation repair were outside the live comparison.

| Candidate measure | Eligible | Pass | Fail | Uncertain | No narrative displayed |
|---|---:|---:|---:|---:|---:|
| Exact focused scenario | 2 | 0 | 2 | 0 | 0 |
| Broad request delivered multiple relevant examples | 10 | 4 | 6 | 0 | 6 of the failures |
| Citation supports the claim **in the context of the question** | 12 | 3 | 2 | 1 | 6 unassessable |
| Narrative facts, actors and uncertainty, assessed independently of relevance | 12 | 5 | 0 | 1 | 6 unassessable |
| Requested figures from the frozen SQL results displayed correctly | 13 | 13 | 0 | 0 | — |
| Correctly communicated unavailable product and year | 1 | 1 | 0 | 0 | — |

The archived set includes no in-scope narrative no-match test. The product/year question tests a different limitation. Six withheld answers count as failures of usefulness and receive no factual or citation grade. The uncertain July paraphrase says the interest rate increased. Its source clearly describes lower credit limits and a high rate but is ambiguous about an actual rate increase.

**Focused cases.** For cancelled subscriptions, the candidate quoted the qualifying complaint (14382970) alongside an account transferred from a family member (14508522) and a fraud investigation (14654044). For prequalification, it quoted the unwanted-card case (14391826) alongside a consumer who deliberately applied and disputed the advertised terms (14948634). The actual words were traceable to each source. Presenting every passage as an example of the requested scenario was misleading. The historical focused result was also 0/2.

**Specific gains.** The Citi payment answer preserved who mailed the check. The Capital One closure answer avoided attributing closure to a prior fraud review. The July combined answer described a monthly payment increase without calling it a fee increase. The Chase combined answer displayed the verified 488 complaints and 274 eligible narratives, with four relevant customer accounts. These are observations about recurring questions, not a paired estimate of overall improvement.

**Broad-answer regression.** The archived answers supplied examples for all ten broad or combined questions. The candidate supplied examples for four. Six displayed a verification failure: disputed charges, July fees, August Chase difficulties, exact purchase-dispute sub-issue, August fees plus count, and full-year trend plus examples. Their raw drafts used excerpt mode, and each had at least one proposed passage that did not occur continuously in its cited complaint. Several stitched together fragments with ellipses. For the exact sub-issue question, four of five passages matched; the whole set was withheld. Where SQL evidence was available, the application could still show it. Missing examples should never be interpreted as zero complaints.

## Runtime and cost

| Generations | Input tokens, including cached | Cached input tokens | Output tokens | Median elapsed per request | Estimated cost |
|---|---:|---:|---:|---:|---:|
| Baseline, eight paired | 27,794 | 17,024 | 578 | 1.99 s | $0.01196 |
| Candidate, eight paired | 29,722 | 19,456 | 305 | 0.98 s | $0.01053 |
| Candidate, 22 historical | 125,388 | 53,504 | 5,753 | 2.23 s | $0.08381 |

Total estimated generation cost was **$0.10630** at the project's recorded model rates. Latency is approximate wall time from request timestamp to result-file write. Cache use and baseline-first ordering limit interpretation. All 38 requests completed normally. Including the two previously failed authentication attempts, the ledger ended at **40/40**. No embeddings, reranking, additional judges, or application changes were used. The earlier **845 passing software tests** are separate engineering evidence.

[Scenario definitions](scenarios.json) · [Comparison runner](compare.py) · [Historical evaluation](../../README.md) · [Local request ledger locations](../../README.md#current-local-artifacts)

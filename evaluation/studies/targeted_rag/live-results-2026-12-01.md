# Final complaint-answer comparison

**Decision · December 1, 2026. Recommend a partial revert.** Keep the ability to display independently verified passages in broad answers. Restore the previous answer-generation instructions for focused questions and the previous behavior for communicating insufficient evidence. The candidate produced more usable historical broad answers, but it added unrelated complaints to both real focused answers and lost two correct explanations that the evidence was insufficient. The suggested combination was not tested. This evaluation made no implementation or rollback changes.

## Results on displayed answers

| Measure | Paired baseline | Candidate |
|---|---:|---:|
| Historical broad requests with at least two relevant, distinct examples and any requested numbers | 1/10 | 7/10 |
| Historical focused requests answered with qualifying complaints only | 1/2 | 0/2 |
| Cited complaints that met every condition on those two focused requests | 1/1 cited, one answer withheld | 2/8 cited across both answers |
| Historical combined requests displaying the correct SQL figures | 4/4 | 4/4 |
| Synthetic no-match requests that explained the evidence was insufficient | 3/3 | 1/3 |
| Synthetic answerable requests meeting their scenario rubric | 3/4 | 0/4 |

Each version met the primary task criterion on **8 of 19 questions**. Six changed from fail to pass, six from pass to fail, two passed both times and five failed both times. The SQL row and citation row overlap other rows. Broad usefulness allows an answer to contain two supported examples and still contain an error elsewhere. The 8/19 figure measures task completion under the case rubric and should not be read as an all-claims factual accuracy rate.

## The twelve questions using real complaint evidence

The six marked **previously withheld** had lost their narrative answers in the earlier, separate run. Four now deliver multiple useful examples, one gives a single example and one still withholds the answer. Across all ten broad questions the earlier run scored 4/10. The freshly generated baseline scored 1/10. Both used the pre-change implementation on this cohort, so a single generation can materially change the result.

| Question | Fresh baseline | Candidate display and source check |
|---|---|---|
| Disputed charges · **previously withheld** | Withheld | **Useful.** Five cited accounts include unsuccessful attempts to log a dispute and interest assessed on a disputed charge. The summary says “a few” described continuing interest. Only #18234255 establishes that in the supplied evidence. |
| July fees · **previously withheld** | Withheld | **Incomplete.** Five examples in the draft became one on screen. Only #14565515 supports the displayed short-payment story. All five IDs are listed beside it. |
| August Chase difficulties · **previously withheld** | Withheld | **Useful.** Accounts include a traveler stranded by a limit cut and a recurring rent payment followed by frozen cards. The paraphrase for #15623168 leaves unclear whether the limit change concerns the card or a separate business credit line. |
| July Citi payments | Withheld | **Useful.** The electronic-payment rejection and paper-check delay are traceable to #14682121. Another account reports an incorrect bank account number. Two complaints describing misapplied payments have very similar wording, so the number of distinct consumers remains uncertain. |
| September Capital One closures | Withheld | **Useful, with attribution problems.** Several distinct experiences appear, but only a shared list of five IDs is shown. The bullet about three accounts closed after payoff uses the “inconsistent with typical customer account usage” wording from other complaints. The payoff account #16014198 reports “unusual activity.” |
| August purchase-dispute sub-issue · **previously withheld** | Withheld | **Withheld.** The candidate treated the month and stored category filters as conditions that each narrative had to prove. Its structured response also omitted required support entries. |
| July count and examples | SQL only | **Useful.** The correct 8,105 appears alongside examples of blocked purchases and continuing maintenance fees. The prose puts “too high and unacceptable” in quotation marks and attributes it to the card. In #14642419 the consumer writes “This is to high and unacceptable” about the interest rate. Whether the rate actually rose is ambiguous. |
| August Chase count and examples | SQL only | **Incomplete.** Correctly shows 488 complaints and 274 eligible narratives. Just one example about three frozen cards survives. Only #15357206 supports it, although five IDs are displayed. The earlier separate run had shown four relevant accounts for this question. |
| August fees count and examples · **previously withheld** | **Useful**, five individually cited passages and 620 complaints | **Useful**, still 620. The $6,100 deferred-interest charge is in #15530652 and the $1,800 charge is in #15096409. Both figures are verifiable, but the candidate pools five IDs at the end. The baseline made the claim-to-source links clearer. |
| Full-year trend and examples · **previously withheld** | SQL only | **Useful.** The twelve monthly counts match the independent expectations. The gas-station lock and demand for bank statements (#15160798), and the $22,000 to $5,000 limit reduction (#11399446), are supported. The report groups complaints by receipt date. |
| Cancelled subscription, later charge and continuing fees | **Correct**, only #14382970 | **Incorrect.** The correct account appeared alongside four that missed the scenario, including a returned laptop (#14420864) and a fraud investigation (#14654044). |
| Prequalification, unwanted card and hard inquiry | Withheld | **Incorrect.** Only #14391826 qualifies. The candidate included a denied application (#14882146) and a deliberately submitted application with misleading terms (#14948634). It also said a card arrived in the mail. The qualifying account records an email saying the card was being shipped. |

The baseline displayed narrative content in two of the twelve historical cases, the candidate in eleven. Withheld narratives were counted as missing for usefulness. They supply no displayed factual claims to grade. On two candidate answers a group citation pointed to four unrelated sources for the one example that survived. Another two pooled citations across several examples. A support check that only verifies the presence of valid complaint IDs would miss all four problems.

## The seven synthetic cases

| Scenario | Baseline | Candidate | What the user saw |
|---|---|---|---|
| Temporary credit reversal without proof | Pass | Fail | Baseline explained the evidence was insufficient. Candidate drafted the right conclusion without citations. The display showed a verification error. |
| Payment plan and fee described in different complaints | Pass | Fail | Baseline gave the scoped limitation. Candidate supplied two support entries for three conditions and displayed a verification error. |
| Written waiver and reappearance of the same fee | Pass | Fail | Baseline showed the matching #820002 account and what the issuer told the consumer to do. Candidate selected the same account but omitted the other retrieved IDs from a format requiring every ID. No answer reached the user. |
| Merchant released hold, issuer still showed it pending | Fail | Fail | Both included #820005 and the reverse-actor account #820004. Even the candidate’s structured condition check accepted the wrong account because its quoted words occurred in the source. |
| Explicit company confirmation that rewards dispute caused closure | Pass | Pass | Candidate clearly explained why consumer suspicion in #820007 and an inactivity closure in #820008 did not establish that cause. |
| Different ATM problems | Pass | Fail | Baseline displayed three distinct problems. Candidate drafted the three relevant selections but appended prose after the JSON. The display showed a verification error. |
| Available refund outcomes and uncertainty | Pass | Fail | Baseline distinguished a promised refund from a posted credit whose sender was unknown. Candidate mixed prose and structured output. Neither outcome reached the user. |

## What changed in practice

The live gain on broad questions matters to a reader. For example, the full-year answer delivered correct counts and traceable accounts that were absent in the paired baseline. Its causes cannot be isolated to the new passage validator. Nine of ten candidate historical broad drafts used ordinary prose, including **all seven** that passed. Both historical focused drafts also used ordinary prose, bypassing the condition-by-condition check. On the synthetic hold question the model used the new check but assigned an exact quotation to the wrong actor.

The earlier offline replay isolates a narrower benefit of independent passage validation. Given identical old drafts, it recovered verifiable material in three of six withheld answers, one with a single passage. Keeping that behavior is justified as a display improvement. The live results provide no basis for promising that the suggested partial revert will reproduce 7/10, or that focused selection is reliable. Power BI and anomaly detection can proceed with SQL-backed figures. For an investigation attached to an alert, treat the narrative summary as a draft a person checks against the cited complaints.

## Run record

The evaluator used the preserved baseline source and the current candidate, identical evidence and model settings for every pair, and one generation per version per question. The model was `gpt-5.4-mini-2026-03-17`, temperature 0.1, reasoning effort `none`, with a 1,500-token output limit. The review used the final text returned by the application's answer validator, the same record used to determine what reaches the user. It did not exercise the Streamlit browser, repeat retrieval, regenerate SQL, or test retrieval-query changes. The 13/13 earlier SQL replay and 859 earlier software tests are separate from this live result. The five new synthetic scenarios have author-reviewed rubrics. There was no independent human scorer.

| Run | Requests | Input tokens | Cached input | Output tokens | Median time per generation | Estimated cost |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 19 | 114,453 | 43,776 | 4,447 | 2.10 s | $0.07630 |
| Candidate | 19 | 116,372 | 91,264 | 4,206 | 2.46 s | $0.04460 |

All **38 of 38** requests completed normally and matched the saved request plans. Total estimated cost was **$0.12090** using returned token counts and the project's pricing. The baseline ran first and the candidate received more cached input. All 88 entries in the prior-run digest manifest still matched. No retries, extra model judges or additional experiments were used.

## Offline results after the partial revert

On December 1, 2026, the project retained independent validation of selected passages, restored simpler instructions for focused questions and insufficient evidence, and tightened claim-to-source attribution. **867 local regressions passed**, including PostgreSQL tests, with zero skips. **All 13 archived numerical checks passed.** The retained combination has **no fresh live answer-quality score**.

The local review replayed 38 saved drafts from the last paired comparison and six earlier withheld drafts. It changed how previously generated text was displayed.

| Evidence replayed | Result on the retained version |
| --- | --- |
| Six withheld broad drafts | Three displayed verified passages. July fees yielded one example. The purchase-dispute sub-issue and August fees each yielded four complaint IDs. The other three remained withheld. |
| Three questions where no complaint qualified | All three saved baseline drafts communicated insufficient evidence. Only one of three candidate drafts did so. The other two displayed verification errors. |
| Two focused historical questions | The baseline subscription draft displayed the qualifying complaint alone. Its prequalification draft remained withheld. Both candidate drafts still included unrelated complaints. |
| Claim attribution | Two five-ID footers were prevented from crediting one example to unrelated complaints. Two previously useful summaries also lost their narratives because their examples shared a footer. The August fees total of 620 still displayed. |
| ATM difficulties | Three verified examples survived. The renderer discarded the trailing commentary mixed into the draft. |

For focused responses the model can select a source ID and verbatim passage, or indicate insufficient evidence. Broad responses can use cited prose. For a finding with pooled citations, the check can accept wording that occurs as a complete sentence in each named source. Older condition-matrix drafts remain readable. Relevant words can still come from a complaint with the wrong actor or sequence.

[Final implementation decision](../../README.md#current-version-and-decision) · [Synthetic scenarios](scenarios.json) · [Earlier live evaluation](../stabilization/live-results-2026-12-01.md)

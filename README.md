# Financial Complaint Insights Assistant

A Streamlit app for analysts exploring U.S. credit-card complaints. Ask how complaint volume changed, read what consumers reported, or ask for both in one question. The prepared 2025 snapshot contains **89,978 complaints**, including **41,516 with narratives eligible for search**. [CFPB Consumer Complaint Database](https://www.consumerfinance.gov/data-research/consumer-complaints/)

**[View the demo recording (.mov)](docs/Financial-Complaint-Insights-Assistant-Demo.mov)** · **[Open Streamlit locally](http://127.0.0.1:8501)** after [starting the app](#run-locally).

![Streamlit home screen showing the 2025 dataset scope, three example analyses, and the question input](docs/streamlit-home.png)

## Demo walkthrough

1. **SQL trend** — “Did credit card complaints go up or down in August 2025 compared with July?”
2. **SQL + RAG follow-up** — “How many of those August complaints were about Chase? What did one customer say happened?”
3. **SQL + RAG with three sources** — “How many credit-card complaints were recorded in July 2025, and what difficulties did customers describe? Give three cited examples.”

## What you can ask

| Analyst question | How the assistant answers |
| --- | --- |
| How did monthly complaint volume change in 2025? | PostgreSQL returns the counts and month-to-month changes. Open **Analysis Details** to inspect the table and trend chart. |
| What difficulties did consumers report when disputing purchases? | The assistant searches complaint narratives and cites source IDs. Open a cited record to read the passage in context. |
| How many August complaints concerned Chase, and what did consumers describe? | The assistant combines SQL and narrative evidence when their scopes match. In the evaluated snapshot, SQL returned **488 complaints**, including **274 eligible narratives**. |

## How it works

Streamlit sends the question to a tool-calling LLM. For counts, rankings and trends, it can use predefined analytics or generate a read-only SQL query against approved PostgreSQL views. The app displays the figures returned by the database. Counts include complaints that lack a usable narrative.

For qualitative questions, the app filters by company, product, issue and date, searches Chroma, and can rerank the results with Cohere. It supplies up to five narratives per retrieval call. The answer links examples to complaint IDs. Analysis Details exposes the tool results, filters and delivered passages. [Setup and architecture](docs/setup.md)

## Evaluation results

| Evaluation area | Historical result |
| --- | --- |
| **Tool Calling** | 19/22 correct tool selections and 15/17 structured argument checks. |
| **SQL Accuracy** | 13/13 eligible numerical results matched independent expectations in the saved end-to-end review. The standalone generated-SQL benchmark is pending. |
| **RAG Retrieval** | Context precision averaged 0.8457 across 10 questions (LLM-based) and 0.7500 across four questions (ID-based), before Cohere reranking. |
| **Response Quality** | Answer Correctness averaged 0.6684 across 22 saved answers. Faithfulness / Groundedness averaged 0.9775 across 12 narrative-bearing answers. |

**915 local regression tests passed**, including PostgreSQL integration tests. In a manual July test, SQL returned 8,105 complaints and the app withheld all three proposed examples. With the new numbered sentences, an offline replay displayed three source passages using supplied selections. Live selection quality remains unmeasured for this change. [Manual and offline results](evaluation/README.md#current-version-and-decision)

## Limitations

- **Data coverage.** Reporting behavior affects complaint volume. The CFPB records reflect people who submitted complaints, and only some records include a published, usable narrative. The dataset lacks company customer and transaction totals, so raw counts cannot establish a per-customer or per-transaction complaint rate. [CFPB guidance on interpreting complaint volume](https://www.consumerfinance.gov/data-research/consumer-complaints/#about-the-database)
- **LLM and retrieval.** A complaint can mention a subscription dispute while missing the cancellation or subsequent fee the analyst asked about. Passage verification checks the selected wording against its named source. Interpreting the actor, sequence and outcome still requires judgment. Strict citation checks can also withhold useful examples. Retrieved examples alone cannot establish how common a theme is.
- **Intended use.** Use the assistant for exploratory analysis. A volume change can identify a period worth investigating. A reviewer should inspect the population, passages and alternative explanations before attributing a cause or using a finding in a regulatory or financial decision.

## Run locally

For a prepared database and index, activate the project's Python environment and launch Streamlit from the repository root.

```sh
source .venv/bin/activate
python -m streamlit run app.py
```

For a fresh checkout, the setup guide covers PostgreSQL roles, environment variables, CFPB imports, and indexing. Raw complaints, embeddings, credentials and generated evaluation traces stay local. [First-time setup](docs/setup.md#first-time-setup) · [Run the tests](evaluation/README.md#reproduce-the-offline-checks)

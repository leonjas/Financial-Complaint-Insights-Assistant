from typing import Any, Dict, List

import pandas as pd
import streamlit as st

from tool_calling import ComplaintToolAgent
from dataset import dataset_scope
from llm import cited_complaint_ids
from trend_view import complaint_trend_view, percent_text


APP_TITLE = "Financial Complaint Insights Assistant"
APP_SUBTITLE = "Explore financial complaints through natural-language questions."

DATASET_SOURCE = "CFPB Consumer Complaint Database"

EXAMPLE_QUESTIONS = [
    {
        "icon": "🧩",
        "label": "Explore Customer Difficulties",
        "description": "Identify issues described in complaint narratives.",
        "question": "What difficulties do consumers report when disputing credit card transactions?",
    },
    {
        "icon": "📈",
        "label": "Compare Complaint Volumes",
        "description": "Compare complaint counts across periods.",
        "question": "How did credit card complaint counts change by month across the available dataset?",
    },
    {
        "icon": "🔎",
        "label": "Analyze Purchase Disputes",
        "description": "Combine complaint statistics with customer evidence.",
        "question": "How many complaints involved problems with purchases shown on credit card statements, and what difficulties did consumers describe?",
    },
]


TOOL_LABELS = {
    "get_complaint_count": "SQL Query",
    "get_complaint_count_filtered": "SQL Query",
    "get_complaint_count_by_issue": "SQL Query",
    "list_issue_subissue_values": "SQL Lookup",
    "get_issue_distribution": "SQL Distribution",
    "get_complaint_trend": "SQL Trend",
    "retrieve_complaint_narratives": "RAG Retrieval",
}


def init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "agent" not in st.session_state:
        st.session_state.agent = None
    if "agent_init_error" not in st.session_state:
        st.session_state.agent_init_error = ""


def get_agent() -> ComplaintToolAgent:
    if st.session_state.agent is not None:
        return st.session_state.agent
    try:
        st.session_state.agent = ComplaintToolAgent()
        st.session_state.agent_init_error = ""
        return st.session_state.agent
    except Exception:
        st.session_state.agent_init_error = (
            "Unable to initialize the assistant. Please check your environment configuration, "
            "including OPENAI_API_KEY and local data files."
        )
        raise


def detect_mode(tool_calls: List[Dict[str, Any]]) -> str:
    names = [c.get("tool_name", "") for c in tool_calls]
    has_rag = "retrieve_complaint_narratives" in names
    has_sql = any(n.startswith("get_") or n in {"analyze_complaints", "list_issue_subissue_values", "query_complaints"} for n in names)
    if has_rag and has_sql:
        return "SQL + RAG"
    if has_sql:
        return "SQL"
    if has_rag:
        return "RAG"
    return "LLM only"


def extract_sql_tables(tool_calls: List[Dict[str, Any]]) -> List[pd.DataFrame]:
    tables: List[pd.DataFrame] = []
    for call in tool_calls:
        if call.get("tool_name") == "retrieve_complaint_narratives":
            continue
        result = call.get("result", {}) or {}
        rows = result.get("rows")
        if isinstance(rows, list) and rows:
            tables.append(pd.DataFrame(rows))
    return tables


def extract_rag_rows(tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for call in tool_calls:
        if call.get("tool_name") == "retrieve_complaint_narratives":
            result = call.get("result", {}) or {}
            rows = result.get("rows", []) or []
            for row in rows:
                out.append(row)
    return out


def extract_complaint_ids_from_text(text: str) -> List[str]:
    if not text:
        return []
    return sorted(cited_complaint_ids(text))


def render_dataset_scope() -> None:
    with st.sidebar.expander("Dataset Details", expanded=False):
        st.write(f"Source: {DATASET_SOURCE}")
        try:
            scope = dataset_scope()
        except Exception:
            st.info("Prepared data is unavailable. Run data_processing.py first.")
            return
        st.write("Products: " + ", ".join(scope["products"]))
        st.write(f"Date range: {scope['start_date']} to {scope['end_date']}")
        st.write(f"PostgreSQL population: {scope['total_records']:,} complaints")
        st.write(f"Eligible narratives: {scope['narrative_records']:,} (all selected for RAG; no sampling)")
        st.caption(
            "SQL statistics include complaints without narratives. RAG searches eligible narratives; "
            "retrieved examples are not prevalence estimates. The index must be synchronized after data changes."
        )


def render_quant_metrics(tool_calls: List[Dict[str, Any]]) -> None:
    count_rows = []
    for call in tool_calls:
        if call.get("tool_name") != "get_complaint_count":
            continue
        result = call.get("result", {}) or {}
        if "count" in result:
            count_rows.append(result)

    if len(count_rows) < 2:
        return

    st.markdown("SQL Count Snapshot")
    cols = st.columns(min(len(count_rows), 4))
    for i, row in enumerate(count_rows[:4]):
        start = str(row.get("effective_start_date", ""))[:7]
        end = str(row.get("effective_end_date", ""))[:7]
        if start == end and start:
            label = start
        else:
            label = f"{start} to {end}".strip()
        cols[i].metric(label=label, value=f"{int(row.get('count', 0)):,}")


def render_assistant_content(answer_text: str, result: Dict[str, Any]) -> None:
    calls = result.get('tool_calls', [])
    trend = complaint_trend_view(calls)
    # Recognize the previous deterministic answer in existing Streamlit sessions.
    # A validation fallback or qualified answer must be displayed in full.
    if (not trend or result.get('validation_errors') or
            (answer_text != trend.answer() and
             answer_text != ComplaintToolAgent._render_sql_results(calls, result.get('question', '')))):
        st.markdown(answer_text)
        return

    st.markdown(trend.summary)
    if len(trend.rows) == 2:
        first, last, change = st.columns(3)
        for col, label, row in zip((first, last), trend.labels, trend.rows):
            col.metric(label, f"{row['complaint_count']:,}")
        change.metric('Change', percent_text(trend.rows[1]['percentage_change']))
    else:
        st.markdown(trend.table())
    if trend.total_note:
        st.markdown(trend.total_note)
    if len(trend.rows) > 1:
        data = pd.DataFrame({trend.period: trend.labels, 'Complaints': [row['complaint_count'] for row in trend.rows]})
        st.vega_lite_chart(data, {
            'mark': {'type': 'line', 'point': len(data) <= 12},
            'encoding': {
                'x': {'field': trend.period, 'type': 'ordinal', 'sort': None},
                'y': {'field': 'Complaints', 'type': 'quantitative'},
                'tooltip': [{'field': trend.period}, {'field': 'Complaints', 'type': 'quantitative', 'format': ',d'}],
            },
        }, use_container_width=True)


def summarize_call(call: Dict[str, Any]) -> str:
    name = call.get("tool_name", "")
    args = call.get("arguments", {}) or {}
    result = call.get("result", {}) or {}

    if name == "retrieve_complaint_narratives":
        n = len(result.get("rows", []) or [])
        issue = (result.get("filters", {}) or {}).get("issue_exact")
        if issue:
            return f"{name}: retrieved {n} narrative evidence rows with exact Issue filter '{issue}'."
        return f"{name}: retrieved {n} narrative evidence rows."

    if result.get("status") == "category_definition_needed":
        return "No matching category labels; a count for this concept has not been established."

    if name == "analyze_complaints" and "matched_total" in result:
        suffix = " (limited results)" if result.get("truncated") else ""
        return f"Structured analysis: {result['matched_total']:,} matching complaints; {len(result.get('rows', []))} result rows{suffix}."

    if name == "query_complaints":
        if result.get("status") == "ok":
            return f"Validated SQL returned {len(result.get('rows', []))} rows."
        return result.get("explanation") or result.get("error") or "SQL analysis needs clarification."

    if "count" in result:
        count = result.get("count")
        product = result.get("product", args.get("product", ""))
        s = result.get("effective_start_date", args.get("start_date", ""))
        e = result.get("effective_end_date", args.get("end_date", ""))
        return f"{name}: {count:,} complaints for {product} ({s} to {e})."

    rows = result.get("rows")
    if isinstance(rows, list):
        return f"{name}: returned {len(rows)} rows."

    if "error" in result:
        return f"{name}: returned an error - {result.get('error')}"

    return f"{name}: completed."


def render_analysis_details(result: Dict[str, Any], answer_text: str = "") -> None:
    tool_calls = result.get("tool_calls", [])
    mode = detect_mode(tool_calls)

    with st.expander("Analysis Details", expanded=False):
        st.write(f"Response mode: {mode}")

        if len(tool_calls) == 1 and tool_calls[0].get('tool_name') == 'get_complaint_trend':
            call = tool_calls[0]
            st.code(call['tool_name'], language=None)
            st.markdown('**Arguments and filters**')
            st.json(call.get('arguments', {}))
            st.markdown('**SQL result and calculation definitions**')
            st.json(call.get('result', {}))
            return

        if not tool_calls:
            st.write("No tool calls were executed for this response.")
            return

        st.markdown("Execution Summary")
        for i, call in enumerate(tool_calls, start=1):
            tool_name = call.get("tool_name", "")
            result_payload = call.get("result", {}) or {}
            args = call.get("arguments", {}) or {}
            status = "Completed" if "error" not in result_payload and result_payload.get("status", "ok") == "ok" else "Needs review"
            label = TOOL_LABELS.get(tool_name, tool_name)

            with st.container(border=True):
                st.markdown(f"**{status} · {label}**")
                st.write(summarize_call(call))
                if tool_name == "query_complaints" and result_payload.get("sql"):
                    st.code(result_payload["sql"], language="sql")
                    st.caption(result_payload.get("definition", ""))
                    for assumption in result_payload.get("assumptions", []):
                        st.caption("Assumption: " + assumption)
                    if result_payload.get("truncated"):
                        st.caption("Results were limited; the displayed rows are not the complete result set.")
                active_filters = []
                for key in ["company", "product", "start_date", "end_date", "issue", "sub_issue", "issue_keyword", "frequency"]:
                    if args.get(key):
                        active_filters.append(f"{key}={args.get(key)}")
                if active_filters:
                    st.caption("Filters: " + " | ".join(active_filters))

        render_quant_metrics(tool_calls)

        sql_tables = extract_sql_tables(tool_calls)
        if sql_tables:
            st.markdown("Structured Results")
            for idx, df in enumerate(sql_tables, start=1):
                st.dataframe(df, use_container_width=True)
                if {"bucket", "complaint_count"}.issubset(df.columns):
                    chart_df = df[["bucket", "complaint_count"]].set_index("bucket")
                    st.line_chart(chart_df)

        rag_rows = extract_rag_rows(tool_calls)
        if rag_rows:
            st.markdown("Supporting Complaint Narratives")
            st.caption("Consumer statements are allegations and are not independently verified findings.")

            referenced_ids = extract_complaint_ids_from_text(answer_text)
            if referenced_ids:
                st.write("Referenced in response")
                st.caption(" ".join([f"#{cid}" for cid in referenced_ids]))

            for row in rag_rows:
                cid = row.get("complaint_id", "Unknown")
                score = row.get("similarity_score", "")
                title = f"Complaint #{cid} | Similarity {score}"
                with st.expander(title, expanded=False):
                    st.write(f"Company: {row.get('company', '')}")
                    st.write(f"Product: {row.get('product', '')}")
                    st.write(f"Issue: {row.get('issue', '')}")
                    st.write(f"Sub-issue: {row.get('sub_issue', '')}")
                    st.write(f"Date received: {row.get('date_received', '')}")
                    st.write("Complete narrative" if row.get('evidence_status') == 'complete_narrative' else "Truncated narrative prefix")
                    if row.get('truncation_note'):
                        st.caption(row['truncation_note'])
                    st.write(row.get("excerpt", ""))

        with st.expander("Technical Details", expanded=False):
            if rag_rows and result.get("raw_model_answer"):
                st.markdown("**Model draft before citation checks**")
                st.code(result["raw_model_answer"], language=None)
                repair = result.get("citation_repair") or {}
                if repair.get("answer"):
                    st.markdown("**Citation repair draft**")
                    st.text(f"Repair status: {repair.get('status', 'unknown')}")
                    st.code(repair["answer"], language=None)
                if result.get("validation_errors"):
                    st.write("Validation errors")
                    st.json(result["validation_errors"])
            for i, call in enumerate(tool_calls, start=1):
                st.markdown(f"Tool {i}: {call.get('tool_name', '')}")
                st.write("Arguments")
                st.json(call.get("arguments", {}))
                st.write("Result")
                st.json(call.get("result", {}))


def answer_question(question: str) -> None:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Analyzing question and running tools..."):
            try:
                agent = get_agent()
                result = agent.ask(question, history=st.session_state.messages[:-1])
                answer = result.get("final_answer") or "No answer was generated."
                render_assistant_content(answer, result)
                render_analysis_details(result, answer)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "result": result,
                    }
                )
            except Exception:
                err_msg = (
                    "The assistant encountered an error while processing your request. "
                    "Please check configuration or try a different question."
                )
                st.error(err_msg)
                st.caption("Technical detail (safe): tool execution failed.")
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": err_msg,
                        "error": True,
                    }
                )


def render_history() -> None:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg.get("role") == "assistant" and msg.get("result"):
                render_assistant_content(msg["content"], msg["result"])
            else:
                st.markdown(msg["content"])
            if msg.get("role") == "assistant" and msg.get("result"):
                render_analysis_details(msg["result"], msg.get("content", ""))


def render_feature_cards() -> str:
    st.markdown("### What would you like to explore?")
    cols = st.columns(3)
    clicked_question = ""

    for i, item in enumerate(EXAMPLE_QUESTIONS):
        with cols[i]:
            with st.container(border=True):
                st.markdown(f"**{item['icon']} {item['label']}**")
                st.caption(item["description"])
                if st.button("Run analysis", use_container_width=True, key=f"feature_q_{i}"):
                    clicked_question = item["question"]

    return clicked_question


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon="📊", layout="wide")
    init_state()

    st.title(APP_TITLE)
    st.caption(APP_SUBTITLE)
    render_dataset_scope()

    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F8FAFC;
        }
        h1, h2, h3 {
            color: #1F2937;
        }
        [data-testid="stChatMessage"] {
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.6rem 0.8rem;
            background: #FFFFFF;
            margin-bottom: 0.6rem;
        }
        div.stButton > button {
            min-height: 42px;
            white-space: normal;
            text-align: center;
            border-radius: 10px;
            border: 1px solid #E2E8F0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    clicked_question = render_feature_cards()

    if st.session_state.agent_init_error:
        st.error(st.session_state.agent_init_error)

    render_history()

    st.markdown("### Ask Your Question")
    st.caption("Ask a question about reported customer experiences or complaint statistics.")
    user_input = st.chat_input("Type your question here...")

    if clicked_question:
        answer_question(clicked_question)
    elif user_input:
        answer_question(user_input)


if __name__ == "__main__":
    main()

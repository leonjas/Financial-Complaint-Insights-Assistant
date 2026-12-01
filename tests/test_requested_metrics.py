"""Deterministic presentation checks; no model or provider calls."""
import copy

import pytest

from tool_calling import ComplaintToolAgent
from test_application_safeguards import agent


def narrative_calls(count=41516, total=89978):
    return [
        {'tool_name': 'get_complaint_count', 'result': {'count': total}},
        {'tool_name': 'query_complaints', 'result': {
            'status': 'ok', 'metrics': ['narrative_count'],
            'rows': [{'narrative_count': count}], 'truncated': False}},
    ]


def trend_call(change=-2.29):
    return {'tool_name': 'get_complaint_trend', 'result': {
        'total_count': 16024, 'frequency': 'month',
        'rows': [
            {'bucket': '2025-07', 'complaint_count': 8105, 'percentage_change': None},
            {'bucket': '2025-08', 'complaint_count': 7919, 'percentage_change': change}],
        'definition_note': 'Undefined for zero previous count or missing previous bucket.'}}


@pytest.mark.parametrize('question', [
    'How many 2025 credit-card complaints have eligible narratives?',
    'Give the number of complaints with usable narratives.',
    '有多少客訴有可用敘述？',
])
@pytest.mark.parametrize('count', [0, 37, 41516])
def test_requested_narrative_metric_precedes_population_without_dropping_it(question, count):
    calls = narrative_calls(count)
    before = copy.deepcopy(calls)
    answer, errors = agent()._validate_answer('A model invented 123 records.', calls, question)
    assert answer.startswith(f'Complaints with eligible narratives: **{count:,}**.')
    assert '**89,978**' in answer and 'narrative\\_count' in answer
    assert 'invented' not in answer and not errors and calls == before


@pytest.mark.parametrize('question', [
    'What was the percentage change in the total count from July to August?',
    'What was the monthly growth rate?', '七月至八月的成長率是多少？',
    'How many credit-card complaints were received in July and August 2025, and by what percentage did the count change?',
])
@pytest.mark.parametrize('first,last,value,display', [
    (8105, 7919, -2.29, 'decreased by **2.29%**'),
    (10, 10, 0, 'held steady'), (200, 251, 25.5, 'increased by **25.50%**'),
    (0, 4, None, 'Percentage change is undefined'),
])
def test_growth_summary_uses_returned_values(question, first, last, value, display):
    call = trend_call(value)
    result = call['result']
    result.update(product='Credit card', total_count=first + last)
    for row, count in zip(result['rows'], (first, last)):
        row['complaint_count'] = count
    answer, errors = agent()._validate_answer('Wrong model calculation: 888%.', [call], question)
    assert answer.startswith('Credit-card complaints ') and display in answer
    assert 'July 2025 to August 2025' in answer
    assert all(f'**{n:,}**' in answer for n in (first, last, first + last))
    assert 'definition_note' not in answer and 'NULL' not in answer
    assert '888%' not in answer and not errors


def test_monthly_sql_and_structured_narrative_paths_use_same_presentation():
    monthly = {'tool_name': 'query_complaints', 'result': {
        'metrics': ['monthly_growth_pct'], 'rows': [
            {'month': '2026-02-01', 'complaint_count': 3, 'previous_count': 4, 'growth_pct': -25}]}}
    answer = ComplaintToolAgent._render_sql_results([monthly], 'What is the percentage change?')
    assert answer.startswith('Complaint count percentage change (2026-02-01): **-25.00%**.')
    structured = {'tool_name': 'analyze_complaints', 'result': {
        'group_by': [], 'matched_total': 40, 'matched_narrative_total': 13,
        'rows': [{'complaint_count': 40, 'narrative_count': 13}]}}
    answer = ComplaintToolAgent._render_sql_results([structured], 'How many have eligible narratives?')
    assert answer.startswith('Complaints with eligible narratives: **13**.') and '**40**' in answer


def test_general_counts_and_narrative_examples_do_not_select_eligibility_headline():
    calls = narrative_calls()
    question = 'How many complaints arrived, and give examples from the narratives?'
    assert not ComplaintToolAgent._requested_sql_headline(calls, question)
    assert not ComplaintToolAgent._requested_sql_headline([trend_call()], 'Show monthly complaint counts.')


@pytest.mark.parametrize('question', [
    'How many complaints do not have eligible narratives?',
    'Count complaints without meaningful narratives.',
    '有多少客訴沒有可用敘述？',
])
def test_missing_narrative_questions_are_not_mislabeled_as_eligible(question):
    assert not ComplaintToolAgent._requested_sql_headline(narrative_calls(), question)


def test_ambiguous_grouped_truncated_and_untrusted_prose_never_choose_a_scalar():
    calls = narrative_calls()
    calls.append(narrative_calls(14)[1])
    question = 'How many complaints have eligible narratives?'
    assert not ComplaintToolAgent._requested_sql_headline(calls, question)
    grouped = narrative_calls()[1]
    grouped['result']['rows'][0]['company'] = 'Bank'
    assert not ComplaintToolAgent._requested_sql_headline([grouped], question)
    truncated = narrative_calls()[1]
    truncated['result']['truncated'] = True
    assert not ComplaintToolAgent._requested_sql_headline([truncated], question)
    untyped = narrative_calls()[1]
    untyped['result']['rows'] = [{'narrative_count': '**999**'}]
    assert not ComplaintToolAgent._requested_sql_headline([untyped], question)
    assert not ComplaintToolAgent._requested_sql_headline([trend_call(float('nan'))], 'What was the percentage change?')


def test_combined_answer_preserves_findings_and_requested_metric():
    from test_targeted_grounding import rag_call, SCOPE
    call = trend_call()
    call['result'].update(population_analysis=True, evidence_scope=SCOPE)
    raw = 'A consumer describes fees. #1111111'
    answer, errors = agent()._validate_answer(raw, [call, rag_call()], 'What was the percentage change and what difficulties occurred?')
    assert answer.startswith('Complaint count percentage change')
    assert raw in answer and not errors


def test_rag_only_answer_is_unchanged():
    from test_targeted_grounding import rag_call
    raw = 'A consumer describes fees. #1111111'
    assert agent()._validate_answer(raw, [rag_call()], 'What difficulties occurred?') == (raw, [])


def test_streamlit_trend_history_shows_summary_cards_chart_and_raw_details():
    from streamlit.testing.v1 import AppTest

    call = trend_call()
    call['arguments'] = {'product': 'Credit card', 'frequency': 'month'}
    call['result'].update(product='Credit card', effective_start_date='2025-07-01', effective_end_date='2025-08-31')
    legacy = ComplaintToolAgent._render_sql_results([call])
    app = AppTest.from_string('from app import render_history\nrender_history()')
    app.session_state.messages = [{'role': 'assistant', 'content': legacy, 'result': {'tool_calls': [call]}}]
    app.run()
    assert not app.exception
    assert 'decreased by **2.29%**' in app.markdown[0].value and '186 fewer' in app.markdown[0].value
    assert [(m.label, m.value) for m in app.metric] == [
        ('July 2025', '8,105'), ('August 2025', '7,919'), ('Change', '−2.29%')]
    assert len(app.get('arrow_vega_lite_chart')) == 1
    details = app.expander[0]
    assert details.label == 'Analysis Details' and not details.get('arrow_vega_lite_chart')
    assert 'percentage_change' in details.json[-1].value and 'definition_note' in details.json[-1].value


def test_combined_count_hides_full_share_and_exposes_the_original_draft_in_details():
    import json
    from streamlit.testing.v1 import AppTest
    from llm import PARTIAL_EVIDENCE

    scope = {'company': ['example bank']}
    row = dict(complaint_count=12, narrative_count=4, percent_of_matched_complaints=100.0)
    sql = dict(tool_name='analyze_complaints', result=dict(group_by=[], rows=[row],
               matched_total=12, matched_narrative_total=4, population_analysis=True, evidence_scope=scope))
    rag = dict(tool_name='retrieve_complaint_narratives', result=dict(evidence_scope=scope, rows=[
        dict(complaint_id='810101', excerpt='The issuer closed my account after the payment cleared.'),
        dict(complaint_id='810102', excerpt='The verification code failed when I tried to pay.')]))
    calls = [sql, rag]
    question = 'How many complaints were there? Give two cited examples.'
    draft = 'SOURCE_EXCERPTS\n' + json.dumps([dict(id='810101', anchor='after the payment cleared'),
                                              dict(id='810102', anchor='unsourced wording')])
    answer, errors = agent()._validate_answer(draft, calls, question)
    assert not errors and '**12**' in answer and '**4**' in answer and '100.0' not in answer
    assert '#810101' in answer and '#810102' not in answer and PARTIAL_EVIDENCE in answer
    app = AppTest.from_string('from app import render_history\nrender_history()')
    app.session_state.messages = [dict(role='assistant', content=answer, result=dict(
        raw_model_answer=draft, final_answer=answer, tool_calls=calls, question=question))]
    app.run()
    assert not app.exception and app.markdown[0].value == answer
    details = app.expander[0]
    assert details.dataframe[0].value.iloc[0]['percent_of_matched_complaints'] == 100
    assert any(code.value == draft for code in details.code)

    percent_answer, _ = agent()._validate_answer(draft, calls, 'Give the percentage and two examples.')
    assert '100.0' in percent_answer
    sql['result']['group_by'] = ['company']
    row['company'] = 'Example Bank'
    grouped_answer, _ = agent()._validate_answer(draft, calls, question)
    assert '100.0' in grouped_answer


def test_partial_months_retain_actual_date_range():
    call = trend_call()
    call['result'].update(effective_start_date='2025-07-15', effective_end_date='2025-08-10')
    answer, errors = agent()._validate_answer('', [call])
    assert not errors and 'July 15, 2025 through August 10, 2025' in answer and 'partial' in answer

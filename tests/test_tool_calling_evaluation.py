"""Deterministic evaluator tests, never a live application-quality evaluation."""
import asyncio
import copy
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from evaluation.schema import Case, Dataset, canonical_call, load_dataset
from evaluation.tool_calling_eval import (SelectionTrace, evaluate_case, execution_plan, main,
    score_case, select_cases, summarize, to_ragas_messages)
from test_application_safeguards import agent
from test_flexible_analytics import Message


@pytest.fixture(autouse=True)
def no_external_requests(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail('Deterministic evaluation tests must not make external requests.')
    monkeypatch.setattr('requests.sessions.Session.request', blocked)
    monkeypatch.setattr('httpx.Client.send', blocked)
    monkeypatch.setattr('httpx.AsyncClient.send', blocked)


def call(name='get_complaint_count', **args):
    if name == 'get_complaint_count' and not args:
        args = {'product': 'Credit card', 'start_date': '2025-07-01', 'end_date': '2025-07-31'}
    return {'name': name, 'arguments': args}


def case(calls=None, category='sql_only', **kwargs):
    return Case(id='test_case', question='How many complaints arrived in July 2025?', category=category,
        expected_tool_calls=[call()] if calls is None else calls,
        reference_rationale='Independent deterministic fixture; not an application score.', **kwargs)


def grade(ref, calls):
    return asyncio.run(score_case(ref, calls))


def test_shared_dataset_is_valid_and_future_fields_are_reserved():
    dataset = load_dataset()
    assert len(dataset.cases) == 26
    assert len(select_cases(dataset)) == 22
    assert {c.category for c in dataset.cases} == {'sql_only', 'rag_only', 'combined', 'clarification_unsupported'}
    assert all(hasattr(c, field) for c in dataset.cases for field in ('expected_sql_result','reference_context_ids','reference_answer'))
    assert all(c.reference_answer is None for c in dataset.cases)


@pytest.mark.parametrize('change', ['duplicate', 'unknown_tool', 'bad_argument', 'bad_date', 'unknown_category', 'unknown_field'])
def test_dataset_rejects_bad_references(change):
    data = load_dataset().model_dump()
    if change == 'duplicate': data['cases'][1]['id'] = data['cases'][0]['id']
    if change == 'unknown_tool': data['cases'][0]['expected_tool_calls'][0]['name'] = 'imagined_sql'
    if change == 'bad_argument': data['cases'][0]['expected_tool_calls'][0]['arguments'] = {'sql':'SELECT 1'}
    if change == 'bad_date': data['cases'][0]['accepted_alternatives'][0]['calls'][0]['arguments']['start_date'] = '2025-7-1'
    if change == 'unknown_category': data['cases'][0]['accepted_alternatives'][0]['calls'][0]['arguments']['product'] = 'Mortgage'
    if change == 'unknown_field': data['cases'][0]['invented_metric'] = 1
    with pytest.raises(ValidationError): Dataset.model_validate(data)


def test_messages_use_actual_names_and_arguments():
    messages = to_ragas_messages('Original user question', [call()])
    assert messages[0].content == 'Original user question'
    assert messages[1].tool_calls[0].name == 'get_complaint_count'
    assert messages[1].tool_calls[0].args == call()['arguments']
    assert len(to_ragas_messages('No-tool question', [])) == 1


def test_sql_only_and_rag_only_score_one():
    assert grade(case(), [call()])['passed']
    rag = call('retrieve_complaint_narratives', question='Describe complaints', company='CITIBANK, N.A.')
    assert grade(case([rag], category='rag_only'), [rag])['score'] == 1


@pytest.mark.parametrize('strict,passed', [(False,True),(True,False)])
def test_combined_independent_order_and_dependency_order(strict, passed):
    calls = [call(), call('retrieve_complaint_narratives',question='Describe complaints')]
    result = grade(case(calls,category='combined',order='strict' if strict else 'flexible'), list(reversed(calls)))
    assert result['passed'] is passed
    if strict: assert any(d['kind'] == 'wrong_order' for d in result['failure_details'])


def test_same_tool_repeated_calls_preserve_order_policy_and_multiplicity():
    first = call('query_complaints', question='Count July complaints')
    second = call('query_complaints', question='Count August complaints')
    assert grade(case([first,second],order='flexible'), [second,first])['passed']
    assert not grade(case([first,second],order='strict'), [second,first])['passed']
    assert not grade(case([first,second]), [first,first])['passed']


@pytest.mark.parametrize('actual,kind', [
    ([], 'missing_call'),
    ([call(),call()], 'unexpected_call'),
    ([call('query_complaints',question='Different computation')], 'wrong_tool_selection'),
])
def test_missing_extra_and_wrong_tools_are_diagnosed(actual, kind):
    result = grade(case(), actual)
    assert result['score'] == 0 and not result['passed']
    assert any(d['kind'] == kind for d in result['failure_details'])


def test_incorrect_dates_are_not_equivalent_arguments():
    actual = call()
    actual['arguments']['end_date'] = '2025-08-31'
    result = grade(case(), [actual])
    assert 0 < result['score'] < 1 and not result['passed']
    assert 'end_date' in result['failure_details'][0]['differences']


def test_unexpected_argument_does_not_silently_pass_ragas_reference_key_comparison():
    actual = call()
    actual['arguments']['company'] = 'An unintended company filter'
    result = grade(case(), [actual])
    assert result['score'] == 0 and not result['passed']
    assert result['failure_details'][0]['kind'] == 'invalid_tool_call'


def test_defaults_case_and_or_filter_order_are_normalized_but_not_group_order():
    first = call('analyze_complaints',start_date='2025-07-01',end_date='2025-07-31',
                 filters={'company':['Bank B','Bank A']},group_by=['company','issue'])
    second = copy.deepcopy(first)
    second['arguments'].update(order_by='count_desc',limit=20)
    second['arguments']['filters'] = {'company':[' bank a ','BANK B','Bank A']}
    assert grade(case([first]), [second])['passed']
    second['arguments']['group_by'].reverse()
    assert not grade(case([first]), [second])['passed']
    assert canonical_call(call('retrieve_complaint_narratives',question='A question')) == canonical_call(
        call('retrieve_complaint_narratives',question='A question',top_k=5,company='',product='',issue='',sub_issue='',start_date='',end_date=''))


def test_free_text_paraphrases_are_flagged_not_guessed_equivalent():
    ref = case([call('query_complaints',question='Count July credit-card complaints')])
    result = grade(ref,[call('query_complaints',question='How many credit-card complaints were in July?')])
    assert not result['passed'] and result['manual_review_required']
    assert grade(ref,[call('query_complaints',question=' COUNT   JULY CREDIT-CARD COMPLAINTS ')])['passed']


def test_independent_alternative_plan_can_match():
    ref = case(accepted_alternatives=[{'reason':'Approved equivalent route', 'calls':[call('query_complaints',question='Count July complaints')]}])
    result = grade(ref,[call('query_complaints',question='Count July complaints')])
    assert result['passed'] and result['matched_reference_plan'] == 1


@pytest.mark.parametrize('actual,score', [([],1),([call()],0)])
def test_no_tool_assertion_is_explicit(actual, score):
    result = grade(case([],category='clarification_unsupported'),actual)
    assert result['score'] == score
    assert result['scoring_method'] == 'deterministic_no_tool_assertion'


def test_capture_preserves_bad_json_and_multiple_selected_calls():
    trace = SelectionTrace()
    msg = Message('get_complaint_count', call()['arguments'])
    trace.observe(msg)
    msg.tool_calls[0].function.arguments = 'invalid json'
    trace.observe(msg)
    assert trace.calls[0]['arguments'] == call()['arguments']
    assert trace.calls[1]['capture_error'] == 'invalid_argument_json'
    assert not grade(case(),trace.calls)['passed']


def fixture_agent(messages):
    a = agent()
    sequence = iter(messages)
    def create(**kwargs):
        message = next(sequence)
        if isinstance(message, Exception): raise message
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)
    a.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    a.tool_registry = {'get_complaint_count': lambda **kwargs: {'count':3}}
    return a


def test_real_application_workflow_exposes_selections_without_changing_dispatch():
    a = fixture_agent([Message('get_complaint_count', call()['arguments']), Message(content='Three complaints.')])
    result = asyncio.run(evaluate_case(case(), a.ask))
    assert result['passed'] and result['actual_tool_calls'][0]['arguments'] == call()['arguments']
    assert result['final_answer'] == 'Three complaints.'


def test_late_request_failure_preserves_prior_selections_and_counts_as_zero():
    a = fixture_agent([Message('get_complaint_count', call()['arguments']), TimeoutError('fake timeout')])
    result = asyncio.run(evaluate_case(case(), a.ask))
    assert len(result['actual_tool_calls']) == 1 and result['ragas_score'] == 1
    assert result['score'] == 0 and not result['passed']
    assert result['execution_error']['exception_type'] == 'TimeoutError'
    assert summarize([result],1)['mean_tool_call_accuracy'] == 0


def test_first_request_failure_cannot_pass_a_no_tool_case():
    def fail(*args,**kwargs): raise RuntimeError('fake error')
    result = asyncio.run(evaluate_case(case([],category='clarification_unsupported'), fail))
    assert result['score'] == 0 and not result['passed']


def test_tool_execution_error_is_reported_separately():
    a = fixture_agent([Message('get_complaint_count', call()['arguments']),Message(content='Unavailable.')])
    a.tool_registry['get_complaint_count'] = lambda **kwargs: {'status':'error','error':'Test database unavailable'}
    result = asyncio.run(evaluate_case(case(),a.ask))
    assert result['ragas_score'] == 1 and result['score'] == 0
    assert summarize([result],1)['execution_errors'] == 1


def test_default_plan_has_no_scores_and_makes_no_live_requests(tmp_path, monkeypatch):
    monkeypatch.setenv('OPENAI_CHAT_MODEL','gpt-4o-mini')
    monkeypatch.setenv('OPENAI_SQL_MODEL','gpt-4o-mini')
    monkeypatch.setenv('OPENAI_EMBEDDING_MODEL','text-embedding-3-small')
    path = tmp_path/'plan.json'
    assert main(['--limit','2','--output',str(path)]) == 0
    report = json.loads(path.read_text())
    assert report['mode'] == 'plan_only' and report['case_count'] == 2
    assert report['judge_requests'] == 0 and 'score' not in report
    assert report['estimated_usd'] is not None


def test_live_requires_explicit_approval_before_any_app_request():
    with pytest.raises(SystemExit) as exc: main(['--live','--limit','1'])
    assert exc.value.code == 2


def test_manual_and_unknown_cases_cannot_be_silently_selected():
    dataset = load_dataset()
    with pytest.raises(ValueError): select_cases(dataset,['missing_comparison_periods'])
    with pytest.raises(ValueError): select_cases(dataset,['unknown'])
    assert len(select_cases(dataset,include_manual=True)) == 26


def test_unknown_model_cost_is_not_guessed(monkeypatch):
    dataset = load_dataset()
    monkeypatch.setenv('OPENAI_SQL_MODEL','unknown-model')
    assert execution_plan(dataset,select_cases(dataset,limit=1))['estimated_usd'] is None

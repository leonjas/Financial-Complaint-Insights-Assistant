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
    assert result['free_text_only_mismatch']
    assert grade(ref,[call('query_complaints',question=' COUNT   JULY CREDIT-CARD COMPLAINTS ')])['passed']


def test_paraphrase_with_wrong_filter_is_not_only_a_free_text_review():
    ref = call('retrieve_complaint_narratives',question='Describe July problems',
               start_date='2025-07-01',end_date='2025-07-31',company='CITIBANK, N.A.')
    actual = copy.deepcopy(ref)
    actual['arguments'].update(question='Summarize July problems',company='Wrong bank')
    result = grade(case([ref],category='rag_only'),[actual])
    assert result['manual_review_required'] and not result['free_text_only_mismatch']
    assert not result['passed']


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
    assert 'Verified complaint total: **3**.' in result['final_answer']
    assert result['raw_model_answer'] == 'Three complaints.'


def test_trace_preserves_raw_model_error_separately_from_displayed_statistics():
    a = fixture_agent([Message('get_complaint_count', call()['arguments']), Message(content='There were 9,378 complaints.')])
    result = asyncio.run(evaluate_case(case(), a.ask))
    assert result['raw_model_answer'] == 'There were 9,378 complaints.'
    assert 'Verified complaint total: **3**.' in result['final_answer']
    assert '9,378' not in result['final_answer'] and result['ragas_score'] == 1


def test_failed_turn_does_not_invent_a_raw_final_answer():
    a = fixture_agent([Message('get_complaint_count', call()['arguments']), TimeoutError('fixture')])
    result = asyncio.run(evaluate_case(case(), a.ask))
    assert result['raw_model_answer'] is None and result['final_answer'] is None
    assert result['actual_tool_calls'] and result['execution_error']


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


def growth_case_and_counts():
    reference = next(c for c in load_dataset().cases if c.id == 'monthly_growth')
    # Independent period/contract fixtures, not loaded from a model's live output.
    calls = [call('get_complaint_count', product='Credit card',
                  start_date='2025-07-01', end_date='2025-07-31'),
             call('get_complaint_count', product='Credit card',
                  start_date='2025-08-01', end_date='2025-08-31')]
    return reference, calls


def test_reviewed_growth_policy_accepts_both_routes_and_independent_count_order():
    reference, calls = growth_case_and_counts()
    assert load_dataset().dataset_id == 'credit-card-2025-shared-v3'
    assert grade(reference, [c.model_dump() for c in reference.expected_tool_calls])['passed']
    assert grade(reference, calls)['passed']
    assert grade(reference, list(reversed(calls)))['passed']


@pytest.mark.parametrize('change', ['missing', 'duplicate', 'extra', 'product', 'start_date', 'end_date'])
def test_reviewed_growth_policy_does_not_accept_incomplete_or_wrong_counts(change):
    reference, calls = growth_case_and_counts()
    if change == 'missing': calls.pop()
    elif change == 'duplicate': calls[1] = copy.deepcopy(calls[0])
    elif change == 'extra': calls.append(copy.deepcopy(calls[0]))
    else:
        calls[1]['arguments'][change] = {
            'product':'Mortgage', 'start_date':'2025-07-01', 'end_date':'2025-08-30'}[change]
    assert not grade(reference, calls)['passed']


def test_accepted_growth_calls_with_tool_failure_do_not_pass_execution_guard():
    reference, calls = growth_case_and_counts()
    message = Message(calls[0]['name'], calls[0]['arguments'])
    message.tool_calls.extend(Message(calls[1]['name'], calls[1]['arguments']).tool_calls)
    a = fixture_agent([message, Message(content='One count is unavailable.')])
    a.tool_registry['get_complaint_count'] = lambda **args: (
        {'count': 10} if args['start_date'] == '2025-07-01' else
        {'status':'error', 'error':'Fixture count unavailable'})
    result = asyncio.run(evaluate_case(reference, a.ask))
    assert result['ragas_score'] == 1
    assert result['selection_score_before_execution_error'] == 1
    assert not result['passed'] and result['score'] == 0
    assert result['tool_execution_errors']


@pytest.mark.parametrize('field,value', [
    ('company','CITIBANK, N.A.'), ('product','Mortgage'),
    ('start_date','2025-07-01'), ('end_date','2025-09-01'),
    ('issue','Fees or interest'), ('sub_issue','An unintended sub-issue'),
])
def test_paraphrase_adjudication_never_ignores_structured_scope(field, value):
    reference = next(c for c in load_dataset().cases if c.id == 'chase_august_examples')
    actual = reference.expected_tool_calls[0].model_dump()
    actual['arguments'].update(question='Describe consumer difficulties', **{field:value})
    result = grade(reference,[actual])
    assert not result['passed'] and not result['free_text_only_mismatch']
    assert any(field in d.get('differences', {}) for d in result['failure_details'])


def test_new_paraphrases_and_changed_intent_still_need_manual_review():
    reference = next(c for c in load_dataset().cases if c.id == 'chase_august_examples')
    assert not reference.accepted_alternatives  # No observed phrase added to gold labels.
    for question in ['Describe consumer difficulties', 'Which rewards do satisfied customers praise?']:
        actual = reference.expected_tool_calls[0].model_dump()
        actual['arguments']['question'] = question
        result = grade(reference,[actual])
        assert not result['passed'] and result['manual_review_required']
        assert result['free_text_only_mismatch']  # A review candidate, not automatic equivalence.


def test_reviewed_policy_keeps_real_dependent_case_strict():
    reference = next(c for c in load_dataset().cases if c.id == 'category_discovery_then_examples')
    calls = [c.model_dump() for c in reference.expected_tool_calls]
    assert reference.order == 'strict' and len(calls) > 1
    assert grade(reference,calls)['passed']
    result = grade(reference,list(reversed(calls)))
    assert not result['passed']
    assert any(d['kind'] == 'wrong_order' for d in result['failure_details'])


def reference_versions():
    from pathlib import Path
    base = Path(__file__).resolve().parents[1] / 'evaluation'
    return load_dataset(base / 'references/dataset-v2.json'), load_dataset()


def v3_added_plans():
    previous, current = reference_versions()
    old = {c.id: c for c in previous.cases}
    return [(c.id, alternative.calls) for c in current.cases
            for alternative in c.accepted_alternatives[len(old[c.id].accepted_alternatives):]]


def test_v3_preserves_prior_datasets_primary_references_and_review_exclusions():
    import hashlib
    from pathlib import Path
    base = Path(__file__).resolve().parents[1] / 'evaluation'
    manifest = json.loads((base / 'history/manifest-v2.json').read_text())
    for name, expected in manifest['sha256'].items():
        assert hashlib.sha256((base / name).read_bytes()).hexdigest() == expected
    assert hashlib.sha256((base / 'references/dataset-v1.json').read_bytes()).hexdigest() == '6f3e182235ca1958cda0542cd06375a3194f92e05df0d00e4702f30251fe485a'
    assert hashlib.sha256((base / 'references/dataset-v2.json').read_bytes()).hexdigest() == '00cc384a0654094d51641888cbb93198910ed19b7e5473c8eb533ee70ea5c8e1'
    assert load_dataset(base / 'references/dataset-v1.json').dataset_id.endswith('-v1')
    previous, current = reference_versions()
    assert current.scope == previous.scope
    assert current.verified_categories == previous.verified_categories
    assert [c.id for c in current.cases] == [c.id for c in previous.cases]
    for old, new in zip(previous.cases, current.cases):
        for field in ('question', 'category', 'expected_tool_calls', 'order', 'review_status',
                      'expected_sql_result', 'reference_context_ids', 'reference_answer', 'future_reference_notes'):
            assert getattr(old, field) == getattr(new, field)
        assert new.accepted_alternatives[:len(old.accepted_alternatives)] == old.accepted_alternatives
    assert len(v3_added_plans()) == 11
    assert {c.id for c in current.cases if c.review_status == 'manual_review'} == {
        'category_discovery_then_examples', 'missing_comparison_periods',
        'ambiguous_improvement', 'missing_customer_denominator'}
    assert len(select_cases(current)) == 22


@pytest.mark.parametrize('case_id,plan', v3_added_plans())
def test_v3_added_contract_plans_match_and_independent_calls_may_reverse(case_id, plan):
    from evaluation.schema import argument_errors
    reference = next(c for c in load_dataset().cases if c.id == case_id)
    calls = [c.model_dump() for c in plan]
    assert all(not argument_errors(c['name'], c['arguments']) for c in calls)
    assert grade(reference, calls)['passed']
    if len(calls) > 1:
        assert reference.order == 'flexible'
        assert grade(reference, list(reversed(calls)))['passed']


@pytest.mark.parametrize('case_id,plan', v3_added_plans())
@pytest.mark.parametrize('change', ['wrong_date', 'extra_call', 'missing_call'])
def test_v3_alternatives_do_not_relax_dates_or_call_multiplicity(case_id, plan, change):
    reference = next(c for c in load_dataset().cases if c.id == case_id)
    calls = [c.model_dump() for c in plan]
    if change == 'wrong_date':
        calls[0]['arguments']['end_date'] = '2025-12-30'
    elif change == 'extra_call':
        calls.append(copy.deepcopy(calls[0]))
    else:
        calls.pop()
    assert not grade(reference, calls)['passed']


@pytest.mark.parametrize('case_id,field,bad_value', [
    ('chase_august_count_and_examples', 'company', ['CITIBANK, N.A.']),
    ('chase_august_count_and_examples', 'company', None),
    ('chase_august_count_and_examples', 'product', ['Mortgage']),
    ('fees_august_count_and_examples', 'issue', ['Incorrect category']),
    ('fees_august_count_and_examples', 'issue', None),
    ('fees_august_count_and_examples', 'sub_issue', ['Unrequested category']),
])
def test_v3_combined_analytics_keeps_every_structured_filter(case_id, field, bad_value):
    reference = next(c for c in load_dataset().cases if c.id == case_id)
    plan = next(a for a in reference.accepted_alternatives if a.calls[0].name == 'analyze_complaints')
    calls = [c.model_dump() for c in plan.calls]
    filters = calls[0]['arguments']['filters']
    if bad_value is None:
        filters.pop(field)
    else:
        filters[field] = bad_value
    assert not grade(reference, calls)['passed']


@pytest.mark.parametrize('field,value', [('group_by', ['company']), ('order_by', 'count_desc'), ('limit', 11)])
def test_v3_month_series_does_not_relax_grouping_order_or_completeness(field, value):
    reference = next(c for c in load_dataset().cases if c.id == 'all_months')
    plan = next(a for a in reference.accepted_alternatives if a.calls[0].name == 'analyze_complaints')
    calls = [c.model_dump() for c in plan.calls]
    calls[0]['arguments'][field] = value
    assert not grade(reference, calls)['passed']


def test_v3_does_not_automatically_accept_depth_changes_or_snapshot_ranking():
    reference = next(c for c in load_dataset().cases if c.id == 'capital_one_september_examples')
    for depth in (1, 10):
        calls = [c.model_dump() for c in reference.expected_tool_calls]
        calls[0]['arguments']['top_k'] = depth
        assert not grade(reference, calls)['passed']
    ranking = next(c for c in load_dataset().cases if c.id == 'company_ranking')
    assert not ranking.accepted_alternatives
    actual = call('analyze_complaints', start_date='2025-01-01', end_date='2025-12-31',
                  group_by=['company'], filters={'product':['Credit card']}, order_by='count_desc', limit=5)
    assert not grade(ranking, [actual])['passed']


# Minimal selected-call regression fixtures from the preserved v2 run.
# These are known failures, never reference alternatives; no narratives or API outputs.
KNOWN_V2_ROUTING_PROBLEM_TRACES = {'narrative_coverage': [{'name': 'get_complaint_count_filtered',
                         'arguments': {'product': 'Credit card',
                                       'start_date': '2025-01-01',
                                       'end_date': '2025-12-31',
                                       'issue_keyword': 'narrative'}}],
 'company_august_count': [{'name': 'get_complaint_count',
                           'arguments': {'product': 'Credit card',
                                         'start_date': '2025-08-01',
                                         'end_date': '2025-08-31'}},
                          {'name': 'query_complaints',
                           'arguments': {'question': 'How many credit card complaints about '
                                                     'JPMORGAN CHASE & CO. arrived in August '
                                                     '2025?'}}],
 'citi_july_examples': [{'name': 'retrieve_complaint_narratives',
                         'arguments': {'question': 'payment difficulties',
                                       'top_k': 10,
                                       'company': 'CITIBANK, N.A.',
                                       'product': 'Credit card',
                                       'start_date': '2025-07-01',
                                       'end_date': '2025-07-31'}},
                        {'name': 'query_complaints',
                         'arguments': {'question': 'What are the payment difficulties reported in '
                                                   'July 2025 credit card complaints about '
                                                   'CITIBANK, N.A.?'}}],
 'cancelled_subscription': [{'name': 'retrieve_complaint_narratives',
                             'arguments': {'question': 'Best Buy subscription cancelled but still '
                                                       'charged and fees continue during dispute',
                                           'top_k': 10,
                                           'company': 'CITIBANK, N.A.',
                                           'product': 'Credit card',
                                           'start_date': '2025-07-01',
                                           'end_date': '2025-07-31'}},
                            {'name': 'query_complaints',
                             'arguments': {'question': 'Count of complaints regarding Best Buy '
                                                       'subscription cancelled but still charged '
                                                       'and fees continue during dispute for '
                                                       'CITIBANK, N.A. credit card in July 2025'}}],
 'prequalification_inquiry': [{'name': 'retrieve_complaint_narratives',
                               'arguments': {'question': 'problems consumers describe when '
                                                         'prequalification leads to an unwanted '
                                                         'card and hard credit inquiry',
                                             'company': 'JPMORGAN CHASE & CO.',
                                             'product': 'Credit card',
                                             'start_date': '2025-07-01',
                                             'end_date': '2025-07-31'}},
                              {'name': 'get_complaint_count_filtered',
                               'arguments': {'product': 'Credit card',
                                             'start_date': '2025-07-01',
                                             'end_date': '2025-07-31',
                                             'issue_keyword': 'prequalification'}}],
 'chase_august_count_and_examples': [{'name': 'get_complaint_count',
                                      'arguments': {'product': 'Credit card',
                                                    'start_date': '2025-08-01',
                                                    'end_date': '2025-08-31'}},
                                     {'name': 'retrieve_complaint_narratives',
                                      'arguments': {'question': 'difficulties consumers describe',
                                                    'company': 'JPMORGAN CHASE & CO.',
                                                    'product': 'Credit card',
                                                    'start_date': '2025-08-01',
                                                    'end_date': '2025-08-31'}}]}


@pytest.mark.parametrize('case_id,actual', list(KNOWN_V2_ROUTING_PROBLEM_TRACES.items()))
def test_v3_does_not_accept_six_observed_problem_traces(case_id, actual):
    reference = next(c for c in load_dataset().cases if c.id == case_id)
    result = grade(reference, copy.deepcopy(actual))
    assert not result['passed']
    assert result['failure_details']
    assert not result['free_text_only_mismatch']

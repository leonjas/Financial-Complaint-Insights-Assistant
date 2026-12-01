"""Offline regressions for the two narrowly scoped tool-use metrics."""
import copy
import hashlib
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from evaluation.schema import Case, Dataset, DEFAULT_DATASET, load_dataset
from evaluation.tool_calling.run import (SelectionTrace, evaluate_case, execution_plan, main,
    score_case, select_cases, summarize)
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


def reference(case_id):
    return next(c for c in load_dataset().cases if c.id == case_id)


def assert_pass(result):
    assert result['tool_selection']['status'] == 'pass'
    assert result['structured_arguments']['status'] == 'pass'


def test_shared_reference_snapshot_and_exclusions_remain_unchanged():
    dataset = load_dataset()
    assert hashlib.sha256(DEFAULT_DATASET.read_bytes()).hexdigest() == '125cffe20471f1a948c934bb930abbd8011c205e404298d0c2f61feede005620'
    assert len(dataset.cases) == 26 and len(select_cases(dataset)) == 22
    assert {c.id for c in dataset.cases if c.review_status == 'manual_review'} == {
        'category_discovery_then_examples','missing_comparison_periods',
        'ambiguous_improvement','missing_customer_denominator'}
    assert all(c.reference_answer is None for c in dataset.cases)


@pytest.mark.parametrize('change', ['duplicate', 'unknown_tool', 'bad_argument', 'bad_date', 'unknown_category', 'unknown_field'])
def test_invalid_references_are_rejected(change):
    data = load_dataset().model_dump()
    if change == 'duplicate': data['cases'][1]['id'] = data['cases'][0]['id']
    if change == 'unknown_tool': data['cases'][0]['expected_tool_calls'][0]['name'] = 'imagined_sql'
    if change == 'bad_argument': data['cases'][0]['expected_tool_calls'][0]['arguments'] = {'sql':'SELECT 1'}
    if change == 'bad_date': data['cases'][0]['accepted_alternatives'][0]['calls'][0]['arguments']['start_date'] = '2025-7-1'
    if change == 'unknown_category': data['cases'][0]['accepted_alternatives'][0]['calls'][0]['arguments']['product'] = 'Mortgage'
    if change == 'unknown_field': data['cases'][0]['invented_metric'] = 1
    with pytest.raises(ValidationError): Dataset.model_validate(data)


def approved_plans():
    return [(c.id, plan) for c in select_cases(load_dataset()) for plan in
            [c.expected_tool_calls] + [a.calls for a in c.accepted_alternatives] if plan]


@pytest.mark.parametrize('case_id,plan', approved_plans())
def test_current_primary_and_alternative_plans_pass(case_id, plan):
    ref = reference(case_id)
    calls = [c.model_dump() for c in plan]
    assert_pass(score_case(ref, calls))
    if ref.order == 'flexible':
        assert_pass(score_case(ref, list(reversed(calls))))


@pytest.mark.parametrize('case_id,plan', approved_plans())
@pytest.mark.parametrize('change', ['missing', 'extra'])
def test_required_call_multiplicity_is_enforced(case_id, plan, change):
    calls = [c.model_dump() for c in plan]
    if change == 'missing': calls.pop()
    else: calls.append(copy.deepcopy(calls[0]))
    result = score_case(reference(case_id), calls)
    assert result['tool_selection']['status'] == 'fail'
    assert result['structured_arguments']['status'] == 'not_assessed'


@pytest.mark.parametrize('field,value', [
    ('company','CITIBANK, N.A.'), ('product','Mortgage'),
    ('start_date','2025-07-01'), ('end_date','2025-09-01'),
    ('issue','Fees or interest'), ('sub_issue','Unrequested sub-issue')])
def test_wrong_filters_fail_arguments_without_changing_tool_selection(field,value):
    ref=reference('chase_august_examples')
    got=ref.expected_tool_calls[0].model_dump()
    got['arguments'].update(question='Different wording', **{field:value})
    result=score_case(ref,[got])
    assert result['tool_selection']['score'] == 1
    assert result['structured_arguments']['score'] == 0
    assert field in result['structured_arguments']['failures'][0]['differences']
    assert result['free_text_argument_correctness']['status'] == 'not_assessed'


@pytest.mark.parametrize('field,value', [('group_by',['company']), ('order_by','count_desc'), ('limit',11),
                                       ('filters',{'product':['Mortgage']})])
def test_analytics_grouping_order_limit_and_nested_filters_remain_strict(field,value):
    ref=reference('all_months')
    plan=next(a for a in ref.accepted_alternatives if a.calls[0].name=='analyze_complaints')
    calls=[c.model_dump() for c in plan.calls]
    calls[0]['arguments'][field]=value
    result=score_case(ref,calls)
    assert result['tool_selection']['score']==1
    assert result['structured_arguments']['score']==0


def test_normalization_preserves_filter_set_equivalence_but_not_group_order():
    ref=call('analyze_complaints',start_date='2025-07-01',end_date='2025-07-31',
             filters={'company':['Bank A','Bank B']},group_by=['company','issue'])
    got=copy.deepcopy(ref)
    got['arguments'].update(filters={'company':[' bank b ','BANK A','Bank A']},limit=20,order_by='count_desc')
    assert_pass(score_case(case([ref]),[got]))
    got['arguments']['group_by'].reverse()
    assert score_case(case([ref]),[got])['structured_arguments']['score']==0


@pytest.mark.parametrize('question', ['Summarize the reported difficulties.', 'Praise the rewards instead of discussing problems.'])
def test_free_text_meaning_is_deferred_even_when_it_is_wrong(question):
    ref=reference('chase_august_examples')
    got=ref.expected_tool_calls[0].model_dump()
    got['arguments']['question']=question
    result=score_case(ref,[got])
    assert_pass(result)
    assert result['free_text_argument_correctness']=={'status':'not_assessed','call_indices':[0]}
    assert 'question' not in result['structured_arguments']['checked_arguments'][0]['fields']


def test_sql_question_only_pass_reports_schema_only_not_verified_population():
    ref=case([call('query_complaints',question='Count July credit-card complaints')])
    result=score_case(ref,[call('query_complaints',question='Count mortgages in 2024 instead')])
    assert_pass(result)
    assert result['structured_arguments']['coverage']=='schema_only'
    assert result['free_text_argument_correctness']['status']=='not_assessed'


@pytest.mark.parametrize('depth',[1,3,5])
def test_unspecified_retrieval_depth_accepts_the_schema_range(depth):
    ref=call('retrieve_complaint_narratives',question='Describe disputes')
    got=copy.deepcopy(ref);got['arguments']['top_k']=depth
    assert_pass(score_case(case([ref],category='rag_only'),[got]))
    ref['arguments']['top_k']=5
    result=score_case(case([ref],category='rag_only'),[got])
    assert result['structured_arguments']['score']==int(depth==5)


@pytest.mark.parametrize('change', [{'top_k':0},{'top_k':6},{'top_k':8},{'top_k':10},{'top_k':11},{'top_k':'5'},{'top_k':True},
                                   {'question':' '},{'question':'x'*4001},{'question':None},{'unknown':1}])
def test_schema_errors_fail_arguments_but_not_matching_tool_names(change):
    ref=call('retrieve_complaint_narratives',question='Describe disputes')
    got=copy.deepcopy(ref);got['arguments'].update(change)
    result=score_case(case([ref],category='rag_only'),[got])
    assert result['tool_selection']['score']==1
    assert result['structured_arguments']['score']==0
    assert not result['structured_arguments']['schema_valid']


def test_missing_free_text_argument_is_not_excused_by_deferred_meaning():
    ref=case([call('query_complaints',question='Count complaints')])
    result=score_case(ref,[call('query_complaints')])
    assert result['tool_selection']['score']==1
    assert result['structured_arguments']['score']==0


def test_strict_and_flexible_order_and_repeated_tools():
    first,second=call(),call(start_date='2025-08-01',end_date='2025-08-31',product='Credit card')
    assert_pass(score_case(case([first,second]),[second,first]))
    # Names cannot distinguish repeated calls; their structured positions can.
    strict=score_case(case([first,second],order='strict'),[second,first])
    assert strict['tool_selection']['score']==1 and strict['structured_arguments']['score']==0
    duplicate=score_case(case([first,second]),[first,first])
    assert duplicate['structured_arguments']['score']==0
    ref=reference('category_discovery_then_examples')
    calls=[c.model_dump() for c in ref.expected_tool_calls]
    assert_pass(score_case(ref,calls))
    assert score_case(ref,list(reversed(calls)))['tool_selection']['score']==0


def test_flexible_matching_handles_explicit_and_unspecified_depth_together():
    flexible=call('retrieve_complaint_narratives',question='Describe disputes')
    explicit=copy.deepcopy(flexible);explicit['arguments']['top_k']=5
    other=copy.deepcopy(flexible);other['arguments']['top_k']=3
    assert_pass(score_case(case([flexible,explicit],category='rag_only'),[explicit,other]))
    assert score_case(case([explicit,explicit],category='rag_only'),[explicit,other])['structured_arguments']['score']==0


def test_alternative_plans_cannot_be_mixed_field_by_field():
    # Use real RAG contracts: each alternative supplies a distinct population.
    a=call('retrieve_complaint_narratives',question='Problems',company='Bank A',start_date='2025-07-01')
    b=call('retrieve_complaint_narratives',question='Problems',company='Bank B',start_date='2025-08-01')
    ref=case([a],category='rag_only',accepted_alternatives=[{'reason':'Synthetic approved alternative','calls':[b]}])
    got=copy.deepcopy(a);got['arguments']['start_date']='2025-08-01'
    assert score_case(ref,[got])['structured_arguments']['score']==0
    assert_pass(score_case(ref,[b]))


def test_no_tool_and_unavailable_results_have_honest_denominators():
    ref=case([],category='clarification_unsupported')
    correct=score_case(ref,[])
    missing=score_case(ref,[],observed=False)
    assert correct['tool_selection']['score']==1
    assert correct['structured_arguments']['status']=='not_applicable'
    assert missing['tool_selection']['score'] is None
    assert missing['structured_arguments']['status']=='unavailable'
    summary=summarize([correct,missing],2)
    assert summary['tool_selection']['evaluated']==1 and summary['tool_selection']['accuracy']==1
    assert summary['structured_arguments']['evaluated']==0 and summary['structured_arguments']['accuracy'] is None


def fixture_agent(messages):
    a=agent();sequence=iter(messages)
    def create(**kwargs):
        message=next(sequence)
        if isinstance(message,Exception): raise message
        return SimpleNamespace(choices=[SimpleNamespace(message=message)],usage=None)
    a.client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    a.tool_registry={'get_complaint_count':lambda **kwargs:{'count':3}}
    return a


def test_invalid_json_is_captured_before_tool_dispatch():
    message=Message('get_complaint_count',{})
    message.tool_calls[0].function.arguments='not JSON'
    trace=SelectionTrace();trace.observe(message)
    result=score_case(case(),trace.calls)
    assert result['tool_selection']['score']==1 and result['structured_arguments']['score']==0
    assert trace.calls[0]['capture_error']=='invalid_argument_json'


@pytest.mark.parametrize('failure',['late_api','tool'])
def test_execution_failure_does_not_change_observed_selection_scores(failure):
    a=fixture_agent([Message('get_complaint_count',call()['arguments']),
                     TimeoutError('fixture') if failure=='late_api' else Message(content='Unavailable')])
    if failure=='tool':
        a.tool_registry['get_complaint_count']=lambda **kw:{'status':'error','error':'Fixture unavailable'}
    result=evaluate_case(case(),a.ask)
    assert_pass(result)
    assert result['trace']['execution_error'] or result['trace']['executed_tool_calls'][0]['result']['status']=='error'
    assert 'execution_errors' not in summarize([result],1)


def test_answer_text_is_saved_but_does_not_enter_either_score():
    a=fixture_agent([Message('get_complaint_count',call()['arguments']),Message(content='9,378 complaints.')])
    result=evaluate_case(case(),a.ask)
    assert_pass(result)
    assert result['trace']['raw_model_answer']=='9,378 complaints.'
    assert result['trace']['final_answer'] is not None
    assert 'answer_correctness' not in result


def test_first_request_failure_is_unavailable_not_a_no_tool_pass():
    def fail(*args,**kwargs): raise RuntimeError('fixture secret must not be logged')
    result=evaluate_case(case([],category='clarification_unsupported'),fail)
    assert result['tool_selection']['status']=='unavailable'
    assert result['trace']['execution_error']=={'exception_type':'RuntimeError'}


# Previously observed negative traces remain small evaluator regression fixtures.
KNOWN_ROUTING_PROBLEM_TRACES = {'narrative_coverage': [{'name': 'get_complaint_count_filtered',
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


@pytest.mark.parametrize('case_id,actual', list(KNOWN_ROUTING_PROBLEM_TRACES.items()))
def test_known_unnecessary_or_unsupported_tool_plans_still_fail(case_id,actual):
    assert score_case(reference(case_id),actual)['tool_selection']['score']==0


def saved_report(tmp_path,case_id='july_count'):
    ref=reference(case_id)
    payload={'mode':'live_application','ragas_version':'0.4.3',
        'dataset_sha256':hashlib.sha256(DEFAULT_DATASET.read_bytes()).hexdigest(),
        'cases':[{'id':ref.id,'question':ref.question,
            'actual_tool_calls':[c.model_dump() for c in ref.expected_tool_calls],
            'executed_tool_calls':[{'tool_name':'fixture','result':{'evidence':'Synthetic narrative'}}],
            'raw_model_answer':'Original answer','final_answer':'Rendered answer',
            'ragas_score':0.25,'score':0,'passed':False,
            'execution_error':{'exception_type':'TimeoutError'},'tool_execution_errors':[],
            'api_usage':{'outbound_requests':2}}]}
    path=tmp_path/(case_id+'.json');path.write_text(json.dumps(payload));return path


def test_replay_preserves_full_traces_and_legacy_scores_without_using_them(tmp_path,monkeypatch):
    monkeypatch.setattr('tool_calling.ComplaintToolAgent.ask',lambda *a,**k:pytest.fail('Replay must not call the agent'))
    source=saved_report(tmp_path);before=source.read_bytes();output=tmp_path/'replay.json'
    assert main(['--replay',str(source),'--case','july_count','--output',str(output)])==0
    report=json.loads(output.read_text());item=report['cases'][0]
    assert_pass(item)
    assert report['new_api_requests']==0
    assert item['historical_scores']=={'ragas_score':0.25,'score':0,'passed':False}
    assert item['trace']['executed_tool_calls']==json.loads(before)['cases'][0]['executed_tool_calls']
    assert item['trace']['raw_model_answer']=='Original answer' and item['trace']['final_answer']=='Rendered answer'
    assert item['trace']['api_usage']=={'outbound_requests':2}
    assert source.read_bytes()==before
    assert 'raw_ragas_mean' not in report['summary'] and 'execution_errors' not in report['summary']
    second=tmp_path/'replayed-again.json'
    assert main(['--replay',str(output),'--case','july_count','--output',str(second)])==0
    again=json.loads(second.read_text())['cases'][0]
    assert again['trace']==item['trace'] and again['historical_scores']==item['historical_scores']
    assert again['tool_selection']==item['tool_selection']


@pytest.mark.parametrize('problem',['hash','duplicate','missing','question','unknown_id','trace_missing',
                                    'trace_invalid','live','approval','manual','existing_output'])
def test_replay_rejects_invalid_inputs_and_overwrites(tmp_path,problem):
    source=saved_report(tmp_path);payload=json.loads(source.read_text());output=tmp_path/'out.json'
    args=['--replay',str(source),'--case','july_count','--output',str(output)]
    if problem=='hash': payload['dataset_sha256']='wrong'
    elif problem=='duplicate': args+=['--replay',str(source)]
    elif problem=='missing': args+=['--case','august_count']
    elif problem=='question': payload['cases'][0]['question']='Different task'
    elif problem=='unknown_id': payload['cases'][0]['id']='unknown'
    elif problem=='trace_missing': del payload['cases'][0]['actual_tool_calls']
    elif problem=='trace_invalid': payload['cases'][0]['actual_tool_calls']=[None]
    elif problem=='live': args+=['--live']
    elif problem=='approval': args+=['--approve-api-calls']
    elif problem=='manual': args+=['--case','missing_comparison_periods']
    elif problem=='existing_output': output.write_text('Preserve')
    source.write_text(json.dumps(payload))
    with pytest.raises(SystemExit) as exc: main(args)
    assert exc.value.code==2
    assert not output.exists() or output.read_text()=='Preserve'


def test_legacy_failure_before_completion_does_not_become_successful_no_tool(tmp_path):
    source=saved_report(tmp_path,'outside_product_and_year');payload=json.loads(source.read_text())
    payload['cases'][0]['raw_model_answer']=None
    source.write_text(json.dumps(payload));output=tmp_path/'out.json'
    main(['--replay',str(source),'--case','outside_product_and_year','--output',str(output)])
    item=json.loads(output.read_text())['cases'][0]
    assert item['tool_selection']['status']=='unavailable'
    assert item['structured_arguments']['score'] is None


def test_plan_is_offline_and_live_requires_explicit_approval(tmp_path):
    path=tmp_path/'plan.json'
    assert main(['--limit','2','--output',str(path)])==0
    plan=json.loads(path.read_text())
    assert plan['mode']=='plan_only' and plan['case_count']==2
    assert plan['judge_requests']==0 and 'summary' not in plan
    assert plan['assessment_scope']['assessed']==['tool_selection','structured_arguments']
    with pytest.raises(SystemExit) as exc: main(['--live','--limit','1'])
    assert exc.value.code==2


def test_selection_and_unknown_model_validation(monkeypatch):
    dataset=load_dataset()
    for ids in (['unknown'],['july_count','july_count'],['missing_comparison_periods']):
        with pytest.raises(ValueError): select_cases(dataset,ids)
    with pytest.raises(ValueError): select_cases(dataset,limit=0)
    monkeypatch.setenv('OPENAI_SQL_MODEL','unknown-model')
    assert execution_plan(dataset,select_cases(dataset,limit=1))['estimated_usd'] is None


def test_trace_keeps_original_draft_and_correction_separate_from_displayed_answer():
    from test_application_safeguards import citation_repair_agent
    correction='The consumer reported a $35 fee (#1111111).'
    a,requests,_,_=citation_repair_agent(Message(content=correction))
    result=evaluate_case(case(),a.ask)
    trace=result['trace']
    assert trace['raw_model_answer']=='The consumer reported a $35 fee.'
    assert trace['citation_repair']['answer']==correction
    assert trace['citation_repair']['status']=='succeeded'
    assert trace['final_answer']==correction
    assert len(trace['actual_tool_calls'])==len(trace['executed_tool_calls'])==1
    assert trace['usage']['total_tokens']==90

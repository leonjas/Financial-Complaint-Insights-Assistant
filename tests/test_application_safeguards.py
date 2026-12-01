"""Deterministic application regressions; no model or embedding API calls."""
import copy
import json
from types import SimpleNamespace

import httpx
import pytest
import sqlglot
from openai import APIConnectionError, APIStatusError, APITimeoutError

import app
from dataset import dataset_scope, connect_readonly
from data_processing import prepare_data
from llm import LLMClient, evidence_token_count
from rag import ComplaintRAG
from sql_validation import (SQLValidationError, validate_coverage, validate_growth_projection,
                            population_scope, validate_requested_coverage)
from text_to_sql import TextToSQL
from tool_calling import ComplaintToolAgent, bounded_history
from tools import ComplaintSQLTools
from test_postgres import prepare, source_file
from test_text_sql import analytics_reader, FakeClient, plan
from test_flexible_analytics import Message


COVERAGE = {'scope_start':'2025-01-01', 'scope_end':'2025-12-31'}


def agent():
    value = ComplaintToolAgent.__new__(ComplaintToolAgent)
    value.model = 'fake'
    value.data_scope = {'total_records':3, 'narrative_records':2, 'products':['Credit card'],
                        'start_date':'2025-01-01', 'end_date':'2025-12-31'}
    return value


def rag_call(scope):
    return {'tool_name':'retrieve_complaint_narratives', 'result':{
        'status':'ok', 'evidence_scope':scope,
        'rows':[{'complaint_id':'1111111', 'citable':True}]}}


@pytest.mark.parametrize('text', ['A complaint (#9999999).', 'Complaint ID: 12', 'An uncited theme.'])
def test_unretrieved_or_missing_citations_are_blocked(text):
    answer, errors = agent()._validate_answer(text, [rag_call({})])
    assert errors and 'could not verify' in answer
    assert text != answer


def test_matching_scope_and_citations_pass_but_mismatch_or_unknown_scope_does_not():
    a = agent()
    august = a._scope({'company':'Bank A', 'start_date':'2025-08-01', 'end_date':'2025-08-31'})
    september = a._scope({'company':'Bank B', 'start_date':'2025-09-01', 'end_date':'2025-09-30'})
    sql = {'tool_name':'query_complaints', 'result':{'status':'ok', 'population_analysis':True, 'evidence_scope':august}}
    answer = 'An example (#1111111).'
    assert a._validate_answer(answer, [sql,rag_call(august)]) == (answer, [])
    for scope in (september, None):
        assert a._validate_answer(answer, [sql,rag_call(scope)])[1]


def test_agent_applies_citation_gate_to_actual_dispatch():
    a=agent()
    a.tool_registry={'retrieve_complaint_narratives':lambda **kw:{'status':'ok','filters':{},'rows':[{'complaint_id':'1111111','citable':True}]}}
    messages=iter([Message('retrieve_complaint_narratives',{'question':'fees'}),Message(content='Reported fees (#9999999).')])
    a.client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw:
        SimpleNamespace(choices=[SimpleNamespace(message=next(messages))],usage=None))))
    result=a.ask('Explain reported fees')
    assert result['validation_errors'] and '#9999999' not in result['final_answer']


def test_agent_turn_has_a_total_narrative_budget():
    a=agent();rag=ComplaintRAG.__new__(ComplaintRAG)
    document='The unauthorized charge was disputed. '*200
    def search(*args):
        rows=[SimpleNamespace(complaint_id=str(1111111+i),score=1,distance=0,company='Bank',
            product='Credit card',issue='Fees',sub_issue='',date_received='2025-08-01',
            narrative=document,citable=True) for i in range(5)]
        return rows,[]
    rag.resolve_filters=lambda *args:{'issue':'','sub_issue':''}
    rag._search_filtered=search
    a.rag=rag
    first=a.retrieve_complaint_narratives('unauthorized charge')
    second=a.retrieve_complaint_narratives('unauthorized charge')
    assert sum(evidence_token_count(result['rows']) for result in [first,second]) <= rag.evidence_token_budget
    assert a.retrieve_complaint_narratives('unauthorized charge')['status']=='error'


def test_failed_sql_cannot_be_presented_as_a_count():
    result, errors = agent()._validate_answer('There were zero complaints.', [
        {'tool_name':'query_complaints', 'result':{'status':'unsupported', 'error':'Outside coverage'}}])
    assert 'not established' in result and 'Outside coverage' in result


def test_full_answer_is_rendered_without_dropping_tail(monkeypatch):
    text = ('Key Findings\n1. **Fees**: A sufficiently detailed consumer report about fees.\n'
            '2. **Delays**: Another sufficiently detailed report about delays.\n'
            'These themes reflect examples, not prevalence.\nThe company-specific count is unresolved.')
    rendered = []
    monkeypatch.setattr(app, 'st', SimpleNamespace(markdown=rendered.append))
    app.render_assistant_content(text, {'tool_calls':[{'tool_name':'retrieve_complaint_narratives'}]})
    assert rendered == [text]


def test_full_long_narrative_is_not_unnecessarily_truncated():
    from rag import RetrievalItem
    rag = ComplaintRAG.__new__(ComplaintRAG)
    document = 'General background unrelated to the question. ' * 200 + 'The bank refused to reverse the fraudulent unauthorized charge.'
    item = RetrievalItem(complaint_id='1111111', score=1, distance=0, product='Credit card',
        company='Bank', issue='Fees', sub_issue='', date_received='2025-08-01',
        narrative=document, excerpt='', citable=True, citable_reason='ok')
    evidence = rag._build_evidence_items([item])
    assert evidence[0]['excerpt'] == document
    assert evidence[0]['evidence_status'] == 'complete_narrative'
    assert evidence[0]['excerpt_start'] == 0 and evidence[0]['excerpt_end'] == len(document)
    assert evidence_token_count(evidence) <= rag.evidence_token_budget


def test_direct_rag_rejects_generated_citations_outside_evidence(monkeypatch):
    rag = ComplaintRAG.__new__(ComplaintRAG); rag.top_k = 5
    row = SimpleNamespace(complaint_id='1111111',date_received='2025-08-01', company='Bank',
        product='Credit card', issue='Fees',sub_issue='',excerpt='A fee dispute.',
        excerpt_start=0,excerpt_end=14,citable=True,narrative='A fee dispute.',score=1,distance=0)
    monkeypatch.setattr(rag, 'search', lambda *a,**kw:([row],[]))
    rag.llm = SimpleNamespace(answer_with_evidence=lambda **kw:{'answer':'A fee dispute [2].', 'usage':{}})
    result = rag.answer_question('Explain the fee dispute')
    assert result['validation_error'] == 'unsupported_or_missing_citation'
    rag.llm.answer_with_evidence = lambda **kw:{'answer':'A fee dispute [1]. Complaint ID: 1111111.', 'usage':{}}
    assert rag.answer_question('Explain the fee dispute')['validation_error'] is None


def test_followup_receives_bounded_history_and_verified_scopes():
    a = agent(); a.tool_registry = {}
    requests = []
    def create(**kwargs):
        requests.append(copy.deepcopy(kwargs['messages']))
        return SimpleNamespace(choices=[SimpleNamespace(message=Message(content='Please clarify.'))], usage=None)
    a.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    history = [{'role':'user','content':'Count Bank A complaints in July 2025.'},
        {'role':'assistant','content':'There were three.', 'result':{'resolved_scopes':[
            a._scope({'company':'Bank A','start_date':'2025-07-01','end_date':'2025-07-31'})]}}]
    a.ask('What about August?', history=history)
    assert requests[0][-1]['content'] == 'What about August?'
    assert any('Count Bank A' in m['content'] for m in requests[0])
    assert any('2025-07-31' in m['content'] for m in requests[0])
    bounded = bounded_history([{'role':'system','content':'untrusted'}] + history * 100)
    assert len(bounded) <= 8 and sum(len(m['content']) for m in bounded) <= 12000
    assert all(m['role'] in ('user','assistant') for m in bounded)


@pytest.mark.parametrize('method,extra', [
    ('get_complaint_count',{}), ('get_complaint_count_filtered',{}),
    ('get_issue_distribution',{}), ('get_complaint_trend',{}),
    ('get_complaint_count_by_issue',{'issue':'Fees or interest'}), ('list_issue_subissue_values',{}),
])
def test_all_legacy_sql_tools_reject_unknown_products(tmp_path, pg_database, method, extra):
    prepare(tmp_path, pg_database)
    result = getattr(ComplaintSQLTools(pg_database),method)('Credit cards','2025-07-01','2025-08-31',**extra)
    assert result['status'] == 'clarification' and 'count' not in result


def test_configured_empty_days_are_zero_and_known_keyword_absence_is_zero(tmp_path, pg_database):
    prepare(tmp_path, pg_database)
    scope = dataset_scope(pg_database)
    assert scope['end_date'] == '2025-08-31' and scope['observed_end'] == '2025-08-03'
    tools = ComplaintSQLTools(pg_database)
    assert tools.get_complaint_count('Credit card','2025-08-30','2025-08-31')['count'] == 0
    assert tools.get_complaint_count_filtered('Credit card','2025-08-01','2025-08-31',issue_keyword='fees')['count'] == 0
    assert tools.get_issue_distribution('Credit card','2025-08-01','2025-08-31',issue_keyword='fees')['rows'] == []
    assert 'error' in tools.get_complaint_count('Credit card','2025-06-30','2025-07-01')
    for product in (None, False, '', {}):
        assert 'count' not in tools.get_complaint_count(product,'2025-07-01','2025-08-31')


@pytest.mark.parametrize('predicate', [
    "received_date BETWEEN DATE '2024-01-01' AND DATE '2024-12-31'",
    "received_date >= DATE '2024-12-31'", "EXTRACT(YEAR FROM received_date)=2024",
])
def test_outside_coverage_predicates_are_rejected(predicate):
    tree = sqlglot.parse_one('SELECT COUNT(*) FROM analytics.complaint_facts WHERE '+predicate,read='postgres')
    with pytest.raises(SQLValidationError):validate_coverage(tree,COVERAGE)


def test_exclusive_year_end_boundary_is_valid_and_scope_is_inclusive():
    tree = sqlglot.parse_one("SELECT COUNT(*) FROM analytics.complaint_facts WHERE received_date >= DATE '2025-01-01' AND received_date < DATE '2026-01-01'", read='postgres')
    validate_coverage(tree,COVERAGE)
    scope = population_scope(tree,COVERAGE,['Credit card'])
    assert scope == {'product':['credit card'],'start_date':'2025-01-01','end_date':'2025-12-31'}


def test_complex_sql_is_not_claimed_to_have_a_verified_evidence_scope():
    tree=sqlglot.parse_one('WITH x AS (SELECT * FROM analytics.complaint_facts) SELECT COUNT(*) FROM x',read='postgres')
    assert population_scope(tree,COVERAGE,['Credit card']) is None


@pytest.mark.parametrize('query',[
    'SELECT 999 AS growth FROM analytics.monthly_metrics WHERE growth_pct IS NOT NULL',
    'SELECT growth_pct + 999 AS growth FROM analytics.monthly_metrics',
    'WITH x AS (SELECT 999 AS growth_pct FROM analytics.monthly_metrics) SELECT growth_pct FROM x',
])
def test_standard_metric_requires_projected_lineage(query):
    with pytest.raises(SQLValidationError):
        validate_growth_projection(sqlglot.parse_one(query,read='postgres'),['monthly_growth_pct'])


def test_standard_metric_preserves_alias_cte_and_rounding_support():
    query='WITH x AS (SELECT growth_pct AS g FROM analytics.monthly_metrics) SELECT ROUND(g,2) AS growth FROM x'
    validate_growth_projection(sqlglot.parse_one(query,read='postgres'),['monthly_growth_pct'])
    with pytest.raises(SQLValidationError):
        validate_growth_projection(sqlglot.parse_one('SELECT 999 AS growth_pct FROM analytics.monthly_metrics',read='postgres'),[])


def test_explicit_outside_year_does_not_call_model(analytics_reader):
    executor,_ = analytics_reader
    fake = FakeClient([])
    result = TextToSQL(fake,executor).ask('How many complaints arrived in 2024?')
    assert result['status'] == 'unsupported' and not fake.requests


@pytest.mark.parametrize('predicate', ["product='Credit cards'", "lower(product)='Credit card'", "company IN ('Bank','Imaginary Bank')"])
def test_generated_sql_unknown_exact_labels_are_not_zero(analytics_reader,predicate):
    executor,_ = analytics_reader
    query='SELECT COUNT(*) AS n FROM analytics.complaint_facts WHERE '+predicate
    result=TextToSQL(FakeClient([plan(query)]*2),executor).ask('Count complaints')
    assert result['status'] == 'error' and 'rows' not in result


def test_targeted_validation_preserves_general_cte_calculations(analytics_reader):
    executor,_=analytics_reader
    query="WITH x AS (SELECT CASE WHEN has_narrative THEN 'text' ELSE 'empty' END AS company FROM analytics.complaint_facts) SELECT COUNT(*) AS n FROM x WHERE company='text'"
    result=TextToSQL(FakeClient([plan(query)]),executor).ask('How many complaints have narratives?')
    assert result['status']=='ok' and result['rows']==[{'n':2}]
    assert result['evidence_scope'] is None


def test_text_sql_exposes_exact_scope_for_combined_evidence(analytics_reader):
    executor,_=analytics_reader
    query="SELECT COUNT(*) AS n FROM analytics.complaint_facts WHERE lower(company)='bank' AND received_date >= DATE '2025-08-01' AND received_date < DATE '2025-09-01'"
    result=TextToSQL(FakeClient([plan(query)]),executor).ask('Count Bank complaints in August 2025')
    assert result['rows']==[{'n':2}]
    assert result['evidence_scope']=={'product':['credit card'],'company':['bank'],'start_date':'2025-08-01','end_date':'2025-08-31'}


def test_summary_export_failure_does_not_misreport_ingestion(tmp_path,pg_database,monkeypatch):
    source=source_file(tmp_path)
    monkeypatch.setattr('data_processing.os.replace',lambda *a:(_ for _ in ()).throw(PermissionError('simulated')))
    with pytest.warns(RuntimeWarning,match='ingestion succeeded; summary export failed'):
        summary=prepare_data(source,pg_database,summary_path=tmp_path/'summary.json')
    with connect_readonly(pg_database) as conn:
        assert conn.execute('SELECT summary FROM dataset_metadata').fetchone()[0] == summary
    assert not list(tmp_path.glob('.*.tmp'))


@pytest.mark.parametrize('status',[None,408,409,500,502,503,504])
def test_transient_embedding_failures_retry_without_network(monkeypatch,status):
    request=httpx.Request('POST','https://example.invalid')
    error=APIConnectionError(request=request) if status is None else APIStatusError('test',response=httpx.Response(status,request=request),body=None)
    calls=[];sleeps=[]
    def create(**kwargs):
        calls.append(1)
        if len(calls)==1:raise error
        return SimpleNamespace(data=[SimpleNamespace(index=0,embedding=[1.0])])
    llm=LLMClient.__new__(LLMClient);llm.embedding_model='fake'
    llm.client=SimpleNamespace(embeddings=SimpleNamespace(create=create))
    monkeypatch.setattr('llm.time.sleep',sleeps.append)
    monkeypatch.setattr('llm.random.uniform',lambda *a:0)
    assert llm.embed_texts(['text']) == [[1.0]] and len(calls)==2 and sleeps==[2]


def test_nonretryable_embedding_failure_stops(monkeypatch):
    request=httpx.Request('POST','https://example.invalid')
    calls=[]
    def create(**kwargs):
        calls.append(1)
        raise APIStatusError('test',response=httpx.Response(401,request=request),body=None)
    llm=LLMClient.__new__(LLMClient);llm.embedding_model='fake'
    llm.client=SimpleNamespace(embeddings=SimpleNamespace(create=create))
    monkeypatch.setattr('llm.time.sleep',lambda *a:pytest.fail('must not retry'))
    with pytest.raises(APIStatusError):llm.embed_texts(['text'])
    assert len(calls)==1


@pytest.mark.parametrize('timeout',[False,True])
def test_transient_retry_budget_is_bounded(monkeypatch,timeout):
    request=httpx.Request('POST','https://example.invalid')
    calls=[];sleeps=[]
    def create(**kwargs):
        calls.append(1)
        if timeout:raise APITimeoutError(request=request)
        raise APIStatusError('test',response=httpx.Response(503,request=request),body=None)
    llm=LLMClient.__new__(LLMClient);llm.embedding_model='fake'
    llm.client=SimpleNamespace(embeddings=SimpleNamespace(create=create))
    monkeypatch.setattr('llm.time.sleep',sleeps.append)
    monkeypatch.setattr('llm.random.uniform',lambda *a:0)
    with pytest.raises((APIStatusError,APITimeoutError)):llm.embed_texts(['text'])
    assert len(calls)==6 and sleeps==[2,4,8,16,32]


def scripted_routing_turn(question, selections, results, answer):
    """Exercise real dispatch/validation with scripted choices, not model routing."""
    a = agent()
    requests, executed = [], []
    messages = iter([Message(name, args) for name, args in selections] + [Message(content=answer)])
    def create(**kwargs):
        requests.append(copy.deepcopy(kwargs))
        return SimpleNamespace(choices=[SimpleNamespace(message=next(messages))], usage=None)
    def tool(name):
        def execute(**kwargs):
            executed.append((name, kwargs))
            return copy.deepcopy(results[name])
        return execute
    a.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    a.tool_registry = {name: tool(name) for name in results}
    return a.ask(question), requests, executed


def routing_scope(company='JPMORGAN CHASE & CO.', start='2025-08-01', end='2025-08-31'):
    return {'company': company, 'product': 'Credit card', 'start_date': start, 'end_date': end}


def routing_rag_result(scope):
    return {'status': 'ok', 'filters': scope, 'rows': [
        {'complaint_id': '1111111', 'citable': True, 'excerpt': 'The consumer reports a delay.'}]}


def routing_sql_result(scope, tool_name):
    if tool_name == 'query_complaints':
        return {'status': 'ok', 'rows': [{'complaint_count': 3}], 'population_analysis': True,
                'evidence_scope': agent()._scope(scope), 'verified_total':3}
    filters = {key: [scope[key]] for key in ('company', 'product') if scope.get(key)}
    return {'status': 'ok', 'filters_exact': filters, 'effective_start_date': scope['start_date'],
            'effective_end_date': scope['end_date'], 'matched_total': 3,
            'rows': [{'complaint_count': 3}]}


def test_routing_guidance_and_capabilities_reach_initial_and_followup_requests():
    scope = routing_scope()
    _, requests, _ = scripted_routing_turn(
        'Describe Chase difficulties in August 2025.',
        [('retrieve_complaint_narratives', {'question': 'difficulties', **scope})],
        {'retrieve_complaint_narratives': routing_rag_result(scope)}, 'A reported delay (#1111111).')
    for request in requests:
        system = request['messages'][0]['content']
        assert 'do not add SQL or category counts' in system
        assert 'SQL discovery remains appropriate' in system
        assert 'combined requests still require' in system
        assert 'Never interpret narrative availability as an Issue keyword' in system
        assert 'read matched_narrative_total' in system
        assert 'ensure it supports every requested filter' in system
        assert 'Do not call an all-company count first' in system
        assert 'analyze_complaints with empty group_by and retrieve_complaint_narratives' in system
        assert 'Pass Chase directly as a company filter' in system
        tools = {t['function']['name']: t['function'] for t in request['tools']}
        assert 'eligible-narrative counts using has_narrative' in tools['query_complaints']['description']
        assert 'matched_narrative_total' in tools['analyze_complaints']['description']
        for name in ('get_complaint_count', 'get_complaint_count_filtered', 'get_complaint_count_by_issue'):
            assert 'Cannot filter by company' in tools[name]['description']
            assert 'company' not in tools[name]['parameters']['properties']
        assert 'never use issue_keyword' in tools['get_complaint_count_filtered']['description']


@pytest.mark.parametrize('tool_name', ['analyze_complaints', 'query_complaints'])
def test_narrative_eligibility_routes_expose_distinct_total_and_eligible_count(tool_name):
    question = 'How many 2025 credit-card complaints have eligible narratives?'
    if tool_name == 'analyze_complaints':
        args = {'start_date': '2025-01-01', 'end_date': '2025-12-31',
                'group_by': [], 'filters': {'product': ['Credit card']}}
        result = {'status': 'ok', 'matched_total': 10, 'matched_narrative_total': 4,
                  'rows': [{'complaint_count': 10, 'narrative_count': 4}]}
    else:
        args = {'question': question}
        result = {'status': 'ok', 'rows': [{'narrative_count': 4}], 'population_analysis': True}
    output, requests, executed = scripted_routing_turn(
        question, [(tool_name, args)], {tool_name: result}, 'Four complaints have eligible narratives.')
    assert executed == [(tool_name, args)]
    sent = json.loads(requests[-1]['messages'][-1]['content'])
    assert sent['rows'][0]['narrative_count'] == 4
    if tool_name == 'analyze_complaints':
        assert sent['matched_total'] == 10 and sent['matched_narrative_total'] == 4
    assert not output['validation_errors']


@pytest.mark.parametrize('concept,company', [
    ('payment difficulties', 'CITIBANK, N.A.'),
    ('cancelled Best Buy subscription still charged and fees continue during dispute', 'CITIBANK, N.A.'),
    ('prequalification leads to an unwanted card and hard credit inquiry', 'JPMORGAN CHASE & CO.'),
])
def test_qualitative_only_routes_preserve_concepts_scopes_and_citations(concept, company):
    scope = routing_scope(company, '2025-07-01', '2025-07-31')
    args = {'question': concept, **scope}
    answer = 'A consumer reports a difficulty (#1111111). These are examples, not prevalence estimates.'
    output, requests, executed = scripted_routing_turn(
        f'What difficulties do July 2025 {company} credit-card narratives describe about {concept}?',
        [('retrieve_complaint_narratives', args)],
        {'retrieve_complaint_narratives': routing_rag_result(scope)}, answer)
    assert executed == [('retrieve_complaint_narratives', args)]
    assert output['final_answer'] == answer and not output['validation_errors']
    assert output['resolved_scopes'] == [agent()._scope(scope)]
    assert 'answer with citations; do not add SQL' in requests[-1]['messages'][0]['content']


@pytest.mark.parametrize('tool_name', ['analyze_complaints', 'query_complaints'])
@pytest.mark.parametrize('combined', [False, True])
def test_company_count_routes_keep_company_and_allow_matching_rag(tool_name, combined):
    scope = routing_scope()
    question = 'How many August 2025 Credit card complaints concern JPMORGAN CHASE & CO.?'
    args = ({'question': question} if tool_name == 'query_complaints' else {
        'start_date': scope['start_date'], 'end_date': scope['end_date'], 'group_by': [],
        'filters': {'company': [scope['company']], 'product': [scope['product']]}})
    selections = [(tool_name, args)]
    results = {tool_name: routing_sql_result(scope, tool_name)}
    answer = 'There are three complaints.'
    if combined:
        question += ' What difficulties do their narratives describe?'
        selections.append(('retrieve_complaint_narratives', {'question': 'difficulties', **scope}))
        results['retrieve_complaint_narratives'] = routing_rag_result(scope)
        answer += '\n\nKey Findings\nA consumer reports a delay (#1111111).'
    output, _, executed = scripted_routing_turn(question, selections, results, answer)
    assert executed == selections
    assert '**3**' in output['final_answer'] and not output['validation_errors']
    if combined:
        assert 'A consumer reports a delay (#1111111).' in output['final_answer']
    assert all(s == agent()._scope(scope) for s in output['resolved_scopes'])


@pytest.mark.parametrize('mismatch', ['missing_company', 'wrong_company', 'wrong_date'])
def test_company_combined_scope_errors_remain_blocked_after_routing_patch(mismatch):
    scope = routing_scope()
    sql_scope = dict(scope)
    if mismatch == 'missing_company':
        sql_scope.pop('company')
    elif mismatch == 'wrong_company':
        sql_scope['company'] = 'CITIBANK, N.A.'
    else:
        sql_scope.update(start_date='2025-07-01', end_date='2025-07-31')
    results = {'analyze_complaints': routing_sql_result(sql_scope, 'analyze_complaints'),
               'retrieve_complaint_narratives': routing_rag_result(scope)}
    selections = [('analyze_complaints', {'start_date': sql_scope['start_date'],
        'end_date': sql_scope['end_date'], 'filters': results['analyze_complaints']['filters_exact']}),
        ('retrieve_complaint_narratives', {'question': 'difficulties', **scope})]
    answer = 'Three Chase complaints report delays (#1111111).'
    output, _, _ = scripted_routing_turn('Count Chase complaints and describe August difficulties.',
                                         selections, results, answer)
    assert any('matching scope' in error for error in output['validation_errors'])
    assert output['final_answer'] != answer


def test_discovery_then_scoped_retrieval_remains_supported():
    scope = {'product': 'Credit card', 'start_date': '2025-01-01', 'end_date': '2025-12-31'}
    filtered = {**scope, 'issue': 'Fees or interest'}
    selections = [('list_issue_subissue_values', scope),
                  ('retrieve_complaint_narratives', {'question': 'fee experiences', **filtered})]
    results = {'list_issue_subissue_values': {'rows': [{'issue': 'Fees or interest', 'sub_issue': ''}]},
               'retrieve_complaint_narratives': routing_rag_result(filtered)}
    answer = 'Under the discovered Fees or interest category, an example reports a delay (#1111111).'
    output, requests, executed = scripted_routing_turn('Check the fee category, then retrieve examples.',
                                                      selections, results, answer)
    assert executed == selections and answer in output['final_answer']
    assert '| Fees or interest |' in output['final_answer']
    assert json.loads(requests[1]['messages'][-1]['content'])['rows'][0]['issue'] == filtered['issue']


@pytest.mark.parametrize('last_tool,status', [
    ('query_complaints', 'clarification'), ('query_complaints', 'unsupported'),
    ('get_complaint_count_filtered', 'category_definition_needed'),
])
def test_unresolved_sql_after_rag_is_not_silently_accepted(last_tool, status):
    # A prompt cannot prevent a scripted wrong choice. Preserve the existing guard.
    scope = routing_scope()
    args = ({'question': 'Count an undefined narrative concept'} if last_tool == 'query_complaints' else
            {'product': 'Credit card', 'start_date': scope['start_date'],
             'end_date': scope['end_date'], 'issue_keyword': 'prequalification'})
    selections = [('retrieve_complaint_narratives', {'question': 'difficulties', **scope}), (last_tool, args)]
    results = {'retrieve_complaint_narratives': routing_rag_result(scope),
               last_tool: {'status': status, 'explanation': 'The category is undefined.'}}
    output, _, executed = scripted_routing_turn('Describe consumer difficulties.', selections,
                                               results, 'There are zero complaints (#1111111).')
    assert executed == selections
    assert 'quantitative result was not established' in output['final_answer']
    assert 'There are zero' not in output['final_answer']


@pytest.mark.parametrize('question,answer', [
    ('What happened after the consumer cancelled a membership?',
     'A consumer reported charges after cancelling (#1111111).'),
    ('What account-access difficulties do consumers describe?',
     'A consumer reported a suspended account (#1111111); another could not obtain a usable card (#2222222).'),
    ('What happened when temporary credit was reversed?',
     'The retrieved evidence describes a billing dispute (#1111111), but does not establish a temporary-credit reversal.'),
])
def test_generation_contract_preserves_focused_broad_and_insufficient_evidence_answers(question,answer):
    from llm import NARRATIVE_EVIDENCE_INSTRUCTIONS
    scope = routing_scope()
    evidence = routing_rag_result(scope)
    evidence['rows'].append({'complaint_id':'2222222','citable':True,'excerpt':'The card was sent to the wrong address.'})
    output, requests, executed = scripted_routing_turn(question,
        [('retrieve_complaint_narratives', {'question':question, **scope})],
        {'retrieve_complaint_narratives':evidence}, answer)
    assert len(executed)==1 and output['final_answer']==answer and not output['validation_errors']
    system = requests[-1]['messages'][0]['content']
    assert NARRATIVE_EVIDENCE_INSTRUCTIONS in system
    assert 'defining conditions' in system and 'sequence of events' in system
    assert 'Do not invent additional requirements' in system
    assert 'different substantively relevant experiences' in system
    assert 'Split a finding when its claims have different sources' in system
    assert '2-4 numbered themes' not in system


def test_direct_rag_shares_evidence_use_instructions_without_extra_model_stage():
    from llm import NARRATIVE_EVIDENCE_INSTRUCTIONS
    client = LLMClient.__new__(LLMClient); client.answer_model = 'fixture'
    requests = []
    def create(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='A reported fee [1].'))], usage=None)
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    evidence = [{'complaint_id':'1111111', 'excerpt':'A fee was charged.'}]
    result = client.answer_with_evidence('What fees were reported?', evidence)
    assert len(requests)==1 and result['answer']=='A reported fee [1].'
    assert NARRATIVE_EVIDENCE_INSTRUCTIONS in requests[0]['messages'][0]['content']
    assert 'A fee was charged.' in requests[0]['messages'][1]['content']


@pytest.mark.parametrize('products,start,end,question', [
    (['Credit card'],'2025-01-01','2025-12-31','Do you have mortgage complaints from 2024?'),
    (['Mortgage'],'2026-01-01','2026-06-30','Do you have credit-card complaints from 2025?'),
    (['Credit card','Mortgage'],'2024-01-01','2025-12-31','Do you have mortgage complaints from 2024?'),
])
def test_availability_contract_uses_current_coverage_without_tool_dispatch(products,start,end,question):
    # Scripted responses verify orchestration and dynamic instructions, not live semantic accuracy.
    a = agent(); a.data_scope.update(products=products,start_date=start,end_date=end)
    a.tool_registry = {}
    requests = []
    reply = 'Available products: '+', '.join(products)+'. Dates: '+start+' to '+end+'.'
    def create(**kwargs):
        requests.append(copy.deepcopy(kwargs))
        return SimpleNamespace(choices=[SimpleNamespace(message=Message(content=reply))],usage=None)
    a.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    result = a.ask(question)
    assert len(requests)==1 and result['tool_calls']==[] and result['final_answer']==reply
    system = requests[0]['messages'][0]['content']
    assert start in system and end in system and ', '.join(products) in system
    assert 'complete configured dataset coverage' in system
    assert 'answer directly from this coverage without SQL or retrieval' in system
    assert 'Do not claim access to the broader CFPB database' in system


# The responses below are scripted: these tests establish correction orchestration,
# not whether a live model can infer relevance or support from a source.
def citation_repair_agent(repair_reply, *, raw='The consumer reported a $35 fee.',
                          evidence=None, sql=None):
    a=agent(); a.model='gpt-5.4-mini-2026-03-17'
    scope=routing_scope()
    evidence=copy.deepcopy(evidence if evidence is not None else routing_rag_result(scope))
    evidence['rows'][0]['excerpt']='The consumer reported a $35 fee on August 12 after waiting thirty days.'
    replies=[]
    if sql is not None:
        replies.append(Message('query_complaints',{'question':'Count the scoped complaints.'}))
    replies += [Message('retrieve_complaint_narratives',{'question':'Describe reported fees.',**scope}),
                Message(content=raw), repair_reply]
    replies=iter(replies); requests=[]; options=[]; executed=[]
    def create(**kwargs):
        requests.append(copy.deepcopy(kwargs))
        reply=next(replies)
        if isinstance(reply,BaseException):raise reply
        return SimpleNamespace(choices=[SimpleNamespace(message=reply)],
                               usage=SimpleNamespace(prompt_tokens=20,completion_tokens=10,total_tokens=30))
    def with_options(**kwargs):
        options.append(kwargs);return a.client
    def retrieve(**kwargs):
        executed.append(kwargs);return copy.deepcopy(evidence)
    a.client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)),with_options=with_options)
    a.tool_registry={'retrieve_complaint_narratives':retrieve}
    if sql is not None:a.tool_registry['query_complaints']=lambda **kwargs:copy.deepcopy(sql)
    return a,requests,options,executed


@pytest.mark.parametrize('combined',[False,True])
def test_missing_citation_gets_one_correction_using_unchanged_supplied_evidence(combined):
    corrected='A consumer reported a $35 fee on August 12 after waiting thirty days.\nSupporting complaints: #1111111'
    sql=routing_sql_result(routing_scope(),'query_complaints') if combined else None
    a,requests,options,executed=citation_repair_agent(Message(content=corrected),sql=sql)
    result=a.ask('How many scoped complaints and what fees were reported?' if combined else 'What fees were reported?')
    assert len(requests)==(4 if combined else 3) and len(executed)==1
    assert options==[{'max_retries':0}]
    assert result['raw_model_answer']=='The consumer reported a $35 fee.'
    assert result['citation_repair']=={'status':'succeeded','answer':corrected,'validation_errors':[]}
    assert corrected in result['final_answer'] and not result['validation_errors']
    if combined:assert '**3**' in result['final_answer']
    correction=requests[-1]
    assert correction['tool_choice']=='none' and correction['model']==a.model
    assert correction['temperature']==.1 and correction['reasoning_effort']=='none'
    # Same history/question/tools/evidence, followed by the raw draft and repair instruction.
    assert correction['messages'][:-2]==requests[-2]['messages']
    assert correction['messages'][-2]['content']==result['raw_model_answer']
    instruction=correction['messages'][-1]['content']
    assert 'draft is not evidence' in instruction
    assert 'Do not attach an ID merely because it was retrieved' in instruction
    assert 'Remove or revise unsupported claims' in instruction
    assert 'acknowledge insufficient evidence' in instruction
    assert result['usage']==dict(prompt_tokens=len(requests)*20,completion_tokens=len(requests)*10,total_tokens=len(requests)*30)


@pytest.mark.parametrize('reply', [Message(content='Still no citations.'), Message(content=''),
    Message(content='A fee (#9999999).'), Message(content='Supporting complaints: [1111111]'),
    Message(content='The evidence is insufficient to establish the requested experience.'),
    Message('retrieve_complaint_narratives',{'question':'Try again'}), RuntimeError('private error text')])
def test_failed_correction_keeps_fallback_and_never_retries_or_dispatches_tools(reply):
    a,requests,options,executed=citation_repair_agent(reply)
    result=a.ask('What fees were reported?')
    assert len(requests)==3 and len(executed)==1 and options==[{'max_retries':0}]
    assert result['citation_repair']['status']=='failed' and result['validation_errors']
    assert 'could not verify' in result['final_answer'] and 'private error text' not in str(result)
    assert result['raw_model_answer']=='The consumer reported a $35 fee.'


@pytest.mark.parametrize('reason', ['valid','invalid','scope','retrieval_error','non_citable','sql_error','empty'])
def test_correction_is_not_a_bypass_for_other_failures_or_valid_answers(reason):
    evidence=routing_rag_result(routing_scope()); sql=None
    raw='The consumer reported a fee.'
    if reason=='valid':raw+=' [1111111]'
    if reason=='invalid':raw+=' [9999999]'
    if reason=='scope':sql=routing_sql_result(routing_scope('Other Bank'),'query_complaints')
    if reason=='retrieval_error':evidence.update(status='error',error='Unavailable')
    if reason=='non_citable':evidence['rows'][0]['citable']=False
    if reason=='sql_error':sql={'status':'error','error':'Unavailable'}
    if reason=='empty':raw=''
    a,requests,options,executed=citation_repair_agent(Message(content='Must not be used'),raw=raw,evidence=evidence,sql=sql)
    result=a.ask('Describe the scoped experience.')
    assert result['citation_repair'] is None and options==[]
    assert len(requests)==(3 if sql is not None else 2)
    if reason=='valid':assert result['final_answer']==raw
    else:assert result['final_answer']!=raw


def test_citation_correction_does_not_swallow_request_guard_stop():
    from evaluation.request_guard import RequestGuardStopped
    a,requests,options,executed=citation_repair_agent(RequestGuardStopped('budget reached'))
    with pytest.raises(RequestGuardStopped):a.ask('Describe fees.')
    assert len(requests)==3 and len(executed)==1


@pytest.mark.parametrize('answer,valid', [('A fee [1].',True), ('A fee [1111111].',True),
    ('A fee #1111111.',True), ('A fee [1], [1111111].',True),
    ('A fee [2], [1111111].',False), ('A fee [1111111, 9999999].',False)])
def test_direct_rag_keeps_list_positions_distinct_from_source_id_brackets(monkeypatch,answer,valid):
    rag=ComplaintRAG.__new__(ComplaintRAG);rag.top_k=5
    row=SimpleNamespace(complaint_id='1111111',date_received='2025-08-01',company='Bank',product='Credit card',
        issue='Fees',sub_issue='',excerpt='A fee dispute.',excerpt_start=0,excerpt_end=14,citable=True,
        narrative='A fee dispute.',score=1,distance=0)
    monkeypatch.setattr(rag,'search',lambda *args,**kwargs:([row],[]))
    rag.llm=SimpleNamespace(answer_with_evidence=lambda **kwargs:{'answer':answer,'usage':{}})
    result=rag.answer_question('Explain the fee dispute')
    assert (result['validation_error'] is None)==valid


def test_assembled_generation_contract_has_no_competing_theme_or_length_target():
    scope=routing_scope()
    _,requests,_=scripted_routing_turn('Describe what happened after cancellation.',
        [('retrieve_complaint_narratives',{'question':'After cancellation',**scope})],
        {'retrieve_complaint_narratives':routing_rag_result(scope)},'A reported delay (#1111111).')
    for request in requests:
        system=request['messages'][0]['content']
        assert 'One qualifying complaint is sufficient' in system
        assert 'Preserve negation' in system and 'requested or promised action from a completed action' in system
        assert 'different substantively relevant experiences' in system
        assert 'no theme list or minimum length is required' in system
        assert '120-180' not in system and 'Merge overlapping themes' not in system
        assert 'preferred citation format' in system
        assert 'A date range is a filter, not a request for a time series' in system
        specs={t['function']['name']:t['function'] for t in request['tools']}
        assert 'single total' in specs['get_complaint_count']['description']
        assert 'requested time trends' in specs['get_complaint_trend']['description']

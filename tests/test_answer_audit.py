"""Offline contracts for the original 22-case diagnostic; never call providers."""
import copy
import hashlib
import json
from pathlib import Path
import socket
from types import SimpleNamespace

import httpx
import pytest

from evaluation.answer_quality import freeze_current, prepare, prepare_current, readiness, sha256
from evaluation.answer_audit import (REUSE_IDS, DIMENSIONS, capture_live, sql_comparison, summarize_review)
from evaluation.request_guard import EndToEndRequestGuard, MINI_MODEL, RequestGuardStopped
from evaluation.sql_execution.oracle import calculate, company_ranking


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def reject(*a, **kw): raise AssertionError('Network forbidden')
    monkeypatch.setattr(socket.socket, 'connect', reject)
    monkeypatch.setattr(socket.socket, 'connect_ex', reject)
    monkeypatch.setattr(socket, 'create_connection', reject)


def current_fixture(tmp_path, cid='cancelled_subscription', repair=False):
    question = 'Original question?'
    row = dict(complaint_id='12345678', excerpt='Exact narrative.', excerpt_start=0,
               excerpt_end=16, original_char_count=16, evidence_status='complete_narrative')
    args = dict(question=question, top_k=5)
    result = dict(rows=[row], warnings=[dict(omitted_complaint_ids=['99999999'])])
    call = dict(tool_name='retrieve_complaint_narratives', arguments=args, result=result)
    messages = [dict(role='system', content='Original instructions'), dict(role='user', content=question),
        dict(role='assistant', tool_calls=[dict(id='call_1', function=dict(name=call['tool_name'], arguments=json.dumps(args)))]),
        dict(role='tool', tool_call_id='call_1', content=json.dumps(result, ensure_ascii=False))]
    config = dict(outer_model=MINI_MODEL, temperature=.1, reasoning_effort='none')
    raw = 'Original answer.' if repair else 'Original #12345678.'
    displayed = 'Rendered #12345678.'
    request = dict(number=1, case_id=cid, kind='chat', model=MINI_MODEL, http_status=200,
        request_body=dict(model=MINI_MODEL, messages=messages, temperature=.1, reasoning_effort='none'),
        response_text=json.dumps(dict(choices=[dict(message=dict(content=raw))])))
    case = dict(id=cid, question=question, final_cited_ids=['12345678'], retrievals=[], model_selections=[],
        result=dict(question=question, tool_calls=[call], raw_model_answer=raw, final_answer=displayed,
                    citation_repair=None, validation_errors=[]))
    requests = [request]
    if repair:
        repaired = copy.deepcopy(request)
        repaired.update(number=2, response_text=json.dumps(dict(choices=[dict(message=dict(content='Repaired #12345678.'))])))
        requests.append(repaired)
        case['result']['citation_repair'] = dict(status='succeeded', answer='Repaired #12345678.')
    dataset = dict(scope=dict(revision='fixture'), cases=[dict(id=cid, question=question, review_status='ready')])
    ds = tmp_path/'dataset.json'; ds.write_text(json.dumps(dataset))
    refs = tmp_path/'references.json'; refs.write_text(json.dumps(dict(dataset_sha256=sha256(ds), cases=[])))
    plan = tmp_path/'plan.json'; plan.write_text(json.dumps(dict(configuration=config,
        production_dataset_revision_from_last_verified_trace='fixture')))
    capture = dict(plan_sha256=sha256(plan), configuration=config, cases=[case], api_accounting=dict(requests=requests))
    source = tmp_path/'capture.json'; source.write_text(json.dumps(capture))
    return source, plan, ds, refs, capture


def test_current_bundle_exact_evidence_and_portability(tmp_path):
    source, plan, ds, refs, original = current_fixture(tmp_path, repair=True)
    bundle = tmp_path/'bundle.json'
    freeze_current(source, plan, ds, refs, [REUSE_IDS[0]], bundle)
    source.unlink(); plan.unlink()  # Source bytes are embedded, not silently dependent on old absolute paths.
    actual = prepare(bundle, ds, refs)[0]
    assert actual['raw_model_answer'] == 'Original answer.'
    assert actual['response'] == 'Rendered #12345678.'
    assert actual['source_ids'] == ['12345678']
    assert '99999999' not in actual['source_ids']
    assert actual['executed_tool_calls'] == original['cases'][0]['result']['tool_calls']
    assert actual['citation_repair']['status'] == 'succeeded'
    assert readiness(actual, 'answer_correctness') == 'missing_reference'
    with pytest.raises(ValueError): prepare(bundle, ds, refs, ['supplementary_case'])


@pytest.mark.parametrize('field', ['question', 'raw', 'tool_result', 'tool_arguments', 'metadata', 'citations', 'repair'])
def test_http_provenance_rejects_changes(tmp_path, field):
    source, plan, ds, refs, cap = current_fixture(tmp_path, repair=True)
    case = cap['cases'][0]; request = cap['api_accounting']['requests'][0]['request_body']
    if field == 'question': case['question'] += ' edited'
    elif field == 'raw': case['result']['raw_model_answer'] = 'edited'
    elif field == 'tool_result': case['result']['tool_calls'][0]['result']['rows'][0]['excerpt'] = 'edited'
    elif field == 'tool_arguments': case['result']['tool_calls'][0]['arguments']['top_k'] = 10
    elif field == 'metadata': request['temperature'] = .9
    elif field == 'citations': case['final_cited_ids'] = []
    else: case['result']['citation_repair']['answer'] = 'edited'
    with pytest.raises(ValueError): prepare_current(cap, json.loads(ds.read_text()), json.loads(refs.read_text()))


def test_numbered_tool_payload_requires_exact_correspondence_to_logged_excerpt(tmp_path):
    from llm import serialize_tool_result
    _, _, ds, refs, cap = current_fixture(tmp_path)
    call = cap['cases'][0]['result']['tool_calls'][0]
    row = call['result']['rows'][0]
    row['evidence_format'] = 'numbered_sentences'
    message = cap['api_accounting']['requests'][0]['request_body']['messages'][-1]
    message['content'] = serialize_tool_result(call['tool_name'], call['result'])
    dataset, references = json.loads(ds.read_text()), json.loads(refs.read_text())
    case = prepare_current(cap, dataset, references)[0]
    assert case['retrieved_contexts'] == [message['content']]
    assert case['delivered_evidence'][0]['excerpt'] == 'Exact narrative.'
    message['content'] = message['content'].replace('Exact narrative.', 'Altered narrative.')
    with pytest.raises(ValueError, match='Delivered HTTP evidence differs'):
        prepare_current(cap, dataset, references)


def test_missing_reference_and_explicit_ready_id_supported(tmp_path):
    source, plan, ds, refs, cap = current_fixture(tmp_path, cid='year_count')
    actual = prepare_current(cap, json.loads(ds.read_text()), json.loads(refs.read_text()), ['year_count'])
    assert len(actual) == 1 and actual[0]['reference'] == {}
    with pytest.raises(ValueError): prepare_current(cap, json.loads(ds.read_text()), json.loads(refs.read_text()), ['year_count']*2)
    cap['cases'].append(dict(cap['cases'][0], id='fresh_hardship_assistance_experiences'))
    assert len(prepare_current(cap, json.loads(ds.read_text()), json.loads(refs.read_text()))) == 1


def test_embedded_hash_and_source_plan_mismatch(tmp_path):
    source, plan, ds, refs, cap = current_fixture(tmp_path)
    bundle = tmp_path/'bundle.json'; freeze_current(source, plan, ds, refs, [REUSE_IDS[0]], bundle)
    value = json.loads(bundle.read_text()); value['source_capture']['text'] += ' '
    bundle.write_text(json.dumps(value))
    with pytest.raises(ValueError): prepare(bundle, ds, refs)
    plan.write_text(plan.read_text()+' ')
    with pytest.raises(ValueError): freeze_current(source, plan, ds, refs, [REUSE_IDS[0]], tmp_path/'other.json')


def request(i=0, cohere=False):
    if cohere:
        return httpx.Request('POST', 'https://api.cohere.com/v2/rerank', json=dict(model='rerank-v5.0-pro',
            query=str(i), documents=['narrative'], top_n=1, max_tokens_per_doc=30000))
    return httpx.Request('POST', 'https://api.openai.com/v1/chat/completions', json=dict(model=MINI_MODEL,
        temperature=.1, reasoning_effort='none', messages=[dict(role='user', content=str(i))]))


def test_guard_combined_limits_retries_and_no_reruns():
    guard = EndToEndRequestGuard(['a','b'], 3, 2); guard.start_case('a')
    guard._reserve(request(0)); guard._reserve(request(1, True))
    with pytest.raises(RequestGuardStopped, match='Per-case'): guard._reserve(request(2))
    guard = EndToEndRequestGuard(['a','b'], 3, 2); guard.start_case('a'); guard._reserve(request())
    guard.start_case('b'); guard._reserve(request(1, True)); guard._reserve(request(2))
    with pytest.raises(RequestGuardStopped, match='Total'): guard._reserve(request(3, True))
    guard = EndToEndRequestGuard(['a']); guard.start_case('a')
    guard._reserve(request()); guard._reserve(request())
    with pytest.raises(RequestGuardStopped, match='identical'): guard._reserve(request())
    guard = EndToEndRequestGuard(['a']); guard.start_case('a')
    with pytest.raises(RequestGuardStopped, match='reruns'): guard.start_case('a')


def test_guard_real_transport_mock_usage_and_rejected_config():
    def handler(req):
        return httpx.Response(200, json=dict(meta=dict(billed_units=dict(input_tokens=1000))))
    guard = EndToEndRequestGuard(['a']); guard.start_case('a')
    with httpx.Client(transport=httpx.MockTransport(handler)) as client, guard.installed():
        client.send(request(cohere=True))
    assert guard.report()['rerank_requests'] == 1
    assert guard.summary()['total_estimated_usd'] == .00005
    assert guard.records[0]['request_body']['documents'] == ['narrative']
    assert 'response_text' in guard.records[0]
    guard = EndToEndRequestGuard(['a']); guard.start_case('a')
    with httpx.Client(transport=httpx.MockTransport(lambda r:httpx.Response(403))) as client, guard.installed():
        with pytest.raises(RequestGuardStopped): client.send(request(cohere=True))
    assert len(guard.records) == 1
    with pytest.raises(RequestGuardStopped): guard._reserve(request())
    with pytest.raises(ValueError): capture_live(None, None, approved=False)


def test_company_null_blank_ties_and_cutoff():
    rows = [(str(i), '2025-07-01', '', name) for i,name in enumerate([None, '', '  ', 'B', 'A', 'B', 'A', 'C'])]
    assert company_ranking(rows, 2) == [['A',2],['B',2]]
    assert company_ranking(rows, 1) == [['A',2]]


def test_independent_sql_exact_category_and_growth():
    rows = [('1','2025-07-01','Fees or interest','B'), ('2','2025-07-31','Other fees or interest','A'),
            ('3','2025-08-01','Fees or interest','A'), ('4','2025-08-31','fees or interest',None)]
    values, queries = calculate(rows)
    assert values['fees_exact_count'] == [[1]]
    assert values['fees_august_count_and_examples'] == [[1]]
    assert values['monthly_growth'] == [[0.0]]
    assert values['company_ranking'] == [['A',2],['B',1]]
    with pytest.raises(ValueError): calculate(rows + [rows[0]])


def test_sql_numbers_and_rendering_are_independent():
    case = dict(id='july_count', executed_tool_calls=[dict(tool_name='get_complaint_count', result=dict(count=8105))], response='Missing count')
    oracle = dict(expected_rows=[[8105]], absolute_tolerance=0)
    assert sql_comparison(case, oracle)['status'] == 'pass'
    case['executed_tool_calls'][0]['result']['count'] = 8000
    assert sql_comparison(case, oracle)['status'] == 'fail'
    case['executed_tool_calls'][0]['result'] = dict(rows=[dict(unknown=1, other=2)])
    assert sql_comparison(case, oracle)['status'] == 'unassessed'


def test_failure_pattern_unique_denominators_and_review_requirements():
    cases = [dict(id=cid, checks={d:dict(status='unassessed') for d in DIMENSIONS}) for cid in ('a','b','c','d')]
    for i, status in enumerate(('fail','pass','uncertain','unassessed')):
        cases[i]['checks']['citation_support'] = dict(status=status, assessed_by='reviewer', evidence=['claim quote/source mismatch'],
            severity='high', likely_stage='citation')
    review = dict(cohort='fixture', cases=cases)
    got = summarize_review(review)['patterns']['citation_support']
    assert got['fraction'] == '1/2' and got['uncertain_ids'] == ['c'] and got['unassessed_ids'] == ['d']
    assert summarize_review(review)['patterns']['factual_support']['rate'] is None
    cases[0]['checks']['citation_support']['evidence'] = []
    with pytest.raises(ValueError): summarize_review(review)
    with pytest.raises(ValueError): summarize_review(dict(cohort='fixture',cases=[cases[0],cases[0]]))


def test_company_result_requires_correct_order_and_exact_five():
    oracle = dict(expected_rows=[['A',3],['B',3]], absolute_tolerance=0)
    case = dict(id='company_ranking', executed_tool_calls=[dict(tool_name='query_complaints',
        result=dict(rows=[dict(company='B',complaint_count=3),dict(company='A',complaint_count=3)]))])
    assert sql_comparison(case,oracle)['status']=='fail'
    case['executed_tool_calls'][0]['result']['rows'].reverse()
    assert sql_comparison(case,oracle)['status']=='pass'
    case['executed_tool_calls'][0]['result']['rows'].append(dict(company='C',complaint_count=1))
    assert sql_comparison(case,oracle)['status']=='fail'


def test_frozen_original_dataset_case_selection():
    from evaluation.schema import load_dataset
    from evaluation.tool_calling.run import select_cases
    cases = select_cases(load_dataset())
    ids = {c.id for c in cases}
    assert len(cases) == 22
    assert set(REUSE_IDS) <= ids and len(ids - set(REUSE_IDS)) == 20
    assert 'fresh_hardship_assistance_experiences' not in ids
    assert 'fresh_credit_reporting_experiences' not in ids
    assert len([c for c in cases if c.category in ('combined','sql_only')]) == 13


def test_legacy_adapter_explicit_id_beyond_original_ragas_subset(tmp_path):
    # Legacy format stays usable, but no longer restricts imports to ten old pilot IDs.
    cid = 'year_count'; question='A legacy question'
    ds=tmp_path/'d.json';ds.write_text(json.dumps(dict(scope=dict(revision='r'),cases=[dict(id=cid,question=question,review_status='ready')])))
    refs=tmp_path/'r.json';refs.write_text(json.dumps(dict(dataset_sha256=sha256(ds),cases=[])))
    saved=dict(executed_tool_calls=[dict(tool_name='get_complaint_count',result=dict(count=89978))],raw_model_answer='Raw',final_answer='89978',execution_error=None,answer_validation_errors=[])
    original=tmp_path/'original.json';original.write_text(json.dumps(dict(cases=[dict(id=cid,**saved)])))
    trace=tmp_path/'trace.json';trace.write_text(json.dumps(dict(dataset_sha256=sha256(ds),dataset_revision='r',
        sources=[dict(path=str(original),sha256=sha256(original))],cases=[dict(id=cid,question=question,source_report=str(original),trace=saved)])))
    result=prepare(trace,ds,refs,[cid])[0]
    assert result['response']=='89978' and result['reference']=={}
    assert readiness(result,'answer_correctness')=='missing_reference'


def test_twenty_case_runner_with_mock_transport_never_reruns_reused_cases(tmp_path, monkeypatch):
    import evaluation.answer_audit as audit
    import dataset as app_dataset
    import tool_calling
    from evaluation.schema import DEFAULT_DATASET, load_dataset
    from evaluation.tool_calling.run import select_cases
    definitions = select_cases(load_dataset())
    candidates=[dict(id=c.id,question=c.question,category=c.category) for c in definitions if c.id not in REUSE_IDS]
    root=tmp_path/'repo';(root/'data/processed/chroma_db').mkdir(parents=True)
    frozen=root/'data/processed/chroma_db/sentinel';frozen.write_text('unchanged')
    cfg=dict(outer_model=MINI_MODEL,temperature=.1,reasoning_effort='none')
    plan=dict(cases=candidates,dataset_path=str(DEFAULT_DATASET),configuration=cfg,
        protected_sha256={str(frozen):sha256(frozen)},limits=dict(total_http_attempts=100,
        per_case_http_attempts=7,identical_request_attempts=2,citation_repairs_per_case=1,new_case_runs=20))
    p=tmp_path/'plan.json';p.write_text(json.dumps(plan));out=tmp_path/'capture.json'
    monkeypatch.setattr(audit,'ROOT',root)
    monkeypatch.setattr(audit,'configuration',lambda:(cfg,True))
    monkeypatch.setattr(audit,'verify_live_dataset',lambda d:None)
    monkeypatch.setattr(app_dataset,'dataset_version',lambda:load_dataset().scope.revision)
    seen=[]
    def handler(req):
        body=json.loads(req.content);seen.append(body)
        return httpx.Response(200,json=dict(choices=[dict(message=dict(role='assistant',content='A saved answer.'))],
            usage=dict(prompt_tokens=100,completion_tokens=10,total_tokens=110)))
    class Agent:
        model=MINI_MODEL
        text_sql=SimpleNamespace(model='gpt-4o-mini')
        def ask(self,question,on_tool_selection):
            with httpx.Client(transport=httpx.MockTransport(handler)) as client:
                response=client.post('https://api.openai.com/v1/chat/completions',json=dict(model=self.model,
                    temperature=.1,reasoning_effort='none',messages=[dict(role='user',content=question)]))
            message=response.json()['choices'][0]['message']
            on_tool_selection(SimpleNamespace(model_dump=lambda:message))
            return dict(question=question,tool_calls=[],raw_model_answer=message['content'],
                final_answer=message['content'],citation_repair=None,validation_errors=[])
    monkeypatch.setattr(tool_calling,'ComplaintToolAgent',Agent)
    report=capture_live(p,out,approved=True)  # Mock transport only; socket calls are forbidden.
    assert report['status']=='complete' and report['protected_sources_unchanged']
    assert len(seen)==len(report['cases'])==20
    assert not set(REUSE_IDS)&{c['id'] for c in report['cases']}
    assert report['api_accounting']['summary']['outbound_requests']==20
    assert frozen.read_text()=='unchanged'
    with pytest.raises(FileExistsError):capture_live(p,out,approved=True)
    assert len(seen)==20

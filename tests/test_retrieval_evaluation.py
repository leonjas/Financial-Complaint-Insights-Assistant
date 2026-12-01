"""Offline retrieval-evaluation preparation and installed Ragas contract checks."""
import asyncio
import json
import math
import os

os.environ['RAGAS_DO_NOT_TRACK'] = 'true'

import pytest
from ragas import SingleTurnSample
from ragas.metrics import IDBasedContextPrecision, LLMContextPrecisionWithReference
from ragas.metrics._context_precision import Verification

from evaluation.retrieval_quality.prepare import (
    CASE_IDS, build_review_pool, metadata_diagnostic, reviewed_reference_ids, sha256,
)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError('Network access is forbidden in retrieval preparation tests.')
    monkeypatch.setattr('socket.socket.connect', blocked)
    monkeypatch.setattr('httpx.Client.send', blocked)
    monkeypatch.setattr('httpx.AsyncClient.send', blocked)
    monkeypatch.setattr('requests.sessions.Session.request', blocked)


@pytest.fixture
def saved_files(tmp_path):
    arguments = {'question': 'Describe payment problems.', 'product': 'Credit card',
                 'company': 'BANK', 'start_date': '2025-07-01', 'end_date': '2025-07-31'}
    rows = [dict(complaint_id=str(i), excerpt=text, date_received='2025-07-31',
                 product='Credit card', company='BANK', issue='Payments', sub_issue='Late',
                 evidence_status='complete_narrative', excerpt_start=0, excerpt_end=len(text),
                 original_char_count=len(text)) for i, text in [(2, 'Second ID first.'), (1, 'First ID second.')]]
    dataset = {'dataset_id': 'synthetic', 'cases': [
        dict(id=i, question=arguments['question'], review_status='ready', category='rag_only',
             reference_context_ids=['999'], expected_tool_calls=[
                 {'name': 'retrieve_complaint_narratives', 'arguments': arguments}]) for i in CASE_IDS]}
    data_path, trace_path = tmp_path / 'data.json', tmp_path / 'trace.json'
    data_path.write_text(json.dumps(dataset))
    report = {'dataset_sha256': sha256(data_path.read_bytes()), 'dataset_revision': 'synthetic', 'cases': [
        dict(id=i, question=arguments['question'], source_report='synthetic', trace={
            'final_answer': 'Cites 999; must never become relevance ground truth.',
            'executed_tool_calls': [{'tool_name': 'retrieve_complaint_narratives',
                'arguments': arguments, 'result': {'status': 'ok', 'filters': arguments, 'rows': rows}}]})
        for i in CASE_IDS]}
    trace_path.write_text(json.dumps(report))
    return data_path, trace_path


def test_preparation_preserves_text_ids_order_and_leaves_labels_unreviewed(saved_files):
    pool = build_review_pool(*saved_files)
    c = pool['cases'][0]
    assert [x['complaint_id'] for x in c['candidates']] == ['2', '1']
    assert [x['saved_row']['excerpt'] for x in c['candidates']] == ['Second ID first.', 'First ID second.']
    assert all(x['relevance'] is None for x in c['candidates'])
    assert c['reference_answer'] is None
    assert c['legacy_seed_ids_not_ground_truth'] == ['999']
    assert c['metadata_diagnostic']['status'] == 'pass'
    with pytest.raises(ValueError, match='reviewed relevance'):
        reviewed_reference_ids(c)


def test_only_reviewed_positive_ids_become_references(saved_files):
    c = build_review_pool(*saved_files)['cases'][0]
    for index, candidate in enumerate(c['candidates']):
        candidate.update(relevance=index == 0, reason='Human reason.', reviewed_by='Reviewer', reviewed_at='2026-11-12')
    assert reviewed_reference_ids(c) == ['2']
    c['candidates'][1]['relevance'] = None
    with pytest.raises(ValueError):
        reviewed_reference_ids(c)


@pytest.mark.parametrize('field,value', [('company', 'OTHER'), ('product', 'Mortgage'),
    ('issue', 'Other'), ('sub_issue', 'Other'), ('date_received', '2025-08-01'), ('date_received', None)])
def test_metadata_mismatch_is_separate_from_relevance(field, value):
    expected = dict(company='BANK', product='Credit card', issue='Payments', sub_issue='Late',
                    start_date='2025-07-01', end_date='2025-07-31')
    row = dict(expected, date_received='2025-07-01')
    row[field] = value
    assert metadata_diagnostic(expected, expected, expected, [row])['status'] == 'fail'


def test_extra_filter_and_inclusive_date_boundaries():
    expected = {'start_date': '2025-07-01', 'end_date': '2025-07-31'}
    rows = [{'date_received': d} for d in expected.values()]
    assert metadata_diagnostic(expected, expected, expected, rows)['status'] == 'pass'
    assert metadata_diagnostic(expected, dict(expected, company='BANK'), expected, rows)['status'] == 'fail'


@pytest.mark.parametrize('corruption', ['dataset_hash', 'duplicate_id', 'missing_text', 'wrong_length'])
def test_corrupt_trace_is_rejected(saved_files, corruption):
    data_path, trace_path = saved_files
    report = json.loads(trace_path.read_text())
    rows = report['cases'][0]['trace']['executed_tool_calls'][0]['result']['rows']
    if corruption == 'dataset_hash':
        report['dataset_sha256'] = 'incorrect'
    elif corruption == 'duplicate_id':
        rows[1]['complaint_id'] = rows[0]['complaint_id']
    elif corruption == 'missing_text':
        rows[0]['excerpt'] = ''
    else:
        rows[0]['original_char_count'] += 1
    trace_path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        build_review_pool(data_path, trace_path)


def test_retrieval_failure_stays_visible(saved_files):
    data_path, trace_path = saved_files
    report = json.loads(trace_path.read_text())
    result = report['cases'][0]['trace']['executed_tool_calls'][0]['result']
    result.update(status='error', rows=[])
    trace_path.write_text(json.dumps(report))
    case = build_review_pool(data_path, trace_path)['cases'][0]
    assert case['recorded_status'] == 'error'
    with pytest.raises(ValueError, match='No recorded contexts'):
        reviewed_reference_ids(case)


def test_ragas_id_precision_is_order_independent_and_empty_is_undefined():
    metric = IDBasedContextPrecision()
    for ids in (['a', 'b'], ['b', 'a']):
        sample = SingleTurnSample(retrieved_context_ids=ids, reference_context_ids=['a'])
        assert asyncio.run(metric.single_turn_ascore(sample)) == 0.5
    assert math.isnan(asyncio.run(metric.single_turn_ascore(
        SingleTurnSample(retrieved_context_ids=[], reference_context_ids=['a']))))


def test_ragas_reference_metric_uses_reference_and_preserves_rank(monkeypatch):
    metric = LLMContextPrecisionWithReference(llm=object())
    seen = []
    async def mock_judgment(*, data, **kwargs):
        seen.append(data)
        return [Verification(reason='Synthetic verdict, no LLM.', verdict=int(data.context == 'useful'))]
    monkeypatch.setattr(type(metric.context_precision_prompt), 'generate_multiple',
                        lambda self, **kwargs: mock_judgment(**kwargs))
    def score(contexts):
        return asyncio.run(metric.single_turn_ascore(SingleTurnSample(
            user_input='Independent information need', retrieved_contexts=contexts,
            reference='Independent reference', response='Application answer must be ignored')))
    assert score(['useful', 'irrelevant']) == pytest.approx(1.0)
    assert score(['irrelevant', 'useful']) == pytest.approx(0.5)
    assert score(['irrelevant']) == 0.0
    assert all(x.answer == 'Independent reference' for x in seen)
    assert [x.context for x in seen[:2]] == ['useful', 'irrelevant']


# Live-runner integration uses the real Ragas/OpenAI adapters with MockTransport only.
import httpx
from openai import OpenAI
from evaluation.request_guard import MINI_MODEL, RequestGuard, RequestGuardStopped
from evaluation.retrieval_quality.run import (
    SCENARIO_CRITERIA, make_judge, make_metric, score_case, validate_pool, run,
)

_ORIGINAL_HTTPX_SEND = httpx.Client.send


def mock_judge_response(verdict=1, status=200):
    if status != 200:
        return httpx.Response(status, json={'error': {'message': 'synthetic rejection'}})
    return httpx.Response(200, json={'id': 'synthetic', 'object': 'chat.completion',
        'created': 0, 'model': MINI_MODEL, 'choices': [{'index': 0,
        'message': {'role': 'assistant', 'content': json.dumps({'reason': 'Synthetic reason.', 'verdict': verdict})},
        'finish_reason': 'stop'}], 'usage': {'prompt_tokens': 100, 'completion_tokens': 20,
        'total_tokens': 120, 'prompt_tokens_details': {'cached_tokens': 10}}})


def test_real_ragas_adapter_callbacks_parameters_and_usage(saved_files, monkeypatch):
    monkeypatch.setattr(httpx.Client, 'send', _ORIGINAL_HTTPX_SEND)
    case = build_review_pool(*saved_files)['cases'][0]
    case['reference_answer'] = 'Independent synthetic reference.'
    sent = []
    def transport(request):
        body = json.loads(request.content); sent.append(body)
        assert body['model'] == MINI_MODEL
        assert body['reasoning_effort'] == 'none'
        assert body['temperature'] == body['top_p'] == 0.1
        assert body['max_completion_tokens'] == 512 and 'max_tokens' not in body
        assert request.url.path == '/v1/chat/completions'
        assert 'Independent synthetic reference.' in body['messages'][-1]['content']
        return mock_judge_response(0 if len(sent) == 1 else 1)
    guard = RequestGuard(100, 12, MINI_MODEL); guard.start_case(case['id'])
    result = {'verdicts': []}
    with OpenAI(api_key='test', max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(transport))) as client, guard.installed():
        metric = LLMContextPrecisionWithReference(llm=make_judge(client))
        assert metric.context_precision_prompt.to_string() == LLMContextPrecisionWithReference().context_precision_prompt.to_string()
        score = asyncio.run(score_case(case, metric, result, lambda: None))
    assert score == pytest.approx(0.5)
    assert [v['complaint_id'] for v in result['verdicts']] == ['2', '1']
    assert [v['verdict'] for v in result['verdicts']] == [0, 1]
    assert guard.summary()['outbound_requests'] == 2
    assert guard.summary()['reported_tokens']['total_tokens'] == 240


@pytest.mark.parametrize('failure,total,per_case,status', [
    ('total',1,12,200), ('per_case',100,1,200), ('rejected',100,12,400)])
def test_real_adapter_guard_stops_without_fallback(saved_files, monkeypatch, failure,total,per_case,status):
    monkeypatch.setattr(httpx.Client, 'send', _ORIGINAL_HTTPX_SEND)
    case = build_review_pool(*saved_files)['cases'][0]; case['reference_answer'] = 'Reference.'
    sent = []
    def transport(request):
        sent.append(request); return mock_judge_response(status=status)
    guard = RequestGuard(total,per_case,MINI_MODEL); guard.start_case(case['id'])
    with OpenAI(api_key='test',max_retries=0,http_client=httpx.Client(transport=httpx.MockTransport(transport))) as client, guard.installed():
        with pytest.raises(RequestGuardStopped):
            asyncio.run(score_case(case, LLMContextPrecisionWithReference(llm=make_judge(client)),
                                   {'verdicts': []}, lambda: None))
    assert len(sent) == len(guard.records) == 1


def test_runner_refuses_unapproved_or_edited_sources(saved_files):
    pool = build_review_pool(*saved_files)
    pool['id_evaluation_case_ids'] = []
    with pytest.raises(ValueError, match='approval'):
        validate_pool(pool, *saved_files)
    for case in pool['cases']:
        case.update(reference_answer='Independent reference.',reference_reviewed_by='Human',reference_reviewed_at='2026-11-12')
    validate_pool(pool, *saved_files)
    pool['cases'][0]['candidates'][0]['saved_row']['excerpt'] = 'Changed.'
    with pytest.raises(ValueError, match='Edited saved context'):
        validate_pool(pool, *saved_files)


@pytest.mark.parametrize('llm_only',[False,True])
def test_runner_preserves_separate_scores_checkpoints_and_refuses_overwrite(saved_files,tmp_path,monkeypatch,llm_only):
    monkeypatch.setattr(httpx.Client, 'send', _ORIGINAL_HTTPX_SEND)
    pool = build_review_pool(*saved_files); pool['id_evaluation_case_ids'] = [pool['cases'][0]['id']]
    for case in pool['cases']:
        case.update(reference_answer='Independent reference.',reference_reviewed_by='Human',reference_reviewed_at='2026-11-12')
        for i, candidate in enumerate(case['candidates']):
            candidate.update(relevance=i==0,reason='Reviewed reason.',reviewed_by='Human',reviewed_at='2026-11-12')
    path=tmp_path/'pool.json'; path.write_text(json.dumps(pool)); output=tmp_path/'result.json'
    if llm_only:
        async def forbidden(*args,**kwargs):
            pytest.fail('LLM-only execution must not calculate the ID metric.')
        monkeypatch.setattr(IDBasedContextPrecision,'single_turn_ascore',forbidden)
    guard=RequestGuard(100,12,MINI_MODEL)
    with OpenAI(api_key='test',max_retries=0,http_client=httpx.Client(transport=httpx.MockTransport(lambda r: mock_judge_response()))) as client:
        report=asyncio.run(run(path,output,client,guard,*saved_files,llm_only=llm_only))
        before=output.read_bytes()
        with pytest.raises(FileExistsError):
            asyncio.run(run(path,output,client,guard,*saved_files,llm_only=llm_only))
    assert output.read_bytes()==before
    assert report['status']=='complete'
    assert report['summary']['llm_context_precision']['completed_cases']==10
    assert report['summary']['llm_context_precision']['mean']==pytest.approx(1)
    if llm_only:
        assert report['metrics']==['LLMContextPrecisionWithReference']
        assert 'id_context_precision' not in report['summary']
        assert all(c['id_context_precision'] is None for c in report['cases'])
    else:
        assert report['summary']['id_context_precision']=={'completed_cases':1,'expected_cases':1,'mean':0.5}
    assert report['calibration']['false_positives_against_reviewed_labels']==1
    assert report['request_guard']['summary']['outbound_requests']==20


from evaluation.retrieval_quality.prepare import METADATA_CONTEXT, judge_context, reference_draft


def test_metadata_context_preserves_text_and_excludes_review_information(saved_files):
    candidate = build_review_pool(*saved_files)['cases'][0]['candidates'][0]
    candidate.update(relevance=True, reason='PRIVATE_REVIEW_MARKER', complaint_id='98765432')
    candidate['saved_row']['complaint_id'] = '98765432'
    text = judge_context(candidate, METADATA_CONTEXT)
    assert text.endswith('\n\nOriginal complaint narrative:\nSecond ID first.')
    for field in ('company', 'product', 'date_received', 'issue', 'sub_issue'):
        assert json.dumps(candidate['saved_row'][field]) in text
    assert 'complaint_id' not in text and '98765432' not in text
    assert candidate['complaint_id'] == '98765432'
    assert 'receipt date' in text and 'not necessarily' in text
    assert 'PRIVATE_REVIEW_MARKER' not in text and 'returned_rank' not in text
    assert judge_context(candidate) == candidate['saved_row']['excerpt']
    with pytest.raises(ValueError, match='Unknown'):
        judge_context(candidate, 'unapproved_format')


def test_metadata_format_needs_approval_and_matching_saved_metadata(saved_files):
    pool = build_review_pool(*saved_files)
    pool.update(id_evaluation_case_ids=[], context_format=METADATA_CONTEXT)
    for case in pool['cases']:
        case.update(reference_answer='Draft',reference_reviewed_by='Human',reference_reviewed_at='2026-11-12')
    validate_pool(pool, *saved_files, require_approval=False)
    with pytest.raises(ValueError, match='explicit approval'):
        validate_pool(pool, *saved_files)
    pool['approval'] = dict(status='approved',approved_by='User',approved_at='2026-11-12')
    validate_pool(pool, *saved_files)
    pool['cases'][0]['candidates'][0]['saved_row']['company'] = 'EDITED'
    with pytest.raises(ValueError, match='Edited saved context'):
        validate_pool(pool, *saved_files)


@pytest.mark.parametrize('criteria', ['standard', 'scenario_v1'])
def test_real_ragas_metadata_input_keeps_order_reference_and_selected_instruction(saved_files, monkeypatch, criteria):
    monkeypatch.setattr(httpx.Client, 'send', _ORIGINAL_HTTPX_SEND)
    case = build_review_pool(*saved_files)['cases'][0]
    case['category'] = 'combined'
    case['question'] = 'How many and what problems?'
    case['reference_answer'] = 'Independent answer for this qualitative need.'
    contexts = [judge_context(c, METADATA_CONTEXT) for c in case['candidates']]
    sent = []
    def transport(request):
        body = json.loads(request.content)
        content = body['messages'][-1]['content']
        # Instructor serializes the standard Ragas QAC input with JSON escapes.
        assert json.dumps(contexts[len(sent)], ensure_ascii=False)[1:-1] in content
        assert case['reference_answer'] in content
        assert 'complaint_id' not in content and 'returned_rank' not in content
        assert (SCENARIO_CRITERIA in content) == (criteria == 'scenario_v1')
        assert body['model'] == MINI_MODEL and body['reasoning_effort'] == 'none'
        assert body['temperature'] == body['top_p'] == 0.1
        assert body['max_completion_tokens'] == 512
        assert case['question'] not in content  # SQL count is outside this metric.
        assert case['retrieval_information_need'] in content
        sent.append(body)
        return mock_judge_response(int(len(sent)==1))
    result={'verdicts':[]};guard=RequestGuard(100,12,MINI_MODEL);guard.start_case(case['id'])
    with OpenAI(api_key='test',max_retries=0,http_client=httpx.Client(transport=httpx.MockTransport(transport))) as client,guard.installed():
        metric=make_metric(make_judge(client), criteria)
        score=asyncio.run(score_case(case,metric,result,lambda:None,METADATA_CONTEXT))
    assert score==pytest.approx(1)
    assert [v['complaint_id'] for v in result['verdicts']]==['2','1']
    assert [v['judge_context_sha256'] for v in result['verdicts']]==[sha256(x.encode()) for x in contexts]


def test_independent_sampling_excludes_evaluated_ids_and_ignores_judge_scores(saved_files,tmp_path):
    import csv
    pool=build_review_pool(*saved_files)
    case=next(c for c in pool['cases'] if c['id']=='chase_august_examples')
    case.update(reference_answer='Original',reference_sources=[])
    pool['cases']=[case]
    fields=['Complaint ID','Consumer complaint narrative','Date received','Product','Company','Issue','Sub-issue']
    rows=[[cid,'Independent source narrative with enough text.','07/05/2025','Credit card','BANK',issue,'Sub']
          for cid,issue in [('2','A'),('100001','A'),('100002','A'),('100003','B')]]
    raw=tmp_path/'raw';raw.mkdir();path=raw/'source.csv'
    def write(values):
        with path.open('w',newline='') as f:
            w=csv.writer(f);w.writerow(fields);w.writerows(values)
    before=json.dumps(pool,sort_keys=True)
    write(rows);first=reference_draft(pool,raw)
    write(list(reversed(rows)));second=reference_draft(pool,raw)
    selected=lambda p:[s['complaint_id'] for s in p['cases'][0]['additional_reference_candidates']]
    assert selected(first)==selected(second) and len(selected(first))==2 and '2' not in selected(first)
    assert json.dumps(pool,sort_keys=True)==before
    assert first['approval']['status']=='pending' and first['cases'][0]['reference_answer'] is None
    assert first['cases'][0]['previous_reference_answer']=='Original'
    assert first['cases'][0]['candidates']==case['candidates']


def test_draft_cli_preflight_never_constructs_client(monkeypatch,tmp_path,capsys):
    import evaluation.retrieval_quality.run as runner
    pool={'status':'draft','context_format':METADATA_CONTEXT,'cases':[{'candidates':[{}]}]}
    path=tmp_path/'draft.json';path.write_text(json.dumps(pool))
    monkeypatch.setattr('sys.argv',['run','--pool',str(path),'--judge-criteria','scenario_v1'])
    monkeypatch.setattr(runner,'validate_pool',lambda *args,**kwargs:None)
    def forbidden(*args,**kwargs):pytest.fail('Offline preflight constructed an API client.')
    monkeypatch.setattr(runner,'OpenAI',forbidden)
    runner.main()
    assert 'No API calls' in capsys.readouterr().out


def consistency_pool(saved_files):
    pool = build_review_pool(*saved_files)
    pool.update(id_evaluation_case_ids=[], context_format=METADATA_CONTEXT)
    case = pool['cases'][0]
    case['reference_answer'] = 'Independently reviewed reference.'
    pool['judge_consistency_review'] = dict(
        approval=dict(status='approved',approved_by='Reviewer',approved_at='2026-11-12'),
        pairs=[dict(case_id=case['id'],complaint_id=c['complaint_id'],returned_rank=c['returned_rank'],
                    proposed_usefulness='useful' if i == 0 else 'not_useful')
               for i,c in enumerate(case['candidates'])],
        excluded_pairs=[dict(case_id=pool['cases'][1]['id'],complaint_id='2',proposed_usefulness='uncertain')])
    return pool


@pytest.mark.parametrize('change', ['unapproved','uncertain','excluded','duplicate','rank'])
def test_consistency_selection_rejects_unapproved_or_ambiguous_pairs(saved_files,change):
    from evaluation.retrieval_quality.run import consistency_cases
    pool=consistency_pool(saved_files);review=pool['judge_consistency_review'];pair=review['pairs'][0]
    if change=='unapproved':review['approval']['status']='pending'
    elif change=='uncertain':pair['proposed_usefulness']='uncertain'
    elif change=='excluded':review['excluded_pairs'].append(dict(pair))
    elif change=='duplicate':review['pairs'].append(dict(pair))
    else:pair['returned_rank']=99
    with pytest.raises(ValueError):consistency_cases(pool)


@pytest.mark.parametrize('per_case,expected_requests,expected_status', [(3,2,'complete'),(1,1,'stopped')])
@pytest.mark.parametrize('criteria', ['standard', 'scenario_v1'])
def test_consistency_run_only_selected_pairs_preserves_usage_and_omits_ranking_score(
        saved_files,tmp_path,monkeypatch,per_case,expected_requests,expected_status,criteria):
    monkeypatch.setattr(httpx.Client,'send',_ORIGINAL_HTTPX_SEND)
    pool=consistency_pool(saved_files);path=tmp_path/'pool.json';path.write_text(json.dumps(pool))
    output=tmp_path/'result.json';sent=[]
    def transport(request):
        sent.append(json.loads(request.content))
        assert 'complaint_id' not in sent[-1]['messages'][-1]['content']
        return mock_judge_response(1 if len(sent)==1 else 0)
    guard=RequestGuard(12,per_case,MINI_MODEL)
    with OpenAI(api_key='test',max_retries=0,http_client=httpx.Client(transport=httpx.MockTransport(transport))) as client:
        report=asyncio.run(run(path,output,client,guard,*saved_files,consistency=True,judge_criteria=criteria))
        before=output.read_bytes()
        with pytest.raises(FileExistsError):
            asyncio.run(run(path,output,client,guard,*saved_files,consistency=True))
    assert output.read_bytes()==before
    assert report['status']==expected_status and len(sent)==expected_requests
    assert report['judge_criteria']==criteria
    assert report['ragas_prompt_sha256']==sha256(report['ragas_prompt'].encode())
    assert (SCENARIO_CRITERIA in report['ragas_prompt']) == (criteria == 'scenario_v1')
    assert len(report['cases'])==2 and report['summary']['expected_pairs']==2
    complete=[r for r in report['cases'] if r['status']=='complete']
    assert report['summary']['agreements']==len(complete)==expected_requests
    assert [r['verdicts'][0]['returned_rank'] for r in complete]==list(range(1,expected_requests+1))
    assert all(r['usage']['outbound_requests']==1 for r in complete)
    assert all('llm_context_precision' not in r and 'id_context_precision' not in r for r in report['cases'])
    assert 'calibration' not in report
    assert report['request_guard']['summary']['outbound_requests']==expected_requests
    # Approval of this subset does not authorize a full evaluation.
    with pytest.raises(ValueError,match='explicit approval'):validate_pool(pool,*saved_files)


def test_custom_criteria_preserve_stock_examples_schema_and_metric_implementation():
    stock=make_metric();custom=make_metric(judge_criteria='scenario_v1')
    original=stock.context_precision_prompt;changed=custom.context_precision_prompt
    assert type(custom) is LLMContextPrecisionWithReference
    assert type(changed) is type(original)
    assert changed.instruction == original.instruction+'\n\n'+SCENARIO_CRITERIA
    assert changed.examples == original.examples
    assert changed.input_model is original.input_model and changed.output_model is original.output_model
    assert custom._required_columns == stock._required_columns
    assert custom._calculate_average_precision.__func__ is stock._calculate_average_precision.__func__
    assert changed.to_string().replace('\n\n'+SCENARIO_CRITERIA,'',1)==original.to_string()
    assert make_metric().context_precision_prompt.to_string()==original.to_string()
    with pytest.raises(ValueError,match='Unknown judge criteria'):
        make_metric(judge_criteria='invalid')


@pytest.mark.parametrize('verdicts,expected', [([1,0],1),([0,1],0.5),([1,0,1],5/6),([0,0],0),([1,1],1)])
def test_custom_criteria_keep_ragas_average_precision_for_mocked_verdicts(monkeypatch,verdicts,expected):
    # Fixed synthetic judgments verify wiring/math, not actual model understanding.
    scores=[]
    for criteria in ('standard','scenario_v1'):
        metric=make_metric(object(),criteria);seen=[]
        async def mock_judgment(*,data,**kwargs):
            seen.append(data)
            return [Verification(reason='Fixed synthetic judgment.',verdict=verdicts[int(data.context)])]
        monkeypatch.setattr(type(metric.context_precision_prompt),'generate_multiple',
                            lambda self,**kwargs:mock_judgment(**kwargs))
        sample=SingleTurnSample(user_input='Describe support delays after service termination.',
                               reference='Consumers report delayed refunds and repeated support contacts.',
                               retrieved_contexts=[str(i) for i in range(len(verdicts))])
        scores.append(asyncio.run(metric.single_turn_ascore(sample)))
        assert [x.context for x in seen]==sample.retrieved_contexts
        assert all(x.question==sample.user_input and x.answer==sample.reference for x in seen)
    assert scores[0]==pytest.approx(expected) and scores[1]==pytest.approx(scores[0])

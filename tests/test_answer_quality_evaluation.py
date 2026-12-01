"""No network: actual Ragas formulas with mocked decisions/embedding responses."""
import asyncio
import copy
import json
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
from openai import AsyncOpenAI
import pytest

from evaluation.answer_quality import (make_metric,prepare,readiness,run,score_case,sha256,summarize)
from evaluation.request_guard import MINI_MODEL,RequestGuard,RequestGuardStopped


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def reject(*args,**kwargs):raise AssertionError('Real network forbidden')
    monkeypatch.setattr('socket.socket.connect',reject)
    monkeypatch.setattr('socket.socket.connect_ex',reject)
    monkeypatch.setattr('socket.create_connection',reject)


def sample():
    return dict(id='july_count',user_input='How many, and what happened?',response='8105 complaints. A fee was charged.',
        raw_model_answer='A fee was charged.',retrieved_contexts=['{"count":8105}','{"excerpt":"A fee was charged."}'],
        source_ids=['12345678'],execution_error=None,answer_validation_errors=[],
        reference=dict(answer='8105 complaints. A fee was charged.',sources=[{'verified':'fixture'}],
            review=dict(status='approved',reviewed_by='fixture only',reviewed_at='2026-01-01')))


def fixture_files(tmp_path):
    c=sample();row=dict(complaint_id='12345678',excerpt='Full original text.\n $35',
        excerpt_start=0,excerpt_end=24,original_char_count=24,evidence_status='complete_narrative')
    row['excerpt_end']=row['original_char_count']=len(row['excerpt'])
    saved=dict(executed_tool_calls=[dict(tool_name='get_complaint_count',result={'count':8105}),
        dict(tool_name='retrieve_complaint_narratives',result={'rows':[row],'warnings':[{'omitted_complaint_ids':['99999999']} ]})],
        raw_model_answer=c['raw_model_answer'],final_answer=c['response'],execution_error=None,answer_validation_errors=[])
    def write(name,data):
        p=tmp_path/name;p.write_text(json.dumps(data));return p
    ds=write('dataset.json',{'scope':{'revision':'fixture'},'cases':[{'id':c['id'],'question':c['user_input'],'review_status':'ready'}]})
    source=write('original.json',{'cases':[dict(id=c['id'],**saved)]})
    trace=write('trace.json',{'dataset_sha256':sha256(ds),'dataset_revision':'fixture','sources':[{'path':str(source),'sha256':sha256(source)}],
        'cases':[{'id':c['id'],'question':c['user_input'],'source_report':str(source),'trace':saved}]})
    refs=write('refs.json',{'dataset_sha256':sha256(ds),'cases':[dict(c['reference'],id=c['id'],question=c['user_input'])]})
    return trace,ds,refs,saved


def test_exact_logged_evidence_sql_and_narrative_mapping(tmp_path):
    trace,ds,refs,saved=fixture_files(tmp_path)
    got=prepare(trace,ds,refs,['july_count'])[0]
    assert got['response']==sample()['response'] and got['raw_model_answer']==sample()['raw_model_answer']
    assert got['retrieved_contexts']==[json.dumps(x['result'],ensure_ascii=False) for x in saved['executed_tool_calls']]
    assert got['source_ids']==['12345678']  # Omitted IDs are warnings, never evidence records.


@pytest.mark.parametrize('target',['question','final_answer','excerpt','dataset','source'])
def test_modified_trace_or_provenance_is_rejected(tmp_path,target):
    trace,ds,refs,saved=fixture_files(tmp_path)
    t=json.loads(trace.read_text())
    if target=='question':t['cases'][0]['question']='Different'
    elif target=='final_answer':t['cases'][0]['trace']['final_answer']='Edited'
    elif target=='excerpt':t['cases'][0]['trace']['executed_tool_calls'][1]['result']['rows'][0]['excerpt']='Edited'
    elif target=='dataset':ds.write_text(ds.read_text()+' ')
    else:Path(t['sources'][0]['path']).write_text('{}')
    trace.write_text(json.dumps(t))
    with pytest.raises(ValueError):prepare(trace,ds,refs,['july_count'])


@pytest.mark.parametrize('state,expected',[('draft','reference_pending_review'),('approved','ready')])
def test_reference_approval_is_separate(state,expected):
    c=sample();c['reference']['review']['status']=state
    assert readiness(c,'answer_correctness')==expected
    assert readiness(c,'faithfulness')=='ready'


def test_missing_evidence_and_answers_are_not_successes():
    c=sample();c['retrieved_contexts']=[]
    assert readiness(c,'faithfulness')=='no_recorded_tool_evidence'
    c['response']='';assert readiness(c,'answer_correctness')=='missing_answer'
    c=sample();c['reference']['answer']=None
    assert readiness(c,'answer_correctness')=='missing_reference'
    assert summarize([],2)==dict(selected_cases=2,scored_cases=0,unscored_cases=2,mean=None,missing_scores_are_not_passes=True)


def judge_responses(metric,outputs):
    queue=iter(outputs)
    async def fake(prompt,response_model):return response_model.model_validate(next(queue))
    metric.llm.agenerate=fake


def test_standard_faithfulness_formula_and_preserved_stages():
    async def exercise():
        async with AsyncOpenAI(api_key='fixture',max_retries=0) as client:
            metric=make_metric('faithfulness',client)
            judge_responses(metric,[{'statements':['Count is 8105.','A fee occurred.']},
                {'statements':[{'statement':'Count is 8105.','reason':'SQL supports count','verdict':1},
                               {'statement':'A fee occurred.','reason':'Mock mismatch','verdict':0}]}])
            result=await score_case(sample(),'faithfulness',metric)
            assert result['score']==result['raw_ragas_score']==0.5
            assert len(result['judge_stages'])==2
            assert '8105' in result['judge_stages'][1]['prompt']
            assert result['diagnostics']['citation_support']=='not_reviewed'
    asyncio.run(exercise())


@pytest.mark.parametrize('empty',[False,True])
def test_standard_correctness_weights_and_empty_claim_edge(empty):
    requests=[]
    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200,json={'object':'list','data':[{'object':'embedding','index':0,'embedding':[1.0,0.0]}],
            'model':'text-embedding-3-small','usage':{'prompt_tokens':8,'total_tokens':8}})
    async def exercise():
        async with AsyncOpenAI(api_key='fixture',max_retries=0,http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))) as client:
            metric=make_metric('answer_correctness',client)
            outputs=[{'statements':[] if empty else ['A','B']},{'statements':['A','C']}]
            if not empty:outputs.append({'TP':[{'statement':'A','reason':'Match'}],
                'FP':[{'statement':'B','reason':'Unsupported'}],'FN':[{'statement':'C','reason':'Missing'}]})
            judge_responses(metric,outputs)
            result=await score_case(sample(),'answer_correctness',metric)
            assert metric.weights==[0.75,0.25] and metric.beta==1.0
            assert result['raw_ragas_score']==(1.0 if empty else 0.625)
            assert result['score']==(None if empty else 0.625)
            assert result['status']==('unscorable_no_claims' if empty else 'scored')
    asyncio.run(exercise());assert len(requests)==2
    assert all(r['input']==sample()['response'] for r in requests)


def test_faithfulness_no_claims_is_null_not_nan_or_perfect():
    async def exercise():
        async with AsyncOpenAI(api_key='fixture') as client:
            metric=make_metric('faithfulness',client);judge_responses(metric,[{'statements':[]}])
            result=await score_case(sample(),'faithfulness',metric)
            assert result['score'] is None and result['status']=='unscorable_no_claims'
            json.dumps(result,allow_nan=False)
    asyncio.run(exercise())


def test_async_guard_allowlist_limits_and_no_weakening_of_default():
    seen=[]
    def handler(request):
        seen.append(request)
        return httpx.Response(200,json={'data':[],'usage':{'prompt_tokens':10,'total_tokens':10}})
    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            legacy=RequestGuard();legacy.start_case('one')
            with legacy.installed(),pytest.raises(RequestGuardStopped,match='asynchronous'):
                await client.post('https://api.openai.com/v1/embeddings',json={'model':'text-embedding-3-small','input':'approved'})
            guard=RequestGuard(1,1,MINI_MODEL,allow_async=True,evaluation_texts={'one':['approved']});guard.start_case('one')
            with guard.installed():
                await client.post('https://api.openai.com/v1/embeddings',json={'model':'text-embedding-3-small','input':'approved'})
                with pytest.raises(RequestGuardStopped,match='Total'):
                    await client.post('https://api.openai.com/v1/embeddings',json={'model':'text-embedding-3-small','input':'approved'})
            assert guard.summary()['answer_embedding_requests']==1
            guard=RequestGuard(2,2,MINI_MODEL,allow_async=True,evaluation_texts={'one':['approved']});guard.start_case('one')
            with guard.installed(),pytest.raises(RequestGuardStopped,match='frozen'):
                await client.post('https://api.openai.com/v1/embeddings',json={'model':'text-embedding-3-small','input':'other'})
    asyncio.run(exercise());assert len(seen)==1


def test_async_sdk_retries_cannot_bypass_guard():
    seen=[]
    def handler(request):
        seen.append(request)
        return httpx.Response(429,headers={'retry-after-ms':'1'},json={'error':{'message':'fixture','type':'rate_limit_error'}})
    async def exercise():
        guard=RequestGuard(2,2,MINI_MODEL,allow_async=True,evaluation_texts={'one':['approved']});guard.start_case('one')
        async with AsyncOpenAI(api_key='fixture',max_retries=5,http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))) as client:
            with guard.installed(),pytest.raises(RequestGuardStopped):
                await client.embeddings.create(model='text-embedding-3-small',input='approved')
    asyncio.run(exercise());assert len(seen)==2


def test_runner_serializes_and_refuses_overwrite(tmp_path,monkeypatch):
    async def exercise():
        async with AsyncOpenAI(api_key='fixture') as client:
            metric=make_metric('faithfulness',client)
            judge_responses(metric,[{'statements':['A']},{'statements':[{'statement':'A','reason':'Supported','verdict':1}]}])
            monkeypatch.setattr('evaluation.answer_quality.make_metric',lambda kind,client:metric)
            output=tmp_path/'result.json';guard=RequestGuard(4,3,MINI_MODEL,allow_async=True)
            result=await run('faithfulness',[sample()],output,client,guard,{'fixture':'hash'})
            assert result['status']=='complete' and result['summary']['mean']==1
            saved=output.read_bytes()
            with pytest.raises(FileExistsError):await run('faithfulness',[sample()],output,client,guard,{})
            assert output.read_bytes()==saved
    asyncio.run(exercise())


def test_real_ragas_instructor_async_transport_contract_with_mock_http():
    seen=[]
    outputs=[{'statements':['A fee was charged.']},{'statements':[{'statement':'A fee was charged.','reason':'Evidence describes it.','verdict':1}]}]
    def handler(request):
        body=json.loads(request.content);seen.append(body)
        assert body['model']==MINI_MODEL and body['reasoning_effort']=='none' and body['temperature']==0.1
        assert body['max_completion_tokens']==4096 and 'max_tokens' not in body
        return httpx.Response(200,json={'id':'mock','object':'chat.completion','created':0,'model':MINI_MODEL,
            'choices':[{'index':0,'message':{'role':'assistant','content':json.dumps(outputs[len(seen)-1])},'finish_reason':'stop'}],
            'usage':{'prompt_tokens':30,'completion_tokens':20,'total_tokens':50}})
    async def exercise():
        guard=RequestGuard(3,3,MINI_MODEL,allow_async=True,evaluation_texts={},capture_responses=True);guard.start_case('july_count')
        async with AsyncOpenAI(api_key='fixture',max_retries=0,http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))) as client:
            metric=make_metric('faithfulness',client)
            with guard.installed():result=await score_case(sample(),'faithfulness',metric)
            assert result['score']==1 and guard.summary()['outbound_requests']==2
            assert all('response_text' in row for row in guard.records)
    asyncio.run(exercise())


def test_truncated_evidence_is_preserved_without_reconstructing_source(tmp_path):
    trace,ds,refs,saved=fixture_files(tmp_path)
    row=saved['executed_tool_calls'][1]['result']['rows'][0]
    row.update(evidence_status='truncated_prefix',original_char_count=10000)
    t=json.loads(trace.read_text());source=Path(t['sources'][0]['path'])
    source.write_text(json.dumps({'cases':[dict(id='july_count',**saved)]}))
    t['sources'][0]['sha256']=sha256(source);t['cases'][0]['trace']=saved
    trace.write_text(json.dumps(t))
    c=prepare(trace,ds,refs,['july_count'])[0]
    assert json.loads(c['retrieved_contexts'][1])['rows'][0]==row
    assert len(json.loads(c['retrieved_contexts'][1])['rows'][0]['excerpt'])<10000


def test_metric_error_is_saved_and_stops_without_next_case(tmp_path,monkeypatch):
    async def exercise():
        async with AsyncOpenAI(api_key='fixture') as client:
            metric=make_metric('faithfulness',client)
            metric.llm.agenerate=AsyncMock(side_effect=ValueError('mock parsing failure'))
            monkeypatch.setattr('evaluation.answer_quality.make_metric',lambda kind,client:metric)
            output=tmp_path/'result.json';guard=RequestGuard(6,3,MINI_MODEL,allow_async=True)
            report=await run('faithfulness',[sample(),sample()],output,client,guard,{'fixture':'hash'})
            assert report['status']=='stopped' and len(report['cases'])==1
            assert report['cases'][0]['error_type']=='ValueError'
            assert report['summary']['scored_cases']==0 and report['summary']['unscored_cases']==2
            assert json.loads(output.read_text())==report
    asyncio.run(exercise())


def test_declined_or_insufficient_answer_without_claims_is_not_a_pass():
    c=sample();c['response']='I do not have enough evidence to answer.'
    c['retrieved_contexts']=['{"status":"no_evidence","rows":[]}']
    async def exercise():
        async with AsyncOpenAI(api_key='fixture') as client:
            metric=make_metric('faithfulness',client);judge_responses(metric,[{'statements':[]}])
            result=await score_case(c,'faithfulness',metric)
            assert result['status']=='unscorable_no_claims' and result['score'] is None
    asyncio.run(exercise())

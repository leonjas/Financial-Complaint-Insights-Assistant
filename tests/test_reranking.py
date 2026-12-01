"""Production reranking path with fake Chroma/embeddings and mocked Cohere HTTP."""
import copy
import json
from types import SimpleNamespace

import httpx
import pytest
import yaml

from rag import ComplaintRAG
from reranking import CohereReranker, ENDPOINT, MODEL
from llm import evidence_token_count
from test_application_safeguards import agent

FILTERS = dict(company='Bank', product='Credit card', start_date='2025-08-01',
               end_date='2025-08-31', issue='Fees', sub_issue='Interest')


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.delenv('RAG_RERANK_ENABLED', raising=False)  # Exercise production default.
    monkeypatch.setenv('COHERE_API_KEY', 'offline-test-key')
    def no_external(*a, **k):
        raise AssertionError('Live HTTP is forbidden.')
    monkeypatch.setattr(httpx.HTTPTransport, 'handle_request', no_external)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, 'handle_async_request', no_external)


def setup(monkeypatch, scores=None, status=200, payload=None, fail=False, count=10, wrong_scope=False):
    ids = [str(1100000+i) for i in range(count)]
    docs = ['  Original narrative %s.\nFull text with $35 and 30 days.  ' % i for i in range(count)]
    metadata = [{**{k:FILTERS[k] for k in ('company','product','issue','sub_issue')},
                 'date_received':'2025-08-15','complaint_id':cid} for cid in ids]
    if wrong_scope:
        metadata[0]['company'] = 'Other Bank'
    result = dict(ids=[ids], documents=[docs], metadatas=[metadata], distances=[[.1+i/100 for i in range(count)]])
    queries, embeddings, requests = [], [], []
    def query(**kwargs):
        queries.append(kwargs)
        return copy.deepcopy(result)
    collection = SimpleNamespace(query=query,get=lambda **k:{'ids':ids[:1]})
    rag = ComplaintRAG.__new__(ComplaintRAG)
    rag.top_k = 5
    rag.collection_name = 'offline'
    rag.ensure_index_ready = lambda:None
    rag.resolve_filters = lambda *args:copy.deepcopy(FILTERS)
    rag.chroma_client = SimpleNamespace(get_or_create_collection=lambda **k:collection)
    rag.llm = SimpleNamespace(embed_texts=lambda texts:embeddings.append(texts) or [[.1,.2]])
    def send(client, request, **kwargs):
        requests.append(request)
        assert request.method == 'POST' and str(request.url) == ENDPOINT
        assert request.headers['Authorization'] == 'Bearer offline-test-key'
        assert not client.follow_redirects and client.timeout.read == 15
        if fail:
            raise httpx.ReadTimeout('Must not log key or narrative',request=request)
        body = json.loads(request.content)
        response = payload if payload is not None else {'results':[
            {'index':i,'relevance_score':s} for i,s in enumerate(scores or [.5]*len(body['documents']))],
            'meta':{'billed_units':{'input_tokens':100}}}
        return httpx.Response(status,json=response,request=request)
    monkeypatch.setattr(httpx.Client,'send',send)
    return rag, queries, embeddings, requests, result


def test_default_pipeline_filters_top_ten_and_original_sources(enabled, monkeypatch):
    rag, queries, embeddings, requests, original = setup(monkeypatch,scores=[.1,.2,.3,.4,.5,.6,.7,.8,.9,1])
    rows, warnings = rag.search('Original question',top_k=5,**FILTERS)
    assert [r.complaint_id for r in rows] == ['1100009','1100008','1100007','1100006','1100005']
    assert queries[0]['n_results']==10 and queries[0]['where']==rag.metadata_where(FILTERS)
    assert embeddings == [['Original question']] and len(requests)==1
    body=json.loads(requests[0].content)
    assert body['model']==MODEL and body['top_n']==10 and body['max_tokens_per_doc']==30000
    assert body['query']=='Original question' and 'relevant_spans' not in body
    for i,doc in enumerate(body['documents']):
        parsed=yaml.safe_load(doc)
        assert parsed['narrative']==original['documents'][0][i]
        assert all(parsed[k]==original['metadatas'][0][i][k] for k in FILTERS if k not in ('start_date','end_date'))
        assert 'complaint_id' not in parsed
    assert rows[0].narrative==original['documents'][0][9]
    assert rows[0].distance==.19 and rows[0].score==1/1.19
    assert warnings[0]['threshold'] is None and warnings[0]['qualifying_count']==10
    assert warnings[0]['ranking'][0]['semantic_rank']==10


@pytest.mark.parametrize('limit,count',[(1,10),(5,10),(7,10),(12,10),(100,10),(5,2)])
def test_requested_count_small_pools_and_stable_ties(enabled, monkeypatch, limit,count):
    rag,q,_,requests,_=setup(monkeypatch,count=count)
    rows,_=rag.search('Question',top_k=limit,**FILTERS)
    assert q[0]['n_results']==10
    assert [r.complaint_id for r in rows]==[str(1100000+i) for i in range(min(limit,count,5))]
    assert len(requests)==1


@pytest.mark.parametrize('value,expected',[('0.6',2),('0.9',0),('0',5)])
def test_threshold_is_inclusive_and_allows_fewer_results(enabled,monkeypatch,value,expected):
    monkeypatch.setenv('RAG_RERANK_MIN_SCORE',value)
    rag,_,_,requests,_=setup(monkeypatch,scores=[.8,.6]+[.1]*8)
    rows,warnings=rag.search('Question',**FILTERS)
    assert len(rows)==expected and len(requests)==1
    assert warnings[0]['threshold_applied']
    if not rows:
        assert warnings[0]['type']=='rerank_no_qualifying_evidence'
        assert 'not proof' in warnings[0]['message']


def test_zero_after_threshold_uses_existing_safe_answer_and_citation_gates(enabled,monkeypatch):
    monkeypatch.setenv('RAG_RERANK_MIN_SCORE','.9')
    rag,_,_,_,_=setup(monkeypatch)
    direct=rag.answer_question('Question',**FILTERS)
    assert direct['evidence']==[] and 'insufficient' in direct['answer']
    a=agent();a.rag=rag
    result=a.retrieve_complaint_narratives('Question',**FILTERS)
    assert result['status']=='no_evidence' and result['rows']==[]
    calls=[{'tool_name':'retrieve_complaint_narratives','result':result}]
    answer,_=a._validate_answer('There are no matching complaints in the database.',calls)
    assert 'does not establish zero complaints' in answer
    _,errors=a._validate_answer('An allegation #1100000.',calls)
    assert errors


@pytest.mark.parametrize('status',[400,401,403,429,500])
def test_api_errors_fall_back_once_and_log_without_leaking(enabled,monkeypatch,caplog,status):
    monkeypatch.setenv('RAG_RERANK_MIN_SCORE','.9')
    rag,_,_,requests,_=setup(monkeypatch,status=status)
    rows,warnings=rag.search('Question',**FILTERS)
    assert [r.complaint_id for r in rows]==[str(1100000+i) for i in range(5)]
    assert len(requests)==1 and warnings[-1]['type']=='rerank_fallback'
    assert not warnings[-1]['threshold_applied']
    assert 'Semantic Search' in caplog.text and 'offline-test-key' not in caplog.text


def test_timeout_fallback_is_not_no_matching_evidence(enabled,monkeypatch):
    rag,_,_,requests,_=setup(monkeypatch,fail=True)
    rows,warnings=rag.search('Question',**FILTERS)
    assert len(rows)==5 and len(requests)==1
    assert warnings[-1]['status']=='semantic_fallback' and warnings[-1]['reason']=='ReadTimeout'


@pytest.mark.parametrize('payload',[
    {}, {'results':[]}, {'results':[{'index':0,'relevance_score':.8}]*10},
    {'results':[{'index':i,'relevance_score':float('nan')} for i in range(10)]},
    {'results':[{'index':i,'relevance_score':True} for i in range(10)]},
])
def test_malformed_rankings_never_misattribute_sources(enabled,monkeypatch,payload):
    # NaN cannot be JSON-encoded by httpx; inject the parsed response for that case.
    rag,_,_,_,_=setup(monkeypatch)
    monkeypatch.setattr(CohereReranker,'_request',lambda self,body:payload)
    rows,warnings=rag.search('Question',**FILTERS)
    assert [r.complaint_id for r in rows]==[str(1100000+i) for i in range(5)]
    assert warnings[-1]['type']=='rerank_fallback'


@pytest.mark.parametrize('flag,key,warning',[('false','offline-test-key',False),('true','',True)])
def test_disabled_or_missing_key_never_calls_cohere(enabled,monkeypatch,flag,key,warning):
    monkeypatch.setenv('RAG_RERANK_ENABLED',flag);monkeypatch.setenv('COHERE_API_KEY',key)
    rag,q,_,requests,_=setup(monkeypatch)
    rows,warnings=rag.search('Question',**FILTERS)
    assert len(rows)==5 and q[0]['n_results']==5 and not requests
    assert bool(warnings)==warning


def test_empty_scope_or_stale_index_does_not_send_any_text(enabled,monkeypatch):
    rag,_,embeddings,requests,_=setup(monkeypatch,count=0)
    rows,_=rag.search('Question',**FILTERS)
    assert not rows and not embeddings and not requests
    def stale():raise RuntimeError('Stale index')
    rag.ensure_index_ready=stale
    with pytest.raises(RuntimeError,match='Stale'):rag.search('Question',**FILTERS)
    assert not embeddings and not requests


def test_scope_mismatch_is_not_sent_and_source_rank_stays_traceable(enabled,monkeypatch):
    rag,_,_,requests,_=setup(monkeypatch,wrong_scope=True)
    rows,warnings=rag.search('Question',**FILTERS)
    body=json.loads(requests[0].content)
    assert len(body['documents'])==9 and all('Other Bank' not in d for d in body['documents'])
    assert all(r.company=='Bank' for r in rows)
    assert warnings[-1]['ranking'][0]['semantic_rank']==2


@pytest.mark.parametrize('threshold',['nan','inf','-.1','1.01','wrong'])
def test_invalid_threshold_fails_explicitly_before_network(enabled,monkeypatch,threshold):
    monkeypatch.setenv('RAG_RERANK_MIN_SCORE',threshold)
    rag,_,embeddings,requests,_=setup(monkeypatch)
    with pytest.raises(ValueError,match='RAG_RERANK_MIN_SCORE'):rag.search('Question',**FILTERS)
    assert not embeddings and not requests


def test_agent_preserves_budget_order_and_only_selected_ids_can_be_cited(enabled,monkeypatch):
    rag,_,_,_,original=setup(monkeypatch,scores=[.1]*9+[.9])
    a=agent();a.rag=rag
    result=a.retrieve_complaint_narratives('Question',**FILTERS)
    rows=result['rows']
    assert [r['complaint_id'] for r in rows]==['1100009','1100000','1100001','1100002','1100003']
    assert rows[0]['excerpt']==original['documents'][0][9]
    assert all(r['evidence_status']=='complete_narrative' for r in rows)
    assert result['evidence_tokens']==evidence_token_count(rows)<=6000
    a._annotate_scope('retrieve_complaint_narratives',result)
    assert result['evidence_scope']['company']==['bank']
    calls=[{'tool_name':'retrieve_complaint_narratives','result':result}]
    assert not a._validate_answer('An allegation #1100009.',calls)[1]
    assert a._validate_answer('An allegation #1100008.',calls)[1]


@pytest.mark.parametrize('requested', [8, 10, 100])
def test_agent_cannot_expand_final_evidence_past_five(enabled, monkeypatch, requested):
    rag,q,_,requests,_=setup(monkeypatch,scores=[.1]*9+[.9])
    a=agent();a.rag=rag
    spec=next(t['function'] for t in a._tool_specs() if t['function']['name']=='retrieve_complaint_narratives')
    assert spec['parameters']['properties']['top_k']['maximum']==5
    result=a.retrieve_complaint_narratives('Question', top_k=requested, **FILTERS)
    assert result['top_k']==5 and len(result['rows'])==5 and q[0]['n_results']==10
    assert len(requests)==1
    warning=next(w for w in result['warnings'] if w['type']=='evidence_limit')
    assert warning['requested_top_k']==requested and warning['effective_top_k']==5
    calls=[{'tool_name':'retrieve_complaint_narratives','result':result}]
    assert not a._validate_answer('A supported example #1100009.',calls)[1]
    assert a._validate_answer('An excluded example #1100008.',calls)[1]


@pytest.mark.parametrize('flag,key,status', [('false','offline-test-key',200),('true','',200),('true','offline-test-key',500)])
def test_final_cap_survives_disabled_missing_key_and_http_fallback(enabled, monkeypatch, flag,key,status):
    monkeypatch.setenv('RAG_RERANK_ENABLED',flag);monkeypatch.setenv('COHERE_API_KEY',key)
    rag,q,_,_,_=setup(monkeypatch,status=status)
    rows,warnings=rag.search('Question',top_k=10,**FILTERS)
    assert len(rows)==5 and any(w['type']=='evidence_limit' for w in warnings)
    assert q[0]['n_results']==(10 if key and flag=='true' else 5)


def test_direct_answer_and_smaller_configured_default_obey_delivery_limit(enabled, monkeypatch):
    rag,_,_,_,_=setup(monkeypatch)
    seen=[]
    rag.llm.answer_with_evidence=lambda **kw:seen.append(kw) or {'answer':'A source #1100000.','usage':{}}
    result=rag.answer_question('Question',top_k=10,**FILTERS)
    assert result['top_k']==5 and len(result['evidence'])==5
    assert len(seen[0]['evidence_items'])==5
    rag.top_k=2
    a=agent();a.rag=rag
    assert len(a.retrieve_complaint_narratives('Question',**FILTERS)['rows'])==2


@pytest.mark.parametrize('value', [True,0,-1,101,'10',2.5])
def test_invalid_delivery_size_fails_before_any_network(enabled,monkeypatch,value):
    rag,_,embeddings,requests,_=setup(monkeypatch)
    with pytest.raises(ValueError,match='top_k'):rag.search('Question',top_k=value,**FILTERS)
    assert not embeddings and not requests


@pytest.mark.parametrize('value', ['0','6','10'])
def test_config_cannot_raise_production_evidence_cap(monkeypatch,value):
    monkeypatch.setenv('RAG_TOP_K',value)
    with pytest.raises(ValueError,match='RAG_TOP_K'):
        ComplaintRAG(db_url='postgresql://unused/offline',llm_client=object(),chroma_client=object())

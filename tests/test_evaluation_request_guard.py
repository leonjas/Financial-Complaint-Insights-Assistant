"""Transport tests use MockTransport exclusively; no paid requests."""
import asyncio
import json

import httpx
from openai import OpenAI
import pytest

from evaluation.request_guard import RequestGuard, RequestGuardStopped


CHAT_URL = 'https://api.openai.com/v1/chat/completions'
EMBED_URL = 'https://api.openai.com/v1/embeddings'


def chat_body():
    return {'model': 'gpt-4o-mini', 'messages': [{'role': 'user', 'content': 'fixture'}]}


def response():
    return httpx.Response(200, json={'id':'test', 'object':'chat.completion', 'created':0,
        'model':'gpt-4o-mini-2024-07-18', 'choices':[{'index':0,
        'message':{'role':'assistant','content':'fixture'},'finish_reason':'stop'}],
        'usage':{'prompt_tokens':100,'completion_tokens':10,'total_tokens':110,
                 'prompt_tokens_details':{'cached_tokens':20}}})


@pytest.mark.parametrize('total,per_case,reason', [(2,10,'Total'),(10,2,'Per-case')])
def test_cap_blocks_before_transport_and_is_latched(total, per_case, reason):
    dispatched = []
    def transport(request):
        dispatched.append(request)
        return response()
    guard = RequestGuard(total, per_case)
    guard.start_case('one')
    with httpx.Client(transport=httpx.MockTransport(transport)) as client, guard.installed():
        client.post(CHAT_URL, json=chat_body())
        client.post(CHAT_URL, json=chat_body())
        with pytest.raises(RequestGuardStopped, match=reason):
            client.post(CHAT_URL, json=chat_body())
        guard.start_case('two')
        with pytest.raises(RequestGuardStopped):
            client.post(CHAT_URL, json=chat_body())
    assert len(dispatched) == len(guard.records) == 2


def test_sdk_retries_are_counted_and_cannot_swallow_guard_stop():
    dispatched = []
    def transport(request):
        dispatched.append(request)
        return httpx.Response(429, headers={'retry-after-ms':'1'}, json={
            'error':{'message':'fixture','type':'rate_limit_error','code':'rate_limit_exceeded'}})
    guard = RequestGuard(2, 2)
    guard.start_case('retry')
    with OpenAI(api_key='test', max_retries=5,
                http_client=httpx.Client(transport=httpx.MockTransport(transport))) as client, guard.installed():
        with pytest.raises(RequestGuardStopped):
            client.chat.completions.create(**chat_body())
    assert len(dispatched) == 2
    assert guard.summary()['requests_without_usage'] == 2
    assert guard.summary()['total_estimated_usd'] is None


def test_application_embedding_retries_are_also_counted(monkeypatch):
    from llm import LLMClient
    monkeypatch.setattr('llm.time.sleep', lambda _: None)
    dispatched = []
    def transport(request):
        dispatched.append(request)
        return httpx.Response(429, headers={'retry-after-ms':'1'}, json={
            'error':{'message':'fixture','type':'rate_limit_error','code':'rate_limit_exceeded'}})
    guard = RequestGuard(2, 2)
    guard.start_case('embedding')
    with OpenAI(api_key='test', max_retries=0,
                http_client=httpx.Client(transport=httpx.MockTransport(transport))) as client:
        llm = LLMClient.__new__(LLMClient)
        llm.client = llm.embedding_client = client
        llm.embedding_model = 'text-embedding-3-small'
        with guard.installed(), pytest.raises(RequestGuardStopped):
            llm.embed_texts(['fixture query'])
    assert len(dispatched) == guard.summary()['query_embedding_requests'] == 2


def test_redirects_cannot_bypass_count_or_endpoint_allowlist():
    dispatched = []
    def transport(request):
        dispatched.append(request)
        return httpx.Response(307, headers={'location':'https://unexpected.example/private'})
    guard = RequestGuard()
    guard.start_case('redirect')
    with httpx.Client(transport=httpx.MockTransport(transport), follow_redirects=True) as client, guard.installed():
        assert client.post(CHAT_URL, json=chat_body()).status_code == 307
    assert len(dispatched) == 1


@pytest.mark.parametrize('url,body', [
    ('https://unexpected.example/v1/chat/completions',chat_body()),
    (CHAT_URL,{**chat_body(),'model':'unapproved'}),
    (CHAT_URL,{**chat_body(),'stream':True}),
    (EMBED_URL,{'model':'text-embedding-3-small','input':['one','two']}),
    (EMBED_URL,{'model':'text-embedding-3-small','input':['x'*4001]}),
])
def test_unapproved_requests_fail_closed_before_dispatch(url, body):
    def transport(request):
        pytest.fail('Blocked request reached transport')
    guard = RequestGuard()
    guard.start_case('blocked')
    with httpx.Client(transport=httpx.MockTransport(transport)) as client, guard.installed():
        with pytest.raises(RequestGuardStopped):
            client.post(url, json=body)
    assert not guard.records


def test_usage_counts_all_clients_and_cases_and_applies_cached_rate():
    def transport(request):
        if request.url.path.endswith('embeddings'):
            return httpx.Response(200,json={'model':'text-embedding-3-small',
                'data':[], 'usage':{'prompt_tokens':5,'total_tokens':5}})
        return response()
    guard = RequestGuard()
    with httpx.Client(transport=httpx.MockTransport(transport)) as first, \
            httpx.Client(transport=httpx.MockTransport(transport)) as second, guard.installed():
        guard.start_case('sql')
        first.post(CHAT_URL,json=chat_body())
        guard.start_case('rag')
        second.post(EMBED_URL,json={'model':'text-embedding-3-small','input':['fixture']})
    summary = guard.summary()
    assert summary['outbound_requests'] == 2
    assert summary['reported_tokens'] == {'prompt_tokens':105,'completion_tokens':10,
        'cached_prompt_tokens':20,'total_tokens':115}
    assert summary['total_estimated_usd'] == pytest.approx(0.0000196)
    assert guard.summary('sql')['outbound_requests'] == 1
    assert guard.summary('rag')['query_embedding_requests'] == 1


def test_missing_usage_is_unknown_not_zero_cost():
    guard = RequestGuard()
    guard.start_case('missing')
    with httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(200,json={}))) as client, guard.installed():
        client.post(CHAT_URL,json=chat_body())
    assert guard.summary()['requests_without_usage'] == 1
    assert guard.summary()['total_estimated_usd'] is None


def test_async_requests_fail_closed():
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: response())) as client:
            await client.post(CHAT_URL,json=chat_body())
    guard = RequestGuard()
    guard.start_case('async')
    with guard.installed(), pytest.raises(RequestGuardStopped):
        asyncio.run(run())
    assert not guard.records


def test_guard_failure_is_recorded_without_false_no_tool_success():
    from evaluation.schema import load_dataset
    from evaluation.tool_calling.run import evaluate_case
    case = next(c for c in load_dataset().cases if c.id == 'outside_product_and_year')
    def ask(*args, **kwargs):
        raise RequestGuardStopped('fixture limit')
    result = evaluate_case(case,ask)
    assert result['tool_selection']['status'] == 'unavailable'
    assert result['structured_arguments']['score'] is None
    assert result['trace']['execution_error']['exception_type'] == 'RequestGuardStopped'


def test_mini_mixed_models_pricing_and_latency():
    from evaluation.request_guard import MINI_MODEL
    guard = RequestGuard(45, 8, outer_model=MINI_MODEL)
    guard.start_case('comparison')
    with httpx.Client(transport=httpx.MockTransport(lambda _: response())) as client, guard.installed():
        client.post(CHAT_URL, json={**chat_body(), 'model': MINI_MODEL,
                    'reasoning_effort': 'none', 'temperature': 0.1})
        client.post(CHAT_URL, json={**chat_body(), 'response_format': {'type':'json_schema'}})
    assert guard.records[0]['estimated_usd'] == pytest.approx((80*.75+20*.075+10*4.5)/1e6)
    assert guard.records[1]['estimated_usd'] == pytest.approx((80*.15+20*.075+10*.6)/1e6)
    assert all(r['elapsed_seconds'] >= 0 for r in guard.records)


@pytest.mark.parametrize('status', [400,401,403,404,422])
def test_mini_rejection_stops_sdk_and_future_cases_without_fallback(status):
    from evaluation.request_guard import MINI_MODEL
    sent = []
    def transport(request):
        sent.append(request)
        return httpx.Response(status, json={'error':{'message':'fixture', 'type':'invalid_request_error'}})
    guard = RequestGuard(45,8,outer_model=MINI_MODEL)
    guard.start_case('rejected')
    with OpenAI(api_key='test',max_retries=5,http_client=httpx.Client(transport=httpx.MockTransport(transport))) as client, guard.installed():
        with pytest.raises(RequestGuardStopped,match='API rejected'):
            client.chat.completions.create(model=MINI_MODEL,messages=chat_body()['messages'],temperature=0.1,reasoning_effort='none')
        guard.start_case('later')
        with pytest.raises(RequestGuardStopped):
            client.chat.completions.create(**chat_body())
    assert len(sent)==len(guard.records)==1
    assert guard.records[0]['http_status']==status


@pytest.mark.parametrize('options', [{'reasoning_effort':'low','temperature':.1},
                                     {'reasoning_effort':'none','temperature':1},{}])
def test_mini_fixed_parameters_fail_closed(options):
    from evaluation.request_guard import MINI_MODEL
    guard = RequestGuard(45,8,outer_model=MINI_MODEL);guard.start_case('wrong')
    with httpx.Client(transport=httpx.MockTransport(lambda _: pytest.fail('must not dispatch'))) as client, guard.installed():
        with pytest.raises(RequestGuardStopped):
            client.post(CHAT_URL,json={**chat_body(),'model':MINI_MODEL,**options})
    assert not guard.records


def test_mini_retries_count_toward_per_case_cap():
    from evaluation.request_guard import MINI_MODEL
    guard = RequestGuard(45,2,outer_model=MINI_MODEL);guard.start_case('retry')
    with OpenAI(api_key='test',max_retries=5,http_client=httpx.Client(transport=httpx.MockTransport(
            lambda _: httpx.Response(429,headers={'retry-after-ms':'1'},json={'error':{'message':'fixture'}})))) as client, guard.installed():
        with pytest.raises(RequestGuardStopped,match='Per-case'):
            client.chat.completions.create(model=MINI_MODEL,messages=chat_body()['messages'],temperature=.1,reasoning_effort='none')
    assert len(guard.records)==2


def test_mini_is_not_allowed_by_default_guard():
    from evaluation.request_guard import MINI_MODEL
    guard=RequestGuard();guard.start_case('default')
    with httpx.Client(transport=httpx.MockTransport(lambda _: pytest.fail('must not dispatch'))) as client, guard.installed():
        with pytest.raises(RequestGuardStopped):
            client.post(CHAT_URL,json={**chat_body(),'model':MINI_MODEL,'reasoning_effort':'none','temperature':.1})

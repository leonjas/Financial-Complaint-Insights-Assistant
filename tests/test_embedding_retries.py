from types import SimpleNamespace
import httpx
import pytest
from openai import RateLimitError
from llm import LLMClient


def error(code='rate_limit_exceeded',headers=None):
    return RateLimitError('test',response=httpx.Response(429,headers=headers,request=httpx.Request('POST','https://api.openai.com/v1/embeddings')),body={'code':code})


def client_with(create):
    client=LLMClient.__new__(LLMClient);client.embedding_model='fake'
    client.client=SimpleNamespace(embeddings=SimpleNamespace(create=create))
    return client


def test_temporary_limit_honors_retry_after(monkeypatch):
    calls=[];sleeps=[]
    def create(**kwargs):
        calls.append(kwargs)
        if len(calls)==1:raise error(headers={'retry-after':'2.5'})
        return SimpleNamespace(data=[SimpleNamespace(index=0,embedding=[1.0])])
    monkeypatch.setattr('llm.time.sleep',sleeps.append)
    monkeypatch.setattr('llm.random.uniform',lambda *_:0)
    assert client_with(create).embed_texts(['text'])==[[1.0]]
    assert len(calls)==2 and sleeps==[2.5]


@pytest.mark.parametrize('exc',[error('insufficient_quota'),error(headers={'retry-after':'120'})])
def test_quota_or_long_server_delay_stops_without_retry(monkeypatch,exc):
    calls=[]
    def create(**kwargs):calls.append(kwargs);raise exc
    monkeypatch.setattr('llm.time.sleep',lambda _:pytest.fail('Should not sleep'))
    with pytest.raises(RateLimitError):client_with(create).embed_texts(['text'])
    assert len(calls)==1


def test_retry_attempts_are_bounded(monkeypatch):
    calls=[];sleeps=[]
    def create(**kwargs):calls.append(kwargs);raise error()
    monkeypatch.setattr('llm.time.sleep',sleeps.append)
    monkeypatch.setattr('llm.random.uniform',lambda *_:0)
    with pytest.raises(RateLimitError):client_with(create).embed_texts(['text'])
    assert len(calls)==6 and sleeps==[2,4,8,16,32]

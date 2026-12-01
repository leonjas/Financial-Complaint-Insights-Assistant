"""Offline checks of model isolation; no database or model requests."""
import copy
from types import SimpleNamespace
import pytest
import tool_calling
from llm import LLMClient
from evaluation.request_guard import MINI_MODEL
from evaluation.schema import load_dataset
from evaluation.tool_calling.run import execution_plan, select_cases
from test_flexible_analytics import Message


@pytest.mark.parametrize('base_chat',[None,'gpt-4o-mini'])
@pytest.mark.parametrize('override',[None,'gpt-4o-mini',MINI_MODEL])
def test_model_override_is_scoped_to_outer_agent(monkeypatch,override,base_chat):
    monkeypatch.setenv('OPENAI_API_KEY','test')
    monkeypatch.delenv('OPENAI_CHAT_MODEL',raising=False)
    if base_chat: monkeypatch.setenv('OPENAI_CHAT_MODEL',base_chat)
    monkeypatch.delenv('OPENAI_SQL_MODEL',raising=False)
    monkeypatch.setenv('OPENAI_EMBEDDING_MODEL','text-embedding-3-small')
    monkeypatch.delenv('OPENAI_TOOL_MODEL',raising=False)
    if override: monkeypatch.setenv('OPENAI_TOOL_MODEL',override)
    monkeypatch.setattr(tool_calling,'ComplaintSQLTools',lambda:SimpleNamespace(**{
        n:lambda **kw:None for n in ['analyze_complaints','get_complaint_count','get_complaint_count_filtered',
        'get_complaint_count_by_issue','list_issue_subissue_values','get_issue_distribution','get_complaint_trend']}))
    monkeypatch.setattr(tool_calling,'ComplaintRAG',lambda **kw:SimpleNamespace(db_url='fixture'))
    monkeypatch.setattr(tool_calling,'dataset_scope',lambda _: {})
    monkeypatch.setattr(tool_calling,'dataset_version',lambda _: 'fixture')
    a=tool_calling.ComplaintToolAgent()
    assert a.model==(override or MINI_MODEL)
    assert a.text_sql.model=='gpt-4o-mini'
    llm=LLMClient()
    assert llm.answer_model=='gpt-4o-mini' and llm.embedding_model=='text-embedding-3-small'
    plan=execution_plan(load_dataset(),select_cases(load_dataset(),limit=1))
    assert plan['models']=={'chat':a.model,'sql':'gpt-4o-mini','embedding':'text-embedding-3-small'}
    assert plan['estimated_usd'] is not None


@pytest.mark.parametrize('model',['gpt-4o-mini',MINI_MODEL])
def test_both_completion_rounds_keep_parameters_and_tool_ids(model):
    from test_application_safeguards import agent
    a=agent();a.model=model
    responses=iter([Message('get_complaint_count',{'product':'Credit card','start_date':'2025-07-01','end_date':'2025-07-31'}),Message(content='3 complaints')])
    requests=[]
    def create(**kwargs):
        requests.append(copy.deepcopy(kwargs))
        return SimpleNamespace(choices=[SimpleNamespace(message=next(responses))],usage=None)
    a.client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    a.tool_registry={'get_complaint_count':lambda **kw:{'status':'ok','count':3}}
    a.ask('How many complaints in July?')
    assert len(requests)==2
    for request in requests:
        assert request['model']==model and request['temperature']==.1
        assert request.get('reasoning_effort')==('none' if model==MINI_MODEL else None)
        assert request['tools']==a._tool_specs()
    assistant=next(m for m in requests[1]['messages'] if m['role']=='assistant')
    tool=next(m for m in requests[1]['messages'] if m['role']=='tool')
    assert tool['tool_call_id']==assistant['tool_calls'][0]['id']

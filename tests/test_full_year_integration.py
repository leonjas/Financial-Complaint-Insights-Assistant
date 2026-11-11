from types import SimpleNamespace

import pandas as pd
import pytest

from data_processing import prepare_data, REQUIRED_COLUMNS
from dataset import dataset_scope
from rag import ComplaintRAG
from sql_validation import SQLExecutor
from text_to_sql import TextToSQL
from tool_calling import ComplaintToolAgent
from test_postgres import FakeLLM
from test_text_sql import analytics_reader, FakeClient, plan
from test_flexible_analytics import Message


def sources(tmp_path):
    folder=tmp_path/'raw';folder.mkdir()
    january=['2025-01-01','Credit card','General','Fees','Interest','A sufficiently detailed narrative about card fees.','Bank','Closed','1111111']
    august=['2025-08-31','Credit card','General','Fees','Interest','A sufficiently detailed narrative about card fees in August.','Bank','Closed','2222222']
    december=['2025-12-31','Credit card','General','Fees','Interest',None,'Bank','Closed','3333333']
    pd.DataFrame([january,august],columns=REQUIRED_COLUMNS).to_csv(folder/'first.csv',index=False)
    pd.DataFrame([august,december],columns=REQUIRED_COLUMNS).to_csv(folder/'second.csv',index=False)
    return folder


def test_multifile_year_scope_deduplicates_and_rejects_conflicts(tmp_path, pg_database):
    folder=sources(tmp_path)
    result=prepare_data(folder,pg_database,summary_path=tmp_path/'summary.json')
    assert result['sql_population']['total_records']==3
    assert result['sql_population']['narrative_records']==2
    assert result['source']['raw_records']==4 and len(result['source']['files'])==2
    assert result['validation']['identical_duplicate_rows_removed']==1
    assert result['scope']['start_date']=='2025-01-01' and result['scope']['end_date']=='2025-12-31'
    df=pd.read_csv(folder/'second.csv',dtype=str)
    df.loc[0,'Company']='Different company';df.to_csv(folder/'second.csv',index=False)
    with pytest.raises(ValueError,match='Conflicting'):
        prepare_data(folder,pg_database,summary_path=tmp_path/'summary.json')
    assert dataset_scope(pg_database)['total_records']==3


def test_full_year_sql_semantics_rag_and_agent_share_scope(tmp_path, analytics_reader, monkeypatch):
    executor,db_url=analytics_reader
    prepare_data(sources(tmp_path),db_url,summary_path=tmp_path/'summary.json')
    months=executor.execute("SELECT month, complaint_count, growth_pct FROM analytics.monthly_metrics ORDER BY month")['rows']
    assert len(months)==12 and months[0]['month']=='2025-01-01' and months[-1]['month']=='2025-12-01'
    assert sum(row['complaint_count'] for row in months)==3
    assert months[0]['growth_pct'] is None
    query="SELECT COUNT(*) AS total FROM analytics.complaint_facts WHERE company='Bank' AND product='Credit card' AND received_date BETWEEN DATE '2025-08-01' AND DATE '2025-08-31'"
    textsql=TextToSQL(FakeClient([plan(query)]),executor)
    monkeypatch.setenv('CHROMA_DB_PATH',str(tmp_path/'chroma'))
    rag=ComplaintRAG(llm_client=FakeLLM(),db_url=db_url,progress=False)
    rag.build_or_refresh_index()
    agent=ComplaintToolAgent.__new__(ComplaintToolAgent);agent.model='fake';agent.rag=rag
    agent.data_scope={'start_date':'old'};agent._scope_revision='old'
    agent.tool_registry={'query_complaints':textsql.ask,'retrieve_complaint_narratives':agent.retrieve_complaint_narratives}
    filters=dict(company='Bank',product='Credit card',start_date='2025-08-01',end_date='2025-08-31')
    sequence=iter([Message('query_complaints',{'question':'Count Bank credit-card complaints in August 2025'}),
                   Message('retrieve_complaint_narratives',{'question':'fees',**filters}),
                   Message(content='One complaint, supported by #2222222.')])
    requests=[]
    def create(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=next(sequence))],usage=None)
    agent.client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    result=agent.ask('Count Bank credit-card complaints in August and give examples.')
    assert agent.data_scope['start_date']=='2025-01-01' and agent.data_scope['end_date']=='2025-12-31'
    assert '2025-12-31' in requests[0]['messages'][0]['content']
    assert result['tool_calls'][0]['result']['rows']==[{'total':1}]
    evidence=result['tool_calls'][1]['result']
    assert evidence['filter_match_all'] and [r['complaint_id'] for r in evidence['rows']]==['2222222']
    assert all(evidence['filters'][key]==value for key,value in filters.items())

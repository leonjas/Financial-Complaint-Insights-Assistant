
import pandas as pd
import psycopg
import pytest

from data_processing import prepare_data, persist_population, REQUIRED_COLUMNS
from dataset import load_narratives, connect_readonly, dataset_scope, dataset_version
from rag import ComplaintRAG
from tools import ComplaintSQLTools


def source_file(tmp_path):
    path=tmp_path/'raw.csv'
    records=[
        ['2025-07-01','Credit card','General','Fees or interest','Problem with fees','A sufficiently detailed narrative about unexpected fees.','Bank','Closed','1111111'],
        ['2025-08-02','Credit card','Store','Purchase','Dispute','Another detailed narrative about a purchase dispute.','Bank','Closed','2222222'],
        ['2025-08-03','Credit card','General','Other',None,None,'Bank','Closed','3333333'],
        ['2025-08-04','Mortgage','Other','Other',None,'A mortgage narrative outside the credit card scope.','Bank','Closed','4444444'],
    ]
    pd.DataFrame(records,columns=REQUIRED_COLUMNS).to_csv(path,index=False)
    return path


def prepare(tmp_path, db_url):
    source=source_file(tmp_path)
    summary=prepare_data(source,db_url,chunk_size=2,start_date='2025-07-01',end_date='2025-08-31',summary_path=tmp_path/'summary.json')
    return source,summary


def test_population_narratives_and_readonly(tmp_path,pg_database):
    _,summary=prepare(tmp_path,pg_database)
    assert summary['sql_population']['total_records']==3
    assert summary['rag_corpus']['eligible_records']==2
    assert set(load_narratives(pg_database)['Complaint ID'])=={'1111111','2222222'}
    with connect_readonly(pg_database) as c:
        assert c.execute('select has_meaningful_narrative from complaints order by "Complaint ID"').fetchall()==[(1,),(1,),(0,)]
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):c.execute('delete from complaints')


def test_sql_tools_all_query_types(tmp_path,pg_database):
    prepare(tmp_path,pg_database);tools=ComplaintSQLTools(pg_database)
    scope=dict(product='Credit card',start_date='2025-07-01',end_date='2025-08-31')
    assert tools.get_complaint_count(**scope)['count']==3
    assert tools.get_complaint_count_filtered(**scope,issue_keyword='fees')['count']==1
    assert tools.get_complaint_count_by_issue(**scope,issue='Fees or interest')['count']==1
    assert sum(r['complaint_count'] for r in tools.get_issue_distribution(**scope)['rows'])==3
    assert len(tools.list_issue_subissue_values(**scope)['rows'])==3
    for frequency in ['day','week','month']:
        assert sum(r['complaint_count'] for r in tools.get_complaint_trend(**scope,frequency=frequency)['rows'])==3
    assert tools.get_complaint_trend(**scope,frequency='month')['rows']==[
        {'bucket':'2025-07','complaint_count':1},{'bucket':'2025-08','complaint_count':2}]
    assert tools.get_complaint_count(product="Credit card' OR 1=1 --",start_date='2025-07-01',end_date='2025-08-31')['status']=='clarification'


def test_invalid_scope_and_conflicting_ids_preserve_population(tmp_path,pg_database):
    source,_=prepare(tmp_path,pg_database);version=dataset_version(pg_database)
    with pytest.raises(ValueError,match='No complaints'):
        prepare_data(source,pg_database,target_product='Student loan')
    df=pd.read_csv(source,dtype=str);df.loc[1,'Complaint ID']='1111111';df.to_csv(source,index=False)
    with pytest.raises(ValueError,match='Conflicting'):
        prepare_data(source,pg_database)
    assert dataset_version(pg_database)==version
    assert dataset_scope(pg_database)['total_records']==3


def test_failed_insert_rolls_back_population_and_revision(tmp_path,pg_database):
    prepare(tmp_path,pg_database);version=dataset_version(pg_database)
    bad=load_narratives(pg_database);bad.loc[0,'has_meaningful_narrative']=9
    with pytest.raises(psycopg.errors.CheckViolation):persist_population(bad,{},pg_database)
    assert dataset_scope(pg_database)['total_records']==3
    assert dataset_version(pg_database)==version


class FakeLLM:
    embedding_model='test-embedding-v1'
    def __init__(self):self.calls=[]
    def embed_texts(self,texts):
        self.calls.extend(texts)
        return [[0.1,0.2,0.3] for _ in texts]


def test_chroma_resume_changed_and_removed_records(tmp_path,pg_database,monkeypatch):
    prepare(tmp_path,pg_database)
    monkeypatch.setenv('CHROMA_DB_PATH',str(tmp_path/'chroma'))
    llm=FakeLLM();rag=ComplaintRAG(llm_client=llm,db_url=pg_database,progress=False)
    assert rag.build_or_refresh_index()['records_indexed']==2
    rag.ensure_index_ready();llm.calls.clear()
    assert rag.build_or_refresh_index()['newly_indexed']==0
    assert llm.calls==[]
    before=dataset_version(pg_database)
    with psycopg.connect(pg_database) as c:
        c.execute('update complaints set "Consumer complaint narrative"=%s where "Complaint ID"=%s',('Changed detailed narrative about fees.','1111111'))
        c.execute('update complaints set has_meaningful_narrative=0 where "Complaint ID"=%s',('2222222',))
    assert dataset_version(pg_database)!=before
    with pytest.raises(RuntimeError,match='does not match'):rag.ensure_index_ready()
    result=rag.build_or_refresh_index()
    assert (result['updated_records'],result['removed_records'],result['records_indexed'])==(1,1,1)
    rag.ensure_index_ready()


def test_failed_embedding_blocks_partial_index(tmp_path,pg_database,monkeypatch):
    prepare(tmp_path,pg_database);monkeypatch.setenv('CHROMA_DB_PATH',str(tmp_path/'chroma'))
    llm=FakeLLM();rag=ComplaintRAG(llm_client=llm,db_url=pg_database,progress=False)
    llm.embed_texts=lambda texts: (_ for _ in ()).throw(RuntimeError('simulated failure'))
    with pytest.raises(RuntimeError,match='simulated'):rag.build_or_refresh_index()
    with pytest.raises(RuntimeError,match='incomplete'):rag.ensure_index_ready()

from datetime import date

import pandas as pd
import pytest

from data_processing import prepare_data, REQUIRED_COLUMNS
from rag import ComplaintRAG
from test_postgres import FakeLLM
from tool_calling import ComplaintToolAgent


@pytest.fixture
def scoped_rag(tmp_path, pg_database, monkeypatch):
    rows = []
    for i, (day, company) in enumerate([
        ('2025-07-31','Chase Bank'), ('2025-08-01','Chase Bank'),
        ('2025-08-31','Chase Bank'), ('2025-09-01','Chase Bank'),
        ('2025-08-15','Other Bank'),
    ]):
        rows.append([day,'Credit card','General','Fees','Interest',
                     'A detailed complaint narrative about unexpected fees.',company,'Closed',str(1111111+i)])
    path = tmp_path/'raw.csv'
    pd.DataFrame(rows, columns=REQUIRED_COLUMNS).to_csv(path,index=False)
    prepare_data(path,pg_database,start_date='2025-07-01',end_date='2025-09-30',summary_path=tmp_path/'summary.json')
    monkeypatch.setenv('CHROMA_DB_PATH', str(tmp_path/'chroma'))
    rag = ComplaintRAG(llm_client=FakeLLM(),db_url=pg_database,progress=False)
    rag.build_or_refresh_index()
    rag.llm.calls.clear()
    return rag


def test_scoped_search_includes_boundaries_excludes_other_company_and_month(scoped_rag):
    rows, warnings = scoped_rag.search('fees',company=' chase bank ',product='credit CARD',
                                      start_date='2025-08-01',end_date='2025-08-31',top_k=5)
    assert {r.complaint_id for r in rows} == {'1111112','1111113'}
    assert all(r.citable and r.company=='Chase Bank' and r.product=='Credit card' for r in rows)
    assert not warnings


def test_single_sided_dates_and_product_exclusion(scoped_rag):
    rag = scoped_rag
    collection = rag.chroma_client.get_collection(rag.collection_name)
    # Simulate a query backend returning an out-of-scope product: it cannot become evidence.
    from test_rag_phase2_local import make_rag
    filters=rag.resolve_filters(product='Credit card')
    items,_=rag._parse_query_result({'ids':[['2222222']], 'distances':[[0.1]],
        'documents':[['Some narrative']], 'metadatas':[[{'complaint_id':'2222222','product':'Mortgage'}]]})
    assert not rag.matches_filters(items[0],filters)
    rows,_=rag.search('fees',start_date='2025-09-01')
    assert {r.complaint_id for r in rows}=={'1111114'}
    rows,_=rag.search('fees',end_date='2025-07-31')
    assert {r.complaint_id for r in rows}=={'1111111'}


def test_empty_scope_does_not_embed_or_fall_back(scoped_rag):
    rows,warnings=scoped_rag.search('fees',company='Other Bank',end_date='2025-07-31')
    assert rows==[] and warnings[0]['type']=='no_matching_narratives'
    assert scoped_rag.llm.calls==[]


def test_postgres_chroma_scope_survives_reranking_and_threshold(scoped_rag, monkeypatch):
    from reranking import CohereReranker
    import yaml
    monkeypatch.setenv('RAG_RERANK_ENABLED','true')
    monkeypatch.setenv('COHERE_API_KEY','offline-only')
    monkeypatch.setenv('RAG_RERANK_MIN_SCORE','.6')
    bodies=[]
    def score(self, body):
        bodies.append(body)
        assert len(body['documents'])==2
        for doc in body['documents']:
            meta=yaml.safe_load(doc)
            assert meta['company']=='Chase Bank' and meta['product']=='Credit card'
            assert '2025-08-01' <= meta['date_received'] <= '2025-08-31'
            assert meta['issue']=='Fees' and meta['sub_issue']=='Interest'
        return {'results':[{'index':0,'relevance_score':.4},{'index':1,'relevance_score':.8}]}
    monkeypatch.setattr(CohereReranker,'_request',score)
    rows,warnings=scoped_rag.search('fees', company='Chase Bank', product='Credit card',
        start_date='2025-08-01',end_date='2025-08-31',issue='Fees',sub_issue='Interest')
    assert len(rows)==1 and rows[0].company=='Chase Bank'
    assert warnings[-1]['qualifying_count']==1 and len(bodies)==1
    assert rows[0].narrative=='A detailed complaint narrative about unexpected fees.'


@pytest.mark.parametrize('filters',[
    {'start_date':'2025-8-01'}, {'end_date':'2025-02-30'},
    {'start_date':'2025-09-01','end_date':'2025-08-01'},
    {'company':'Chase'}, {'product':'not a product'}, {'issue':'wrong issue'},
])
def test_invalid_filters_fail_without_embedding(scoped_rag,filters):
    with pytest.raises(ValueError):scoped_rag.search('fees',**filters)
    assert scoped_rag.llm.calls==[]


def test_legacy_metadata_upgrades_without_reembedding(scoped_rag):
    rag=scoped_rag
    collection=rag.chroma_client.get_collection(rag.collection_name)
    before=collection.get(include=['embeddings','metadatas','documents'])
    # Recreate a pre-filter collection, preserving its vectors and content hashes.
    rag.chroma_client.delete_collection(rag.collection_name)
    collection=rag.chroma_client.create_collection(rag.collection_name,metadata={
        'ready':True,'embedding_model':rag.embedding_model,
        'source_fingerprint':rag._fingerprint(rag._prepare_index_dataframe())})
    legacy=[{k:v for k,v in m.items() if k!='date_received_day'} for m in before['metadatas']]
    collection.add(ids=before['ids'],embeddings=before['embeddings'],documents=before['documents'],metadatas=legacy)
    with pytest.raises(RuntimeError):rag.ensure_index_ready()
    result=rag.build_or_refresh_index()
    assert result['metadata_updated']==5 and result['newly_indexed']==result['updated_records']==0
    assert rag.llm.calls==[]
    after=collection.get(ids=before['ids'],include=['embeddings','metadatas'])
    assert (before['embeddings']==after['embeddings']).all()
    assert all(m['date_received_day']==date.fromisoformat(m['date_received']).toordinal() for m in after['metadatas'])
    rag.ensure_index_ready()


def test_agent_exposes_and_applies_scope(scoped_rag):
    agent=ComplaintToolAgent.__new__(ComplaintToolAgent)
    agent.rag=scoped_rag
    spec=next(t['function'] for t in agent._tool_specs() if t['function']['name']=='retrieve_complaint_narratives')
    assert {'company','product','start_date','end_date'} <= spec['parameters']['properties'].keys()
    result=agent.retrieve_complaint_narratives('fees',company='chase bank',product='Credit card',start_date='2025-08-01',end_date='2025-08-31')
    assert result['filters']['company']=='Chase Bank'
    assert {r['complaint_id'] for r in result['rows']}=={'1111112','1111113'}
    assert result['filter_match_all']
    assert agent.retrieve_complaint_narratives('fees',company='Chase')['status']=='clarification'

from types import SimpleNamespace

import pandas as pd
import pytest

from data_processing import prepare_data
from llm import LLMClient
from test_postgres import source_file, prepare
from test_rag_phase2_local import make_rag
from test_text_sql import FakeClient, plan, analytics_reader
from text_to_sql import TextToSQL
from tools import ComplaintSQLTools


def test_whitespace_duplicates_are_cleaned_before_validation(tmp_path, pg_database):
    source = source_file(tmp_path)
    df = pd.read_csv(source, dtype=str)
    duplicate = df.iloc[[0]].copy()
    duplicate['Consumer complaint narrative'] = '  ' + duplicate['Consumer complaint narrative'] + '\n'
    pd.concat([df, duplicate]).to_csv(source, index=False)
    result = prepare_data(source, pg_database, summary_path=tmp_path/'summary.json')
    assert result['sql_population']['total_records'] == 3
    assert result['validation']['identical_duplicate_rows_removed'] == 1


def test_non_ascii_ids_rejected_before_database_write(tmp_path, pg_database):
    source = source_file(tmp_path)
    df = pd.read_csv(source, dtype=str)
    df.loc[0, 'Complaint ID'] = '١١١١١١١'
    df.to_csv(source, index=False)
    with pytest.raises(ValueError, match='invalid Complaint ID'):
        prepare_data(source, pg_database, summary_path=tmp_path/'summary.json')


def test_known_issue_absent_from_month_is_zero(tmp_path, pg_database):
    prepare(tmp_path, pg_database)
    result = ComplaintSQLTools(pg_database).get_complaint_count_by_issue(
        'Credit card', '2025-08-01', '2025-08-31', 'Fees or interest')
    assert result['count'] == 0


@pytest.mark.parametrize('metadata,document', [
    ({'complaint_id':'3333333'}, 'Some text'),
    (None, 'Some text'),
    ({'complaint_id':'2222222'}, ''),
])
def test_inconsistent_or_empty_sources_cannot_be_cited(tmp_path, monkeypatch, metadata, document):
    result = {'ids':[['2222222']], 'distances':[[0.1]],
              'documents':[[document]], 'metadatas':[[metadata]]}
    rag, llm = make_rag(tmp_path, monkeypatch, result)
    answer = rag.answer_question('Explain this complaint')
    assert not answer['retrieved'][0]['citable']
    assert llm.last_evidence is None


@pytest.mark.parametrize('top_k', [0, -1, True, 1.5, 101])
def test_invalid_retrieval_limits_fail_before_embedding(tmp_path, monkeypatch, top_k):
    rag, _ = make_rag(tmp_path, monkeypatch, {})
    with pytest.raises(ValueError, match='top_k'):
        rag.search('Question', top_k=top_k)


def test_embeddings_restore_input_order_and_reject_missing_indices():
    llm = LLMClient.__new__(LLMClient)
    llm.embedding_model = 'fake'
    items = [SimpleNamespace(index=1, embedding=[2]), SimpleNamespace(index=0, embedding=[1])]
    llm.client = SimpleNamespace(embeddings=SimpleNamespace(create=lambda **kwargs:SimpleNamespace(data=items)))
    assert llm.embed_texts(['first','second']) == [[1],[2]]
    items.pop()
    with pytest.raises(RuntimeError, match='indices'):
        llm.embed_texts(['first','second'])
    assert llm.embed_texts([]) == []


def test_semantic_configuration_fails_clearly(tmp_path, monkeypatch):
    import semantic
    path = tmp_path/'bad.yaml'
    monkeypatch.setattr(semantic, 'MODEL_PATH', path)
    for content in ['', '- list', 'version: 1\nviews: [bad]\nmetrics: [bad]']:
        path.write_text(content)
        with pytest.raises(ValueError):
            semantic.load_model()


def test_growth_comments_do_not_satisfy_metric_policy(analytics_reader):
    executor, _ = analytics_reader
    fake = FakeClient([plan('SELECT COUNT(*) AS n FROM analytics.complaint_facts /* analytics.monthly_metrics growth_pct */', metrics=['monthly_growth_pct'])]*2)
    result = TextToSQL(fake, executor).ask('Monthly growth?')
    assert result['status'] == 'error'
    assert any(m['role']=='assistant' for m in fake.requests[-1]['messages'])


def test_quoted_growth_query_is_accepted(analytics_reader):
    executor, _ = analytics_reader
    query = 'SELECT "growth_pct" FROM "analytics"."monthly_metrics" ORDER BY month'
    fake = FakeClient([plan(query, metrics=['monthly_growth_pct'])])
    result = TextToSQL(fake, executor).ask('Monthly growth?')
    assert result['rows'] == [{'growth_pct':None},{'growth_pct':100.0}]


def test_distribution_reports_truncation(tmp_path, pg_database):
    prepare(tmp_path, pg_database)
    result = ComplaintSQLTools(pg_database).get_issue_distribution(
        'Credit card', '2025-07-01', '2025-08-31', limit=1)
    assert len(result['rows']) == 1 and result['truncated']


def test_sql_declines_results_when_dataset_changed(analytics_reader):
    executor, _ = analytics_reader
    original = executor.execute
    calls = []
    def execute(query):
        result = original(query)
        calls.append(query)
        if len(calls) > 1:
            result['dataset_revision'] = 'changed'
        return result
    executor.execute = execute
    fake = FakeClient([plan('SELECT COUNT(*) AS total FROM analytics.complaint_facts')])
    result = TextToSQL(fake, executor).ask('How many complaints?')
    assert result['status'] == 'error' and 'Dataset changed' in result['error']


def test_index_stays_unready_when_source_changes_during_embedding(tmp_path, pg_database, monkeypatch):
    import psycopg
    from rag import ComplaintRAG
    from test_postgres import FakeLLM
    prepare(tmp_path, pg_database)
    monkeypatch.setenv('CHROMA_DB_PATH', str(tmp_path/'chroma'))
    llm = FakeLLM()
    embed = llm.embed_texts
    def mutate(texts):
        with psycopg.connect(pg_database) as conn:
            conn.execute('UPDATE complaints SET "Company" = %s', ('Changed bank',))
        return embed(texts)
    llm.embed_texts = mutate
    rag = ComplaintRAG(llm_client=llm, db_url=pg_database, progress=False)
    with pytest.raises(RuntimeError, match='Dataset changed during indexing'):
        rag.build_or_refresh_index()
    assert not rag.chroma_client.get_collection(rag.collection_name).metadata['ready']

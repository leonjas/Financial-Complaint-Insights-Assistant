import json
import secrets
import uuid
from types import SimpleNamespace

import pandas as pd
import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo
import pytest

from data_processing import prepare_data, REQUIRED_COLUMNS
from semantic import install_views, load_model
from sql_validation import validate_sql, SQLValidationError, SQLExecutor
from text_to_sql import TextToSQL
from test_postgres import prepare


@pytest.fixture
def analytics_reader(tmp_path, pg_database):
    prepare(tmp_path, pg_database)
    name='test_reader_'+uuid.uuid4().hex
    password=secrets.token_urlsafe(24)
    with psycopg.connect(pg_database, autocommit=True) as admin:
        admin.execute(sql.SQL('CREATE ROLE {} LOGIN PASSWORD {}').format(sql.Identifier(name),sql.Literal(password)))
    try:
        install_views(pg_database, reader_role=name)
        options=conninfo_to_dict(pg_database);options.update(user=name,password=password)
        yield SQLExecutor(make_conninfo(**options)),pg_database
    finally:
        with psycopg.connect(pg_database, autocommit=True) as admin:
            admin.execute(sql.SQL('DROP OWNED BY {}').format(sql.Identifier(name)))
            admin.execute(sql.SQL('DROP ROLE {}').format(sql.Identifier(name)))


@pytest.mark.parametrize('query',[
    'DELETE FROM analytics.complaint_facts',
    'SELECT * FROM analytics.complaint_facts; DROP TABLE public.complaints',
    'WITH d AS (DELETE FROM public.complaints RETURNING *) SELECT * FROM d',
    'SELECT * INTO tmp FROM analytics.complaint_facts',
    'SELECT * FROM analytics.complaint_facts FOR UPDATE',
    'SELECT * FROM public.complaints',
    'SELECT * FROM pg_catalog.pg_authid',
    "SELECT pg_read_file('/etc/passwd') FROM analytics.complaint_facts",
    'SELECT pg_catalog.pg_sleep(10) FROM analytics.complaint_facts',
    "SELECT set_config('statement_timeout','0',false) FROM analytics.complaint_facts",
    'SELECT missing_column FROM analytics.complaint_facts',
    'SELECT company::regclass FROM analytics.complaint_facts',
    'WITH RECURSIVE c AS (SELECT * FROM analytics.complaint_facts UNION ALL SELECT * FROM c) SELECT * FROM c',
    "SELECT * FROM dblink('secret','SELECT 1') AS a(x int)",
    'SELECT * FROM other_database.analytics.complaint_facts',
])
def test_reject_unauthorized_sql(query):
    with pytest.raises(SQLValidationError):validate_sql(query)


def test_verified_queries_and_window_ctes_parse():
    for item in load_model()['verified_queries']:validate_sql(item['sql'])
    validate_sql('WITH ranked AS (SELECT company, COUNT(*) n FROM analytics.complaint_facts GROUP BY company) SELECT company, n, RANK() OVER(ORDER BY n DESC) AS ranking FROM ranked')
    validate_sql("SELECT date_trunc('month', received_date)::date AS month, ROUND(100.0 * COUNT(*) / NULLIF(SUM(COUNT(*)) OVER(),0),2) AS share FROM analytics.complaint_facts GROUP BY 1")


def test_restricted_role_counts_views_and_real_permissions(analytics_reader):
    runner, admin_url=analytics_reader
    result=runner.execute('SELECT COUNT(*) AS total FROM analytics.complaint_facts')
    assert result['rows']==[{'total':3}]
    monthly=runner.execute('SELECT month, complaint_count, previous_count, growth_pct FROM analytics.monthly_metrics ORDER BY month')['rows']
    assert monthly==[
        {'month':'2025-07-01','complaint_count':1,'previous_count':None,'growth_pct':None},
        {'month':'2025-08-01','complaint_count':2,'previous_count':1,'growth_pct':100.0},
    ]
    for statement in ['SELECT * FROM public.complaints','DELETE FROM analytics.complaint_facts','CREATE TABLE public.forbidden(id int)']:
        with psycopg.connect(runner.db_url) as conn:
            with pytest.raises(psycopg.errors.InsufficientPrivilege):conn.execute(statement)
    with pytest.raises(SQLValidationError,match='restricted'):
        SQLExecutor(admin_url).execute('SELECT * FROM analytics.dataset_info')
    bounded=SQLExecutor(runner.db_url,row_limit=2).execute('SELECT complaint_id FROM analytics.complaint_facts ORDER BY complaint_id')
    assert len(bounded['rows'])==2 and bounded['truncated']


def test_month_gaps_zero_denominator_and_partial_coverage(analytics_reader,tmp_path):
    runner,admin_url=analytics_reader
    rows=[['2026-01-15','Credit card','General','Fees','Other','A detailed enough test complaint narrative.','Bank','Closed','1111111'],
          ['2026-03-05','Credit card','General','Fees','Other','A detailed enough test complaint narrative.','Bank','Closed','2222222']]
    path=tmp_path/'replacement.csv';pd.DataFrame(rows,columns=REQUIRED_COLUMNS).to_csv(path,index=False)
    prepare_data(path,admin_url,start_date='2026-01-01',end_date='2026-03-31',summary_path=tmp_path/'report.json')
    result=runner.execute('SELECT complaint_count, growth_pct FROM analytics.monthly_metrics ORDER BY month')['rows']
    assert result==[{'complaint_count':1,'growth_pct':None},{'complaint_count':0,'growth_pct':-100.0},{'complaint_count':1,'growth_pct':None}]
    prepare_data(path,admin_url,start_date='2026-01-15',end_date='2026-03-10',summary_path=tmp_path/'report.json')
    result=runner.execute('SELECT is_complete_month, growth_pct FROM analytics.monthly_metrics ORDER BY month')['rows']
    assert [r['growth_pct'] for r in result]==[None,None,None]
    assert [r['is_complete_month'] for r in result]==[False,True,False]


class FakeClient:
    def __init__(self, plans):
        self.plans=iter(plans);self.requests=[]
        self.chat=SimpleNamespace(completions=SimpleNamespace(create=self.create))
    def create(self,**kwargs):
        self.requests.append(kwargs)
        msg=SimpleNamespace(content=json.dumps(next(self.plans)),refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)],usage=None)


def plan(query='',status='query',metrics=None):
    return {'status':status,'sql':query,'explanation':'Count records in the prepared scope.', 'metrics':metrics or ['complaint_count'],'assumptions':[]}


def test_generation_executes_model_sql_and_retries_once(analytics_reader):
    runner,_=analytics_reader
    fake=FakeClient([plan('DELETE FROM public.complaints'),plan('SELECT COUNT(*) AS total FROM analytics.complaint_facts')])
    result=TextToSQL(fake,runner).ask('How many complaints?')
    assert result['rows']==[{'total':3}] and len(result['attempts'])==2
    assert fake.requests[0]['response_format']['json_schema']['strict'] is True
    assert 'monthly_growth_pct' in fake.requests[0]['messages'][0]['content']
    fake=FakeClient([plan('DELETE FROM public.complaints')]*2)
    assert TextToSQL(fake,runner).ask('Delete data')['status']=='error'
    assert runner.execute('SELECT COUNT(*) AS n FROM analytics.complaint_facts')['rows'][0]['n']==3


def test_ambiguous_query_requests_clarification_without_sql(analytics_reader):
    runner,_=analytics_reader
    fake=FakeClient([plan(status='clarification')])
    result=TextToSQL(fake,runner).ask('Which bank improved most?')
    assert result['status']=='clarification' and result['rows']==[] and result['sql']==''


def test_agent_dispatches_generated_sql_and_accounts_for_nested_usage():
    from tool_calling import ComplaintToolAgent
    from test_flexible_analytics import Message
    agent=ComplaintToolAgent.__new__(ComplaintToolAgent)
    agent.model='fake'
    agent.data_scope={'total_records':3,'narrative_records':2,'products':['Credit card'],'start_date':'2025-07-01','end_date':'2025-08-03'}
    seen=[]
    def query(question):
        seen.append(question)
        return {'status':'ok','sql':'SELECT COUNT(*) AS n FROM analytics.complaint_facts',
                'rows':[{'n':3}], 'usage':{'prompt_tokens':10,'completion_tokens':5,'total_tokens':15}}
    agent.tool_registry={'query_complaints':query}
    sequence=iter([Message('query_complaints',{'question':'How many complaints?'}),Message(content='There are 3 complaints.')])
    def create(**kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(message=next(sequence))],usage=None)
    agent.client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    result=agent.ask('How many complaints?')
    assert seen==['How many complaints?']
    assert result['usage']['total_tokens']==15
    assert result['tool_calls'][0]['result']['sql'].startswith('SELECT')


def test_agent_loop_is_bounded_and_handles_invalid_json():
    from tool_calling import ComplaintToolAgent
    from test_flexible_analytics import Message
    agent=ComplaintToolAgent.__new__(ComplaintToolAgent);agent.model='fake';agent.tool_registry={}
    agent.data_scope={'total_records':3,'narrative_records':2,'products':['Credit card'],'start_date':'2025-07-01','end_date':'2025-08-03'}
    choices=[]
    def create(**kwargs):
        choices.append(kwargs['tool_choice'])
        if kwargs['tool_choice']=='none':msg=Message(content='Could not establish the requested result.')
        else:
            msg=Message('unknown',{});msg.tool_calls[0].function.arguments='not JSON'
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)],usage=None)
    agent.client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    result=agent.ask('Unknown calculation')
    assert len(result['tool_calls'])==6 and choices[-1]=='none'
    assert all('error' in c['result'] for c in result['tool_calls'])


@pytest.mark.parametrize('limit', [0,1,5,25])
def test_ranking_sql_excludes_missing_names_sorts_ties_and_displays_top_n(analytics_reader,tmp_path,limit):
    from tool_calling import ComplaintToolAgent
    runner,admin_url=analytics_reader
    companies=[f'Bank {i:02d}' for i in reversed(range(30))]+[None,None,None,'   ']
    records=[['2025-07-01','Credit card','General','Fees','Other',
              'A complete synthetic narrative for ranking tests.',company,'Closed',str(7100000+i)]
             for i,company in enumerate(companies)]
    path=tmp_path/'ranking.csv';pd.DataFrame(records,columns=REQUIRED_COLUMNS).to_csv(path,index=False)
    prepare_data(path,admin_url,start_date='2025-01-01',end_date='2025-12-31',summary_path=tmp_path/'summary.json')
    query=("SELECT company, COUNT(*) AS complaint_count FROM analytics.complaint_facts "
           "WHERE product='Credit card' AND received_date BETWEEN '2025-01-01' AND '2025-12-31' "
           "AND company IS NOT NULL AND TRIM(company) <> '' "
           f"GROUP BY company ORDER BY complaint_count DESC, company ASC LIMIT {limit}")
    result=TextToSQL(FakeClient([plan(query)]),runner).ask(f'Which {limit} companies have most complaints in 2025? Exclude missing names and sort ties by name.')
    assert result['status']=='ok' and result['query_limit']==limit
    assert [r['company'] for r in result['rows']]==[f'Bank {i:02d}' for i in range(limit)]
    call={'tool_name':'query_complaints','result':result}
    answer=ComplaintToolAgent._render_sql_results([call])
    assert answer.count('| Bank ')==limit
    assert 'NULL |' not in answer and 'First 20' not in answer
    capped=SQLExecutor(runner.db_url,row_limit=2).execute(query.replace(f'LIMIT {limit}','LIMIT 25'))
    assert capped['query_limit']==25 and capped['truncated'] and len(capped['rows'])==2


def test_only_top_level_literal_sql_limit_controls_display(analytics_reader):
    runner,_=analytics_reader
    result=runner.execute('WITH c AS (SELECT complaint_id FROM analytics.complaint_facts LIMIT 1) SELECT complaint_id FROM c')
    assert result['query_limit'] is None
    result=runner.execute('SELECT complaint_id FROM analytics.complaint_facts LIMIT 2 OFFSET 1')
    assert result['query_limit']==2 and len(result['rows'])==2

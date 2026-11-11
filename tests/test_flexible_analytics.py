import json
from types import SimpleNamespace

import pandas as pd
import pytest

from data_processing import prepare_data, REQUIRED_COLUMNS
from tools import ComplaintSQLTools
from tool_calling import ComplaintToolAgent


@pytest.fixture
def analytics(tmp_path, pg_database):
    rows = []
    for i, (date, company, issue, narrative) in enumerate([
        ('2026-01-10', 'Bank A', 'Fees', 'The bank ignored my requests to reverse this charge.'),
        ('2026-01-11', 'Bank A', 'Purchase', 'A detailed purchase complaint about refund delays.'),
        ('2026-02-10', 'Bank A', 'Purchase', ''),
        ('2026-01-12', 'Bank B', 'Fees', 'The bank ignored my repeated requests to resolve fees.'),
        ('2026-02-12', None, 'Purchase', 'A detailed complaint regarding an unresolved purchase.'),
    ]):
        rows.append([date, 'Credit card', 'General', issue, 'Other', narrative, company, 'Closed', str(1111111+i)])
    path = tmp_path/'raw.csv'
    pd.DataFrame(rows, columns=REQUIRED_COLUMNS).to_csv(path, index=False)
    prepare_data(path, pg_database, start_date='2026-01-01', end_date='2026-02-28', summary_path=tmp_path/'summary.json')
    return ComplaintSQLTools(pg_database)


def dates():
    return dict(start_date='2026-01-01', end_date='2026-02-28')


def test_company_ranking_percentage_and_limit(analytics):
    result = analytics.analyze_complaints(**dates(), group_by=['company'], limit=1)
    assert result['matched_total'] == 5 and result['matched_narrative_total'] == 4
    assert result['truncated'] is True
    assert result['rows'] == [{'company':'Bank A', 'complaint_count':3, 'narrative_count':2, 'percent_of_matched_complaints':60.0}]
    result = analytics.analyze_complaints(**dates(), group_by=['company'])
    assert any(r['company'] is None and r['complaint_count']==1 for r in result['rows'])
    assert sum(r['complaint_count'] for r in result['rows'])==5


def test_composed_filters_time_groups_and_total(analytics):
    result = analytics.analyze_complaints(**dates(), filters={'company':['bank a','BANK B'], 'issue':['Fees']})
    assert result['matched_total']==2 and result['rows'][0]['complaint_count']==2
    assert result['rows'][0]['percent_of_matched_complaints']==100
    result = analytics.analyze_complaints(**dates(), group_by=['month','company'], filters={'company':['Bank A']}, order_by='group_asc')
    assert [(r['month'],r['company'],r['complaint_count']) for r in result['rows']]==[('2026-01','Bank A',2),('2026-02','Bank A',1)]
    result = analytics.analyze_complaints(start_date='2026-02-01',end_date='2026-02-28',filters={'company':['Bank B']})
    assert result['matched_total']==0 and result['rows'][0]['percent_of_matched_complaints'] is None


@pytest.mark.parametrize('kwargs', [
    {'group_by':['company; DROP TABLE complaints']},
    {'group_by':['company','company']},
    {'filters':{'state':['CA']}},
    {'filters':{'company':["Bank A' OR 1=1 --"]}},
    {'filters':{'company':[]}},
    {'order_by':'COUNT(*) DESC; DROP TABLE complaints'},
    {'limit':101},
])
def test_reject_invalid_query_plans_without_changing_data(analytics, kwargs):
    assert 'error' in analytics.analyze_complaints(**dates(), **kwargs)
    assert analytics.analyze_complaints(**dates())['matched_total']==5


def test_narrative_concept_without_label_is_unresolved_not_zero(analytics):
    for method in [analytics.get_complaint_count_filtered, analytics.get_issue_distribution]:
        result = method(product='Credit card', **dates(), issue_keyword='ignored')
        assert result['status']=='category_definition_needed'
        assert result['concept_count_established'] is False
        assert result['category_label_matches']==0 and 'count' not in result
        assert result['category_options']
        assert 'retrieve_complaint_narratives' in result['next_step']
    # A label match remains a genuine exact predicate count.
    assert analytics.get_complaint_count_filtered(product='Credit card', **dates(), issue_keyword='Fees')['count']==2


class Message:
    def __init__(self, name=None, arguments=None, content=None):
        self.content=content
        self.tool_calls=[SimpleNamespace(id=name, function=SimpleNamespace(name=name, arguments=json.dumps(arguments)))] if name else []
    def model_dump(self):
        return {'role':'assistant','content':self.content,'tool_calls':[
            {'id':t.id,'type':'function','function':{'name':t.function.name,'arguments':t.function.arguments}} for t in self.tool_calls]}


def test_agent_receives_unresolved_result_then_requests_evidence(analytics):
    # Scripted provider tests orchestration, not the quality of a real model's decisions.
    agent=ComplaintToolAgent.__new__(ComplaintToolAgent)
    agent.model='fake'
    agent.data_scope={'total_records':5,'narrative_records':4,'products':['Credit card'],'start_date':'2026-01-10','end_date':'2026-02-12'}
    agent.tool_registry={
        'get_complaint_count_filtered':analytics.get_complaint_count_filtered,
        'retrieve_complaint_narratives':lambda question: {'rows':[{'complaint_id':'1111111','excerpt':'The bank ignored my requests.'}], 'scope':'whole corpus'},
        'analyze_complaints':analytics.analyze_complaints,
    }
    seen=[]
    def create(**kwargs):
        seen.append(kwargs)
        if len(seen)==1:
            msg=Message('get_complaint_count_filtered', dict(product='Credit card',**dates(),issue_keyword='ignored'))
        elif len(seen)==2:
            result=json.loads(kwargs['messages'][-1]['content'])
            assert result['status']=='category_definition_needed' and 'count' not in result
            msg=Message('retrieve_complaint_narratives', {'question':'customers being ignored'})
        else:
            msg=Message(content='An example describes being ignored (#1111111). An exact concept count is not established.')
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)
    agent.client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    result=agent.ask('How many customers were ignored?')
    assert [c['tool_name'] for c in result['tool_calls']]==['get_complaint_count_filtered','retrieve_complaint_narratives']
    assert 'quantitative result was not established' in result['final_answer']
    assert 'analyze_complaints' in [t['function']['name'] for t in seen[0]['tools']]

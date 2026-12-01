"""Local-only regressions for population totals, task separation and narrow scope proof."""
import copy
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import sqlglot
from sqlglot import exp

from tools import ComplaintSQLTools
from tool_calling import ComplaintToolAgent
from sql_validation import population_scope
from test_application_safeguards import agent, scripted_routing_turn, routing_scope, routing_rag_result


SCOPE = {'start_date':'2025-07-01','end_date':'2025-07-31','product':['credit card']}
QUESTION = 'How many credit-card complaints arrived in July 2025, and what difficulties do consumers describe?'
FINDINGS = 'Key Findings\n\n1. Reported billing difficulties (#1111111).'


def count_call(value, scope=None, name='get_complaint_count'):
    return {'tool_name':name,'result':{'count':value,'population_analysis':True,
            'evidence_scope':copy.deepcopy(SCOPE if scope is None else scope)}}


def rag_call(scope=None):
    return {'tool_name':'retrieve_complaint_narratives','result':{'status':'ok',
            'evidence_scope':copy.deepcopy(SCOPE if scope is None else scope),
            'rows':[{'complaint_id':'1111111','citable':True}]}}


COVERAGE={'scope_start':'2025-01-01','scope_end':'2025-12-31','revision':'fixture'}
BASE="SELECT COUNT(*) FROM analytics.complaint_facts WHERE received_date BETWEEN '2025-07-01' AND '2025-07-31' AND "


class Labels:
    def __init__(self,first=None,second=None):
        default={'rows':[{'product':'Credit card'}],'dataset_revision':'fixture','truncated':False}
        self.results=[copy.deepcopy(default if first is None else first),copy.deepcopy(default if second is None else second)]
        self.queries=[]
    def execute(self,query):
        self.queries.append(query)
        return self.results.pop(0)


def prove(predicate,executor=None):
    reasons=[]
    scope=population_scope(sqlglot.parse_one(BASE+predicate,read='postgres'),COVERAGE,['Credit card'],executor=executor,diagnostics=reasons)
    return scope,reasons


def test_literal_ilike_uses_database_predicate_and_checks_canonical_equivalence():
    executor=Labels();scope,reasons=prove("product ILIKE 'credit CARD'",executor)
    assert scope==SCOPE and not reasons and len(executor.queries)==2
    assert "product ILIKE 'credit CARD'" in executor.queries[0]
    assert "LOWER(product) = 'credit card'" in executor.queries[1]


@pytest.mark.parametrize('predicate',["product ILIKE 'Credit%'","product ILIKE 'Credit_card'",
    "product ILIKE 'Credit\\card'", "product ILIKE 'Credit card' ESCAPE '!'",
    "product NOT ILIKE 'Credit card'", "product ILIKE 'Credit card' OR product='Other'",
    "LOWER(product) ILIKE 'credit card'", "product ILIKE 'Crédit card'",'product ILIKE company'])
def test_unsupported_ilike_does_not_become_an_exact_scope(predicate):
    executor=Labels();scope,reasons=prove(predicate,executor)
    assert scope is None and reasons and not executor.queries


@pytest.mark.parametrize('first,second',[
    ({'rows':[]},None),({'rows':[{'product':'Credit card'}],'truncated':True},None),
    ({'rows':[{'product':'Credit card'}],'dataset_revision':'stale'},None),
    (None,{'rows':[{'product':'Other'}],'dataset_revision':'fixture'}),
    (None,{'rows':[{'product':'Credit card'}],'dataset_revision':'stale'}),
])
def test_ilike_requires_complete_matching_revision_and_equivalence(first,second):
    scope,reasons=prove("product ILIKE 'Credit card'",Labels(first,second))
    assert scope is None and reasons


def test_literal_ilike_requires_database_proof():
    scope,reasons=prove("product ILIKE 'Credit card'")
    assert scope is None and 'database label resolution' in reasons[0]


@pytest.mark.parametrize('query',[
 'WITH x AS (SELECT * FROM analytics.complaint_facts) SELECT COUNT(*) FROM x',
 'SELECT COUNT(*) FILTER(WHERE has_narrative) FROM analytics.complaint_facts',
 'SELECT company, COUNT(*) FROM analytics.complaint_facts GROUP BY company HAVING COUNT(*)>10',
])
def test_complex_scopes_stay_unknown_with_explicit_diagnostics(query):
    reasons=[]
    assert population_scope(sqlglot.parse_one(query,read='postgres'),COVERAGE,['Credit card'],diagnostics=reasons) is None
    assert reasons and 'unsupported_query_shape' in reasons[0]


@pytest.mark.parametrize('query,verified,scope_known',[
 ("SELECT COUNT(*) AS n FROM analytics.complaint_facts WHERE product ILIKE 'Credit card'",0,True),
 ("SELECT COUNT(*) AS n FROM analytics.monthly_metrics",None,True),
 ("SELECT COUNT(*) AS n FROM analytics.complaint_facts GROUP BY company",None,True),
 ("WITH x AS (SELECT * FROM analytics.complaint_facts) SELECT COUNT(*) AS n FROM x",None,False),
 ("SELECT COUNT(*) FILTER(WHERE has_narrative) AS n FROM analytics.complaint_facts",None,False),
])
def test_text_sql_propagates_scope_diagnostics_and_only_certifies_direct_population_counts(monkeypatch,query,verified,scope_known):
    import text_to_sql
    from test_text_sql import FakeClient,plan
    monkeypatch.setattr(text_to_sql,'category_context',lambda *args:{'groups':{'products':{'rows':[{'product':'Credit card'}]}}})
    requests=[]
    def execute(statement):
        requests.append(statement)
        if 'dataset_info' in statement:return {'rows':[COVERAGE]}
        if statement.startswith('SELECT DISTINCT'):return {'rows':[{'product':'Credit card'}],'dataset_revision':'fixture'}
        return {'status':'ok','rows':[{'n':0}],'columns':['n'],'truncated':False,'dataset_revision':'fixture'}
    result=text_to_sql.TextToSQL(FakeClient([plan(query)]),SimpleNamespace(execute=execute)).ask('How many complaints?')
    assert result['status']=='ok',result
    assert result['verified_total']==verified
    assert bool(result['evidence_scope'])==scope_known
    assert bool(result['scope_diagnostics'])== (not scope_known)
    if verified==0:
        assert any(' ILIKE ' in q and q.startswith('SELECT DISTINCT') for q in requests)
        assert any('LOWER(product)' in q for q in requests)


def test_ilike_probe_failure_is_diagnostic_not_unhandled():
    class Failure:
        def execute(self,query):raise RuntimeError('local fixture')
    scope,reasons=prove("product ILIKE 'Credit card'",Failure())
    assert scope is None and reasons==['unverified_ilike: database label resolution failed.']


def test_ilike_preserves_company_and_exact_issue_filters():
    labels=Labels(first={'rows':[{'company':'JPMORGAN CHASE & CO.'}],'dataset_revision':'fixture'},
                  second={'rows':[{'company':'JPMORGAN CHASE & CO.'}],'dataset_revision':'fixture'})
    scope,reasons=prove("product = 'Credit card' AND company ILIKE 'JPMORGAN CHASE & CO.' AND issue = 'Fees or interest'",labels)
    assert not reasons
    assert scope=={**SCOPE,'company':['jpmorgan chase & co.'],'issue':['fees or interest']}


@pytest.mark.parametrize('count', [0, 47, 8105, 123456])
@pytest.mark.parametrize('question', [QUESTION, 'Give the figures and consumer experiences.', 'What about July?'])
def test_statistics_are_tool_owned_independent_of_question_wording(count, question):
    raw = 'There were 9,378 complaints.\n\n' + FINDINGS
    answer, errors = agent()._validate_answer(raw, [count_call(count), rag_call()], question=question)
    assert '**' + format(count, ',') + '**' in answer and '9,378' not in answer
    assert 'Reported billing difficulties' in answer and '#1111111' in answer and not errors


@pytest.mark.parametrize('raw', ['9,378 complaints.', 'Nine thousand complaints.', 'An invented explanation.'])
def test_sql_only_uses_returned_zero_without_recycling_generated_prose(raw):
    answer, errors = agent()._validate_answer(raw, [count_call(0)])
    assert '**0**' in answer and raw not in answer and not errors


@pytest.mark.parametrize('detail', [
    'A consumer reported an incorrect $35 charge.',
    'A consumer contacted the bank on July 12, 2025.',
    'The consumer waited 30 days for a response.',
    'One consumer waited thirty days for a response.',
    'The consumer disputed two purchases.',
    'A number of complaints describe delayed responses.',
    'The bank refunded half of the disputed amount.',
])
@pytest.mark.parametrize('layout', ['{} (#1111111)', '{}\nSupporting complaints: #1111111',
                                  '## Consumer experiences\n\n1. **A reported difficulty**\n{}\n\nSupporting complaints: #1111111'])
def test_cited_qualitative_paraphrases_and_numerical_details_survive(detail, layout):
    raw = layout.format(detail)
    answer, errors = agent()._validate_answer(raw, [count_call(8105), rag_call()], question=QUESTION)
    assert detail in answer and '#1111111' in answer and '**8,105**' in answer and not errors


@pytest.mark.parametrize('body', [
    'Supporting complaints: #1111111',
    'Key Findings\n\nSupporting complaints: **#1111111**',
    '1. **Dispute handling**\nSupporting complaints: #1111111',
    '## Findings\n#1111111\n\nComplaint IDs: #1111111',
])
def test_citations_alone_are_not_successful_findings(body):
    answer, errors = agent()._validate_answer(body, [count_call(8105), rag_call()])
    assert '**8,105**' in answer and errors and 'No cited narrative findings' in answer


@pytest.mark.parametrize('body', ['Unsupported finding.', 'A fee (#9999999).'])
def test_missing_or_unretrieved_citations_still_fail(body):
    answer, errors = agent()._validate_answer(body, [count_call(8105), rag_call()])
    assert errors and body not in answer


@pytest.mark.parametrize('scope', [None, {**SCOPE, 'company':['other bank']},
                                 {**SCOPE, 'end_date':'2025-08-31'}])
def test_statistics_do_not_bypass_scope_proof(scope):
    sql = count_call(8105); sql['result']['evidence_scope'] = scope
    answer, errors = agent()._validate_answer(FINDINGS, [sql, rag_call()])
    assert errors and 'matching scope' in ' '.join(errors)
    assert 'Reported billing difficulties' not in answer


def test_multiple_statistics_and_discovery_do_not_disable_deterministic_display():
    discovery = {'tool_name':'list_issue_subissue_values', 'result':{'rows':[{'issue':'Fees'}]}}
    answer, errors = agent()._validate_answer(FINDINGS,
        [discovery, count_call(12), count_call(15), rag_call()])
    assert '**12**' in answer and '**15**' in answer and 'Reported billing difficulties' in answer
    assert not errors


def test_eligible_and_all_complaints_keep_distinct_labels():
    call = {'tool_name':'analyze_complaints', 'result':{'status':'ok', 'group_by':[],
        'matched_total':20, 'matched_narrative_total':7, 'rows':[{'complaint_count':20, 'narrative_count':7}],
        'population_analysis':True, 'evidence_scope':SCOPE}}
    answer, errors = agent()._validate_answer('There are twenty eligible complaints.', [call])
    assert 'Matching complaints: **20**' in answer
    assert 'Matching complaints with eligible narratives: **7**' in answer and not errors


def test_sql_table_preserves_order_nulls_metrics_and_truncation():
    call = {'tool_name':'query_complaints', 'result':{'status':'ok', 'rows':[
        {'company':'Bank | A', 'growth_pct':None}, {'company':'Bank B', 'growth_pct':-2.3}],
        'truncated':True, 'definition':'Percent change from previous period.'}}
    answer, errors = agent()._validate_answer('Growth was zero.', [call])
    assert 'NULL' in answer and '-2.3' in answer and 'Growth was zero' not in answer
    assert 'Bank \\| A' in answer and answer.index('Bank \\| A') < answer.index('Bank B')
    assert 'not the complete result set' in answer and not errors


@pytest.mark.parametrize('rows, expected', [([],0), ([('2025-07-01',300),('2025-07-02',7805)],8105)])
def test_trend_total_is_computed_by_code_and_displayed_with_buckets(rows, expected):
    tool=ComplaintSQLTools.__new__(ComplaintSQLTools)
    tool._date_range=lambda *args:('2025-07-01','2025-07-31',None)
    queries=[]
    cursor=SimpleNamespace(execute=lambda query,args:queries.append(query),fetchall=lambda:rows)
    @contextmanager
    def conn(): yield SimpleNamespace(cursor=lambda:cursor)
    tool._conn=conn
    result=tool.get_complaint_trend('Credit card','2025-07-01','2025-07-31','day')
    assert result['total_count']==expected and 'LIMIT' not in queries[0]
    result.update(population_analysis=True,evidence_scope=SCOPE)
    answer, errors=agent()._validate_answer('9,378 complaints\n'+FINDINGS,
        [{'tool_name':'get_complaint_trend','result':result},rag_call()])
    assert '**'+format(expected,',')+'**' in answer and not errors and '9,378' not in answer
    if rows:
        assert '2025-07-01' in answer and '7805' in answer


def test_multiline_findings_keep_distinct_citations_and_uncited_theme_is_not_attached():
    rag = rag_call(); rag['result']['rows'].append({'complaint_id':'2222222','citable':True})
    raw = ('1. **Uncited finding**\nAn uncited assertion.\n\n'
           '2. **Fees**\nA consumer disputed a $35 fee.\nSupporting complaints: #1111111\n\n'
           '3. **Delays**\nAnother consumer waited thirty days.\nSupporting complaints: #2222222')
    answer, errors=agent()._validate_answer(raw,[count_call(4),rag])
    assert 'An uncited assertion' not in answer
    assert 'A consumer disputed a $35 fee.\nSupporting complaints: #1111111' in answer
    assert 'Another consumer waited thirty days.\nSupporting complaints: #2222222' in answer
    assert not errors


def test_pure_rag_and_no_tool_answers_remain_unchanged():
    raw='A consumer reported a $35 fee (#1111111).'
    assert agent()._validate_answer(raw,[rag_call()]) == (raw,[])
    assert agent()._validate_answer('Please specify the dates.',[]) == ('Please specify the dates.',[])


def test_literal_category_count_discloses_its_filter_without_claiming_exact_rag_scope():
    call = {'tool_name':'get_complaint_count_filtered', 'result':{'count':4,
        'product':'Credit card', 'effective_start_date':'2025-07-01', 'effective_end_date':'2025-07-31',
        'issue_keyword':'fees', 'evidence_scope':None, 'population_analysis':True}}
    answer, errors = agent()._validate_answer('There are four.', [call])
    assert '**4**' in answer and 'issue keyword: fees' in answer and not errors
    _, errors = agent()._validate_answer(FINDINGS, [call, rag_call()])
    assert errors and 'matching scope' in ' '.join(errors)




@pytest.mark.parametrize('counts,expected', [
    ([8105, 7919], [-2.29]), ([12, 18], [50.0]), ([8, 0, 4], [-100.0, None]),
    ([0, 0], [None]), ([7, 7], [0.0]),
])
def test_trend_derivations_survive_sql_only_and_combined_rendering(counts, expected):
    tool = ComplaintSQLTools.__new__(ComplaintSQLTools)
    tool._date_range = lambda *args: ('2025-07-01', '2025-09-30', None)
    rows = [(f'2025-{7+i:02d}', count) for i, count in enumerate(counts)]
    cursor = SimpleNamespace(execute=lambda *args: None, fetchall=lambda: rows)
    @contextmanager
    def conn():
        yield SimpleNamespace(cursor=lambda: cursor)
    tool._conn = conn
    result = tool.get_complaint_trend('Credit card', '2025-07-01', '2025-09-30', 'month')
    assert result['total_count'] == sum(counts)
    assert [r['percentage_change'] for r in result['rows'][1:]] == expected
    assert result['rows'][0]['count_change'] is None
    assert [r['count_change'] for r in result['rows'][1:]] == [b-a for a,b in zip(counts, counts[1:])]
    result.update(population_analysis=True, evidence_scope=SCOPE)
    call = {'tool_name':'get_complaint_trend', 'result':result}
    for extra in ([], [rag_call()]):
        answer, errors = agent()._validate_answer('Invented total: 9378.\n\n' + (FINDINGS if extra else ''), [call]+extra)
        assert not errors and '9378' not in answer
        if extra:
            assert 'percentage' in answer and 'NULL' in answer and 'zero denominator' in answer
            for value in expected:
                assert ('NULL' if value is None else str(value)) in answer
            assert 'Reported billing difficulties' in answer
        else:
            assert 'July 2025' in answer and 'August 2025' in answer and 'NULL' not in answer
            for value in expected:
                if value is None:
                    assert 'undefined' in answer or '—' in answer
                else:
                    assert f'{abs(value):.2f}%' in answer


def test_verified_total_does_not_hide_other_sql_statistics():
    call = {'tool_name':'query_complaints', 'result':{'status':'ok', 'verified_total':12,
        'rows':[{'total':12, 'percentage':40.0, 'growth_rate':None}]}}
    answer, errors = agent()._validate_answer('An incorrect percentage: 99%.', [call])
    assert not errors and '**12**' in answer and '40.0' in answer and 'NULL' in answer
    assert '99%' not in answer
    # Ungrouped analytics can also return a percentage; it must not be suppressed.
    call = {'tool_name':'analyze_complaints', 'result':{'status':'ok', 'group_by':[],
        'matched_total':12, 'matched_narrative_total':4,
        'rows':[{'complaint_count':12,'narrative_count':4,'percent_of_matched_complaints':100.0}]}}
    answer, errors = agent()._validate_answer('', [call])
    assert '100.0' in answer and '**12**' in answer and '**4**' in answer and not errors


@pytest.mark.parametrize('label', ['#1111111', 'Complaint 1111111', 'Complaint ID: 1111111',
                                  'Complaint ID 1111111', '**Complaint 1111111**'])
def test_explicit_source_labels_are_shared_by_validation_rendering_and_ui(label):
    from app import extract_complaint_ids_from_text
    from llm import cited_complaint_ids
    raw = 'A consumer reports a $35 fee on July 12 and a thirty-day delay ('+label+').'
    assert cited_complaint_ids(raw) == {'1111111'}
    assert extract_complaint_ids_from_text(raw) == ['1111111']
    assert agent()._validate_answer(raw,[rag_call()]) == (raw, [])
    rendered, errors = agent()._validate_answer(raw,[count_call(12),rag_call()])
    assert not errors and '$35' in rendered and 'thirty-day' in rendered and label in rendered


@pytest.mark.parametrize('raw', ['A balance of $1111111.', 'Received 1111111 messages.',
                               'A claim (Complaint 9999999).', 'A claim (#9999999).'])
def test_numbers_and_unretrieved_labeled_ids_cannot_authorize_narrative_claims(raw):
    from app import extract_complaint_ids_from_text
    answer, errors = agent()._validate_answer(raw, [rag_call()])
    assert errors and answer != raw
    if '9999999' not in raw:
        assert extract_complaint_ids_from_text(raw) == []


def test_explicit_id_labels_do_not_turn_citation_only_output_into_findings():
    for raw in ('Complaint 1111111', 'Supporting complaints: Complaint 1111111'):
        rendered, errors = agent()._validate_answer(raw, [count_call(12),rag_call()])
        assert errors and 'No cited narrative findings' in rendered


@pytest.mark.parametrize('label', ['[1111111]', '[1111111, 2222222]', '[1111111,\n2222222]'])
def test_bracketed_source_ids_survive_validation_rendering_and_ui(label):
    from app import extract_complaint_ids_from_text
    from llm import cited_complaint_ids
    evidence = rag_call()
    evidence['result']['rows'].append({'complaint_id':'2222222', 'citable':True})
    claim = 'A consumer reported a $35 fee on July 12, after a thirty-day wait.'
    for row in evidence['result']['rows']:
        row['excerpt'] = claim
    expected = {'1111111', '2222222'} if '2222222' in label else {'1111111'}
    raw = claim + '\nSupporting complaints: ' + label
    assert cited_complaint_ids(raw) == expected
    assert extract_complaint_ids_from_text(raw) == sorted(expected)
    assert agent()._validate_answer(raw, [evidence]) == (raw.replace(label, label.replace('\n', ' ')), [])
    displayed, errors = agent()._validate_answer(raw, [count_call(12), evidence])
    assert not errors and raw.replace(label,label.replace('\n',' ')) in displayed and '**12**' in displayed
    _, errors = agent()._validate_answer(label, [count_call(12), evidence])
    assert errors  # A list of valid IDs is not a substantive combined answer.


@pytest.mark.parametrize('raw', ['[2025]', '[35]', '[$1111111]', '[1,111,111]',
    '[2025-07-12]', '1111111', 'The balance was $1111111 and the wait was 35 days.'])
def test_ordinary_numbers_are_not_promoted_to_complaint_ids(raw):
    from llm import cited_complaint_ids
    assert cited_complaint_ids(raw) == set()


@pytest.mark.parametrize('label', ['[1111111, 9999999]', '[1111111, 999]', '[9999999]'])
def test_every_grouped_citation_is_checked_even_with_one_valid_id(label):
    rendered, errors = agent()._validate_answer('Reported fees '+label, [rag_call()])
    assert errors and 'could not verify' in rendered
    assert any('not retrieved as valid evidence' in error for error in errors)


def test_omitted_or_non_citable_ids_do_not_authorize_bracket_citations():
    evidence=rag_call()
    evidence['result'].update(omitted_complaint_ids=['2222222'])
    evidence['result']['rows'].append({'complaint_id':'3333333','citable':False})
    for label in ('[1111111, 2222222]', '[1111111, 3333333]'):
        _, errors=agent()._validate_answer('Reported fees '+label,[evidence])
        assert errors


@pytest.mark.parametrize('name,key', [('query_complaints','query_limit'),('analyze_complaints','limit')])
@pytest.mark.parametrize('limit', [1,5,8,25])
def test_explicit_sql_output_limits_are_not_a_global_five_or_twenty_row_cap(name,key,limit):
    rows=[{'company':f'Bank {i:02d}','complaint_count':30-i} for i in range(limit)]
    result={'status':'ok','rows':rows,key:limit}
    answer=ComplaintToolAgent._render_sql_results([{'tool_name':name,'result':result}])
    assert answer.count('| Bank ')==limit
    assert 'First 20' not in answer


def test_unbounded_sql_keeps_existing_preview_and_truncation_note():
    rows=[{'company':f'Bank {i:02d}'} for i in range(30)]
    answer=ComplaintToolAgent._render_sql_results([{'tool_name':'query_complaints',
        'result':{'rows':rows,'query_limit':None,'truncated':True}}])
    assert answer.count('| Bank ')==20 and 'First 20' in answer
    assert 'not the complete result set' in answer


def test_ranking_tool_contract_routes_unrepresentable_predicates_to_sql():
    a=agent();specs={t['function']['name']:t['function'] for t in a._tool_specs()}
    assert 'NULL/blank' in specs['query_complaints']['description']
    assert 'SQL LIMIT N' in specs['query_complaints']['description']
    assert 'query_complaints' in specs['analyze_complaints']['description']
    assert 'Null groups are retained' in specs['analyze_complaints']['description']
    assert 'Top N' in specs['analyze_complaints']['parameters']['properties']['limit']['description']

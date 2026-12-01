import pandas as pd
import psycopg
import pytest

from data_processing import prepare_data, REQUIRED_COLUMNS
from tools import ComplaintSQLTools


def seed(tmp_path, db_url):
    rows = []
    categories = [
        ('Billing disputes', 'Refund'),
        ('Billing statements', 'Delivery'),
        ('Purchase disputes', 'Investigation'),
        ('Rate 10% fee', 'Percentage'),
        ('Code A_B', 'Underscore'),
        (r'Path A\B', 'Backslash'),
    ]
    for i, (issue, subissue) in enumerate(categories):
        rows.append(['2026-01-10', 'Credit card', 'General', issue, subissue,
                     'A sufficiently detailed narrative for the test dataset.',
                     'Bank', 'Closed', str(1111111+i)])
    csv = tmp_path/'raw.csv'
    pd.DataFrame(rows, columns=REQUIRED_COLUMNS).to_csv(csv, index=False)
    prepare_data(csv, db_url, start_date='2026-01-01', end_date='2026-01-31',
                 summary_path=tmp_path/'summary.json')
    return ComplaintSQLTools(db_url)


def scope():
    return dict(product='Credit card', start_date='2026-01-01', end_date='2026-01-31')


def test_all_tools_use_current_dates_and_refresh_after_data_changes(tmp_path, pg_database):
    tools = seed(tmp_path, pg_database)
    args = scope()
    assert tools.get_complaint_count(**args)['count'] == 6
    assert tools.get_complaint_count_filtered(**args, issue_keyword='Billing disputes')['count'] == 1
    assert tools.get_complaint_count_by_issue(**args, issue='Billing disputes', sub_issue='Refund')['count'] == 1
    assert sum(r['complaint_count'] for r in tools.get_issue_distribution(**args)['rows']) == 6
    assert len(tools.list_issue_subissue_values(**args)['rows']) == 6
    assert tools.get_complaint_trend(**args, frequency='month')['rows'] == [{'bucket':'2026-01', 'complaint_count':6, 'count_change':None, 'percentage_change':None}]
    outside = tools.get_complaint_count('Credit card', '2025-01-01', '2027-01-01')
    assert 'error' in outside and 'count' not in outside
    assert outside['available_coverage'] == '2026-01-01 to 2026-01-31'
    assert tools.get_complaint_count('Credit card', '2026-01-01', '2026-01-09')['count'] == 0
    with psycopg.connect(pg_database) as c:
        c.execute('UPDATE complaints SET "Date received"=%s, month=%s', ('2027-03-05', '2027-03'))
        c.execute("UPDATE dataset_metadata SET summary=jsonb_set(jsonb_set(summary, '{scope,start_date}', %s::jsonb), '{scope,end_date}', %s::jsonb)", ('"2027-03-01"', '"2027-03-31"'))
    assert tools.get_complaint_count('Credit card','2027-03-01','2027-03-31')['count'] == 6
    assert 'error' in tools.get_complaint_count(**args)
    for start, end in [('2027-3-01','2027-03-31'), ('2027-02-30','2027-03-31'), ('2027-04-01','2027-03-01')]:
        assert 'error' in tools.get_complaint_count('Credit card', start, end)
    with psycopg.connect(pg_database) as c:
        c.execute('DELETE FROM complaints')
    assert tools.get_complaint_count(**args)['error'] == 'The prepared dataset is empty.'


@pytest.mark.parametrize('keyword, expected_issue', [
    (' billing DISPUTES ', 'Billing disputes'),
    ('%', 'Rate 10% fee'),
    ('_', 'Code A_B'),
    ('\\', r'Path A\B'),
])
def test_keywords_are_literal_phrases_for_counts_and_distribution(tmp_path, pg_database, keyword, expected_issue):
    tools = seed(tmp_path, pg_database)
    result = tools.get_complaint_count_filtered(**scope(), issue_keyword=keyword)
    assert result['count'] == 1
    assert result['issue_keyword_patterns'] == [keyword.lower().strip()]
    result = tools.get_issue_distribution(**scope(), issue_keyword=keyword)
    assert len(result['rows']) == 1
    assert result['rows'][0]['issue'] == expected_issue
    assert result['rows'][0]['complaint_count'] == 1
    assert result['population_total'] == 6


def test_invalid_and_wrong_parent_subissues_are_not_zero_counts(tmp_path, pg_database):
    tools = seed(tmp_path, pg_database)
    for value in ['NOT_A_REAL_CATEGORY', 'Delivery']:
        result = tools.get_complaint_count_by_issue(**scope(), issue='Billing disputes', sub_issue=value)
        assert 'error' in result and 'count' not in result
        assert result['valid_sub_issues'] == ['Refund']
    result = tools.get_complaint_count_by_issue(**scope(), issue='Billing disputes', sub_issue=' refund ')
    assert result['count'] == 1 and result['sub_issue_filter_exact'] == 'Refund'
    assert tools.get_complaint_count_by_issue(**scope(), issue='Billing disputes', sub_issue='')['count'] == 1
    # A known Sub-issue absent from a requested interval is a legitimate zero.
    with psycopg.connect(pg_database) as c:
        c.execute('UPDATE complaints SET "Date received"=%s WHERE "Issue"=%s', ('2026-01-11', 'Billing disputes'))
        c.execute('UPDATE complaints SET "Issue"=%s WHERE "Issue"=%s', ('Billing disputes', 'Billing statements'))
    result = tools.get_complaint_count_by_issue('Credit card', '2026-01-10', '2026-01-10', issue='Billing disputes', sub_issue='Refund')
    assert result['count'] == 0 and 'error' not in result


def test_category_discovery_reports_truncation_and_stable_ties(tmp_path, pg_database):
    tools = seed(tmp_path, pg_database)
    full = tools.list_issue_subissue_values(**scope(), limit=6)
    limited = tools.list_issue_subissue_values(**scope(), limit=2)
    assert not full['truncated'] and len(full['rows']) == 6
    assert limited['truncated'] and limited['limit'] == 2
    assert limited['rows'] == full['rows'][:2]
    labels = [(row['issue'], row['sub_issue']) for row in full['rows']]
    assert labels == sorted(labels)
    empty = tools.list_issue_subissue_values('Credit card','2026-01-01','2026-01-02',limit=1)
    assert not empty['truncated'] and empty['rows'] == []

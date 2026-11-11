"""Real PostgreSQL scope proofs; synthetic fixtures only, no model calls."""
import pytest
import sqlglot

from sql_validation import population_scope
from test_text_sql import analytics_reader  # Reuse the disposable DB and restricted reader fixture.


BASE = "SELECT COUNT(*) AS n FROM analytics.complaint_facts WHERE received_date BETWEEN '2025-07-01' AND '2025-07-31' AND "


def scope_for(runner, query, revision=None):
    coverage = runner.execute('SELECT * FROM analytics.dataset_info')['rows'][0]
    if revision is not None:
        coverage['revision'] = revision
    diagnostics = []
    scope = population_scope(sqlglot.parse_one(query, read='postgres'), coverage,
                             ['Credit card'], executor=runner, diagnostics=diagnostics)
    return scope, diagnostics


def test_real_literal_ilike_matches_equality_and_preserves_filters(analytics_reader):
    runner, _ = analytics_reader
    query = BASE + "product ILIKE 'credit CARD' AND company ILIKE 'bAnK' AND issue = 'Fees or interest'"
    assert runner.execute(query)['rows'] == [{'n': 1}]
    scope, diagnostics = scope_for(runner, query)
    assert scope == {'start_date': '2025-07-01', 'end_date': '2025-07-31',
                     'product': ['credit card'], 'company': ['bank'], 'issue': ['fees or interest']}
    assert not diagnostics
    literal = runner.execute("SELECT DISTINCT company FROM analytics.complaint_facts WHERE company ILIKE 'bAnK'")
    canonical = runner.execute("SELECT DISTINCT company FROM analytics.complaint_facts WHERE LOWER(company) = 'bank'")
    assert literal['rows'] == canonical['rows'] == [{'company': 'Bank'}]
    assert literal['dataset_revision'] == canonical['dataset_revision']


def test_real_zero_count_keeps_verified_scope(analytics_reader):
    runner, _ = analytics_reader
    query = BASE.replace('2025-07-01', '2025-07-30') + "product ILIKE 'Credit card' AND company ILIKE 'Bank'"
    assert runner.execute(query)['rows'] == [{'n': 0}]
    scope, diagnostics = scope_for(runner, query)
    assert scope['company'] == ['bank'] and scope['start_date'] == '2025-07-30'
    assert not diagnostics


@pytest.mark.parametrize('predicate', [
    "product ILIKE 'Credit%'", "product ILIKE 'Credit_card'", "product ILIKE 'Credit card' ESCAPE '!'",
    "product NOT ILIKE 'Credit card'", "product ILIKE company", "product ILIKE 'Crédit card'",
])
def test_real_reader_does_not_certify_unsupported_ilike(analytics_reader, predicate):
    runner, _ = analytics_reader
    scope, diagnostics = scope_for(runner, BASE + predicate)
    assert scope is None and diagnostics


def test_real_absent_labels_and_revision_mismatch_fail_closed(analytics_reader):
    runner, _ = analytics_reader
    query = BASE + "company ILIKE 'Absent Bank'"
    assert runner.execute(query)['rows'] == [{'n': 0}]
    scope, diagnostics = scope_for(runner, query)
    assert scope is None and 'unverified_ilike' in diagnostics[0]
    scope, diagnostics = scope_for(runner, BASE + "company ILIKE 'Bank'", revision='stale-fixture-revision')
    assert scope is None and 'another dataset revision' in diagnostics[0]


def test_real_cte_can_execute_but_scope_remains_explicitly_unsupported(analytics_reader):
    runner, _ = analytics_reader
    query = 'WITH x AS (SELECT * FROM analytics.complaint_facts) SELECT COUNT(*) AS n FROM x'
    assert runner.execute(query)['rows'] == [{'n': 3}]
    scope, diagnostics = scope_for(runner, query)
    assert scope is None and 'unsupported_query_shape' in diagnostics[0]


@pytest.mark.parametrize('predicate', [
    "CAST(company AS CHAR(1)) = 'B'",
    "LOWER(CAST(company AS CHAR(1))) = 'b'",
    "CAST(company AS CHAR(1)) IN ('B')",
    "company = CAST('Bank' AS CHAR(1))",
])
def test_lossy_casts_execute_but_cannot_certify_exact_company_scope(analytics_reader, predicate):
    import psycopg
    from text_to_sql import TextToSQL
    from test_text_sql import FakeClient, plan
    runner, url = analytics_reader
    with psycopg.connect(url) as conn:
        conn.execute('UPDATE complaints SET "Company"=%s WHERE "Complaint ID"=%s', ('B','3333333'))
    query = 'SELECT COUNT(*) AS n FROM analytics.complaint_facts WHERE ' + predicate
    result = TextToSQL(FakeClient([plan(query)]), runner).ask('Count the requested company population')
    assert result['status'] == 'ok'
    assert result['evidence_scope'] is None and result['verified_total'] is None
    assert 'unsupported_scope_transformation' in result['scope_diagnostics'][0]
    assert runner.execute("SELECT COUNT(*) AS n FROM analytics.complaint_facts WHERE company='B'")['rows'] == [{'n':1}]
    if predicate.startswith(('CAST', 'LOWER')):
        assert result['rows'] == [{'n':3}]


@pytest.mark.parametrize('predicate', [
    "company = 'Bank'", "LOWER(company) = 'bank'", "company ILIKE 'bAnK'",
])
def test_supported_company_predicates_and_date_literals_retain_scope(analytics_reader, predicate):
    runner, _ = analytics_reader
    query = "SELECT COUNT(*) AS n FROM analytics.complaint_facts WHERE " + predicate + " AND received_date >= DATE '2025-07-01' AND received_date < '2025-08-01'::date"
    scope, diagnostics = scope_for(runner, query)
    assert scope['company'] == ['bank'] and scope['end_date'] == '2025-07-31'
    assert not diagnostics and runner.execute(query)['rows'] == [{'n':1}]

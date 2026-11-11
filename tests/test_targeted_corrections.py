"""Six targeted application regressions; fake models and disposable local databases."""
import pytest
import sqlglot

from sql_validation import (SQLValidationError, validate_requested_coverage,
                            validate_growth_projection, validate_coverage)
from text_to_sql import TextToSQL
from test_application_safeguards import agent, rag_call, COVERAGE
from test_text_sql import analytics_reader, FakeClient, plan


def sql_call(rows=None, **extra):
    return {'tool_name': 'query_complaints', 'result': {
        'status': 'ok', 'rows': rows if rows is not None else [{'complaint_count': 8105}],
        'evidence_scope': {'start_date': '2025-07-01', 'end_date': '2025-07-31'}, **extra}}


@pytest.mark.parametrize('failure', [
    {'status': 'no_evidence', 'rows': []},
    {'status': 'error', 'error': 'Retrieval unavailable'},
    {'error': 'Retrieval unavailable'},
])
def test_partial_answer_preserves_sql_without_recycling_generated_claims(failure):
    calls = [sql_call(), {'tool_name': 'retrieve_complaint_narratives', 'result': failure}]
    answer, errors = agent()._validate_answer('There were 999 complaints caused by fraud.', calls)
    assert not errors and '8105' in answer and '2025-07-31' in answer
    assert '999' not in answer and 'caused by fraud' not in answer
    assert 'Narrative evidence was unavailable' in answer
    assert 'does not establish zero' in answer


def test_partial_answer_preserves_legacy_zero_as_returned_not_inferred():
    calls = [{'tool_name': 'get_complaint_count', 'result': {
        'count': 0, 'effective_start_date': '2025-07-01', 'effective_end_date': '2025-07-31'}},
        {'tool_name': 'retrieve_complaint_narratives', 'result': {'status': 'no_evidence'}}]
    answer, _ = agent()._validate_answer('No problems exist.', calls)
    assert '"count": 0' in answer and 'No problems exist' not in answer


@pytest.mark.parametrize('text', [
    'Complaint ID: 1111111.',
    'Complaint ID: 1111111 proves the bank committed fraud.',
    'Record 1111111 proves the bank committed fraud.',
])
def test_sql_ids_are_displayable_but_cannot_authorize_narrative_claims(text):
    answer, errors = agent()._validate_answer(text, [sql_call([{'complaint_id': '1111111'}])])
    assert not errors and '1111111' in answer
    assert 'database records' in answer and 'committed fraud' not in answer
    assert 'not retrieved' not in answer


def test_sql_record_id_does_not_replace_required_narrative_citation():
    answer, errors = agent()._validate_answer('Reported fraud (#2222222).', [
        sql_call([{'complaint_id': '2222222'}]), rag_call({})])
    assert errors and 'did not cite its retrieved evidence' in answer
    assert '2222222' in answer and 'Reported fraud' not in answer


def test_unknown_id_still_rejected_while_actual_sql_ids_remain_visible():
    answer, errors = agent()._validate_answer('Complaint ID: 9999999.', [sql_call([{'complaint_id': '1111111'}])])
    assert errors and '9999999' not in answer and '1111111' in answer


def test_mismatched_scope_keeps_sql_but_not_combined_explanation():
    calls = [sql_call(population_analysis=True), rag_call({'start_date': '2025-08-01'})]
    answer, errors = agent()._validate_answer('July fraud was caused by fees (#1111111).', calls)
    assert errors and '8105' in answer and 'matching scope' in answer
    assert 'caused by fees' not in answer


def test_partial_sql_preserves_nulls_limits_and_failed_calculation():
    calls = [sql_call([{'growth_pct': None}], truncated=True),
             {'tool_name': 'query_complaints', 'result': {'status': 'error', 'error': 'Second calculation failed'}}]
    answer, _ = agent()._validate_answer('Growth was zero.', calls)
    assert '"growth_pct": null' in answer and '"truncated": true' in answer
    assert 'Second calculation failed' in answer and 'Growth was zero' not in answer


def test_literal_fallback_does_not_allow_database_strings_to_close_code_block():
    answer, _ = agent()._validate_answer('Unverified.', [sql_call([{
        'complaint_id': '1111111', 'company': 'Bank ``` unexpected markdown'}])])
    assert answer.count('```') == 2 and '\\u0060' in answer


@pytest.mark.parametrize('query', [
    'SELECT growth_pct AS reference_growth, 999 AS growth_pct FROM analytics.monthly_metrics',
    'SELECT 999 AS growth_pct, growth_pct AS reference_growth FROM analytics.monthly_metrics',
    'SELECT growth_pct, 999 AS monthly_growth_pct FROM analytics.monthly_metrics',
    'SELECT growth_pct, growth_pct + 1 AS monthly_growth_pct FROM analytics.monthly_metrics',
    'SELECT growth_pct, 999 AS growth_pct FROM analytics.monthly_metrics',
    'SELECT growth_pct AS reference_growth, 999 AS "GROWTH_PCT" FROM analytics.monthly_metrics',
    'WITH x AS (SELECT growth_pct AS good, 999 AS bad FROM analytics.monthly_metrics) SELECT good, bad AS growth_pct FROM x',
])
@pytest.mark.parametrize('metrics', [[], ['monthly_growth_pct']])
def test_each_claimed_growth_output_requires_its_own_valid_lineage(query, metrics):
    with pytest.raises(SQLValidationError):
        validate_growth_projection(sqlglot.parse_one(query, read='postgres'), metrics)


@pytest.mark.parametrize('query,metrics', [
    ('SELECT growth_pct, ROUND(growth_pct, 2) AS monthly_growth_pct, 999 AS custom_value FROM analytics.monthly_metrics', ['monthly_growth_pct']),
    ('WITH x AS (SELECT growth_pct AS g FROM analytics.monthly_metrics) SELECT CAST(g AS NUMERIC) AS growth_pct FROM x', ['monthly_growth_pct']),
    ('SELECT 999 AS custom_calculation FROM analytics.monthly_metrics', []),
])
def test_legitimate_growth_aliases_and_custom_calculations_remain_available(query, metrics):
    validate_growth_projection(sqlglot.parse_one(query, read='postgres'), metrics)


def test_mixed_growth_projection_is_blocked_in_complete_text_sql_path(analytics_reader):
    runner, _ = analytics_reader
    query = "SELECT growth_pct AS reference_growth, 999 AS growth_pct FROM analytics.monthly_metrics WHERE month=DATE '2025-08-01'"
    fake = FakeClient([plan(query, metrics=['monthly_growth_pct'])] * 2)
    result = TextToSQL(fake, runner).ask('What was August 2025 monthly growth?')
    assert result['status'] == 'error' and 'rows' not in result
    assert len(fake.requests) == 2


@pytest.mark.parametrize('question', [
    'Count complaints on or after 2025-01-01 and before 2026-01-01.',
    'Count complaints after 2024-12-31 and on or before 2025-12-31.',
    'Count complaints with received_date >= 2025-01-01 and received_date < 2026-01-01.',
    'Count complaints earlier than 2026-01-01 and later than 2024-12-31.',
    'Count complaints from 2025-01-01 through 2025-12-31.',
])
def test_inclusive_and_exclusive_requested_boundaries(question):
    validate_requested_coverage(question, COVERAGE)


@pytest.mark.parametrize('question', [
    'Count complaints on 2026-01-01.',
    'Count complaints on or before 2026-01-01.',
    'Count complaints before 2026-01-01 inclusive.',
    'Count complaints received_date <= 2026-01-01.',
    'Count complaints before 2026-01-02.',
    'Count complaints after 2024-12-30.',
    'Count complaints on or after 2024-12-31.',
    'Count complaints not before 2024-12-31.',
    'Count complaints not after 2026-01-01.',
    'Count complaints in 2026.',
    'Count complaints from 2026-01-01 through 2026-12-31.',
    'Count complaints on 2025-02-30.',
])
def test_exclusive_boundary_support_does_not_allow_outside_requests(question):
    with pytest.raises(SQLValidationError):
        validate_requested_coverage(question, COVERAGE)


def test_boundaries_are_relative_to_configured_dates_including_leap_days():
    coverage = {'scope_start': '2024-02-01', 'scope_end': '2024-02-29'}
    validate_requested_coverage('After 2024-01-31 and before 2024-03-01', coverage)
    with pytest.raises(SQLValidationError):
        validate_requested_coverage('After 2024-01-31 and on or before 2024-03-01', coverage)


@pytest.mark.parametrize('predicate', [
    "received_date >= DATE '2025-01-01' AND received_date < DATE '2026-01-01'",
    "received_date > DATE '2024-12-31' AND received_date <= DATE '2025-12-31'",
    "DATE '2026-01-01' > received_date AND DATE '2025-01-01' <= received_date",
])
def test_sql_inclusive_and_exclusive_bounds_remain_valid(predicate):
    validate_coverage(sqlglot.parse_one('SELECT COUNT(*) FROM analytics.complaint_facts WHERE ' + predicate, read='postgres'), COVERAGE)


@pytest.mark.parametrize('predicate', [
    "received_date <= DATE '2026-01-01'", "received_date >= DATE '2024-12-31'",
    "received_date < DATE '2026-01-02'", "DATE '2024-12-31' <= received_date",
])
def test_sql_outside_inclusive_or_excess_exclusive_bounds_still_rejected(predicate):
    with pytest.raises(SQLValidationError):
        validate_coverage(sqlglot.parse_one('SELECT COUNT(*) FROM analytics.complaint_facts WHERE ' + predicate, read='postgres'), COVERAGE)


def test_exclusive_boundary_reaches_text_sql_execution(analytics_reader):
    runner, _ = analytics_reader
    query = "SELECT COUNT(*) AS n FROM analytics.complaint_facts WHERE received_date >= DATE '2025-07-01' AND received_date < DATE '2025-09-01'"
    result = TextToSQL(FakeClient([plan(query)]), runner).ask('Count complaints on or after 2025-07-01 and before 2025-09-01.')
    assert result['status'] == 'ok' and result['rows'] == [{'n': 3}]
    assert result['evidence_scope']['end_date'] == '2025-08-31'


@pytest.mark.parametrize('predicate,expected', [
    ("product NOT IN ('Mortgage')", 3),
    ("company NOT IN ('Nonexistent Bank', 'Another Absent Bank')", 3),
    ("NOT (product = 'Mortgage')", 3),
    ("product != 'Mortgage'", 3),
    ("NOT (product = 'Mortgage' OR company = 'Nonexistent Bank')", 3),
    ("NOT NOT (product = 'Credit card')", 3),
    ("NOT (product != 'Credit card')", 3),
    ("product NOT IN ('Credit card', 'Mortgage')", 0),
    ("'Credit card' = product", 3),
])
def test_category_exclusions_and_valid_positive_labels_execute(analytics_reader, predicate, expected):
    runner, _ = analytics_reader
    query = 'SELECT COUNT(*) AS n FROM analytics.complaint_facts WHERE ' + predicate
    result = TextToSQL(FakeClient([plan(query)]), runner).ask('Count complaints using the requested category predicate')
    assert result['status'] == 'ok' and result['rows'] == [{'n': expected}]


@pytest.mark.parametrize('predicate', [
    "product IN ('Mortgage')", "product = 'Mortgage'", "'Mortgage' = product",
    "NOT NOT (product IN ('Mortgage'))", "NOT (product != 'Mortgage')",
    "product NOT IN ('Mortgage') AND company = 'Nonexistent Bank'",
    "product IN ('Credit card', 'Mortgage')", "lower(product) = 'Credit card'",
])
def test_unknown_positive_categories_still_rejected(analytics_reader, predicate):
    runner, _ = analytics_reader
    query = 'SELECT COUNT(*) AS n FROM analytics.complaint_facts WHERE ' + predicate
    result = TextToSQL(FakeClient([plan(query)] * 2), runner).ask('Count complaints using the requested category predicate')
    assert result['status'] == 'error' and 'rows' not in result

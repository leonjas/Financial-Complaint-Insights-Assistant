"""Exercise the observed NULL-only ranking SQL against real missing-name rows."""
import psycopg
import pytest

from semantic import install_views
from tool_calling import ComplaintToolAgent
from test_text_sql import analytics_reader, TextToSQL, FakeClient, plan


@pytest.mark.parametrize('limit', [1, 5])
def test_blank_names_are_missing_before_ranking_and_raw_values_survive(analytics_reader, limit):
    runner, admin_url = analytics_reader
    names = [None, '', '   ', '\t\n\r', 'Bank B', 'Bank A', 'Bank C', 'Bank D', 'Bank E', 'Bank F', ' Bank Z ']
    # Direct synthetic inserts ensure the CSV parser cannot hide the empty string.
    with psycopg.connect(admin_url) as conn:
        conn.execute('DELETE FROM complaints')
        for i, name in enumerate(names):
            for j in range(3 if i < 4 else 1):
                conn.execute('INSERT INTO complaints ("Complaint ID", "Date received", "Product", "Company", month, has_meaningful_narrative) '
                             "VALUES (%s, %s, %s, %s, '2025-07', 0)",
                             (f'{7100000+i*10+j}', '2025-07-01', 'Credit card', name))
    install_views(admin_url)
    query = ("SELECT company, COUNT(*) AS complaint_count FROM analytics.complaint_facts "
             "WHERE product='Credit card' AND company IS NOT NULL "
             f"GROUP BY company ORDER BY complaint_count DESC, company ASC LIMIT {limit}")
    result = TextToSQL(FakeClient([plan(query)]), runner).ask(
        f'Which {limit} companies have most complaints? Exclude missing names and sort ties by name.')
    assert result['status'] == 'ok'
    expected = [' Bank Z ', 'Bank A', 'Bank B', 'Bank C', 'Bank D'][:limit]
    assert [row['company'] for row in result['rows']] == expected
    answer = ComplaintToolAgent._render_sql_results([{'tool_name': 'query_complaints', 'result': result}])
    assert answer.count('| Bank') == limit
    with psycopg.connect(admin_url) as conn:
        assert conn.execute('SELECT COUNT(*) FROM analytics.complaint_facts WHERE company IS NULL').fetchone()[0] == 12
        assert conn.execute('SELECT COUNT(*) FROM analytics.complaint_facts').fetchone()[0] == 19
        assert conn.execute('SELECT DISTINCT "Company" FROM complaints WHERE "Complaint ID" < %s', ('7100040',)).fetchall()
        raw = {r[0] for r in conn.execute('SELECT DISTINCT "Company" FROM complaints')}
        assert set(names) == raw  # No source normalization, deletion or data migration.
    assert any(row['company'] == ' Bank Z ' for row in result['rows'])

import json
import psycopg
import pytest

from semantic import category_context, load_model, model_context
from sql_validation import SQLExecutor
from text_to_sql import TextToSQL
from test_text_sql import analytics_reader, FakeClient, plan


def test_types_match_installed_postgres_views(analytics_reader):
    _, url = analytics_reader
    with psycopg.connect(url) as conn:
        rows = conn.execute("""SELECT table_name, column_name, data_type
            FROM information_schema.columns WHERE table_schema = 'analytics'""").fetchall()
    actual = {(view, column): dtype for view, column, dtype in rows}
    expected = {(view, column): spec['type'] for view, view_spec in load_model()['views'].items()
                for column, spec in view_spec['columns'].items()}
    assert actual == expected


def test_outgoing_prompt_contains_types_descriptions_values_and_rules(analytics_reader):
    executor, _ = analytics_reader
    fake = FakeClient([plan('SELECT COUNT(*) AS total FROM analytics.complaint_facts')])
    result = TextToSQL(fake, executor).ask('How many complaints arrived for Bank?')
    assert result['rows'] == [{'total':3}]
    prompt = fake.requests[0]['messages'][0]['content']
    assert model_context() in prompt
    catalog = json.loads(prompt.split('\nObserved categorical values: ',1)[1])
    groups = catalog['groups']
    assert groups['companies']['rows'] == [{'company':'Bank'}]
    assert {'product':'Credit card', 'issue':'Fees or interest', 'sub_issue':'Problem with fees'} in groups['issue_hierarchy']['rows']
    assert {'product':'Credit card', 'issue':'Purchase', 'sub_issue':'Dispute'} in groups['issue_hierarchy']['rows']
    assert all(group['complete'] for group in groups.values())
    assert catalog['dataset_revision'] == result['dataset_revision']
    context = json.loads(model_context())
    for view in context['views'].values():
        assert 'sql' not in view
        assert all(col['type'] and col['description'] for col in view['columns'].values())
    assert context['business_rules'] and context['metrics'] and context['verified_queries']
    assert 'Consumer complaint narrative' not in prompt


def test_bounded_catalog_prioritizes_matching_labels_and_keeps_nulls(analytics_reader):
    executor, url = analytics_reader
    with psycopg.connect(url) as conn:
        conn.execute('UPDATE complaints SET "Company"=%s WHERE "Complaint ID"=%s', ('Zeta Bank','2222222'))
    bounded = SQLExecutor(executor.db_url, row_limit=1)
    revision = executor.execute('SELECT * FROM analytics.dataset_info')['rows'][0]['revision']
    context = category_context(bounded, 'Zeta', revision)
    assert context['groups']['companies']['rows'] == [{'company':'Zeta Bank'}]
    assert not context['groups']['companies']['complete']
    assert context['groups']['companies']['limit'] == 1
    context = category_context(executor, 'Other', revision)
    assert {'product':'Credit card','issue':'Other','sub_issue':None} in context['groups']['issue_hierarchy']['rows']


def test_category_context_is_reloaded_after_dataset_changes(analytics_reader):
    executor, url = analytics_reader
    for company in ['New Bank', "O'Brien Bank"]:
        with psycopg.connect(url) as conn:
            conn.execute('UPDATE complaints SET "Company"=%s', (company,))
        revision = executor.execute('SELECT * FROM analytics.dataset_info')['rows'][0]['revision']
        context = category_context(executor, company + "'; DROP TABLE complaints; --", revision)
        assert context['groups']['companies']['rows'] == [{'company':company}]
        assert executor.execute('SELECT COUNT(*) AS total FROM analytics.complaint_facts')['rows'][0]['total'] == 3
    with pytest.raises(ValueError, match='Dataset changed'):
        category_context(executor, 'Bank', 'stale-revision')


def test_missing_column_type_fails_validation(tmp_path, monkeypatch):
    import semantic
    import yaml
    model = load_model()
    del model['views']['complaint_facts']['columns']['company']['type']
    path = tmp_path/'model.yaml'
    path.write_text(yaml.safe_dump(model))
    monkeypatch.setattr(semantic, 'MODEL_PATH', path)
    with pytest.raises(ValueError, match='type or description'):
        semantic.load_model()

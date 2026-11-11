"""Load executable semantic definitions and install their PostgreSQL views."""
from contextlib import nullcontext
import argparse
import json
import re
from pathlib import Path
import yaml
from psycopg import sql
from sqlglot import exp
from dataset import connect_database

MODEL_PATH = Path(__file__).with_name('semantic_model.yaml')


def load_model():
    model = yaml.safe_load(MODEL_PATH.read_text())
    if not isinstance(model, dict) or model.get('version') != 1 or not model.get('views') or not model.get('metrics'):
        raise ValueError('Invalid semantic model configuration.')
    for section in ('views', 'metrics'):
        if not isinstance(model[section], dict):
            raise ValueError(f'Semantic {section} must be a mapping.')
        for name, spec in model[section].items():
            if not isinstance(name, str) or not re.fullmatch(r'[a-z][a-z0-9_]*', name) or not isinstance(spec, dict):
                raise ValueError(f'Invalid semantic {section} entry.')
            required = ('sql', 'columns') if section == 'views' else ('description', 'expression')
            if any(not spec.get(key) for key in required):
                raise ValueError(f'Missing semantic definition for {name}.')
            if section == 'views' and (not isinstance(spec['sql'], str) or not isinstance(spec['columns'], dict)):
                raise ValueError(f'Invalid view SQL or columns for {name}.')
    for view, spec in model['views'].items():
        for column, definition in spec['columns'].items():
            if (not isinstance(column, str) or not re.fullmatch(r'[a-z][a-z0-9_]*', column)
                    or not isinstance(definition, dict)
                    or definition.get('type') not in {'text', 'date', 'boolean', 'bigint', 'numeric'}
                    or not isinstance(definition.get('description'), str)
                    or not definition['description'].strip()):
                raise ValueError(f'Invalid type or description for {view}.{column}.')
    return model


def model_context():
    model = load_model()
    # Trusted SQL view definitions are executed by setup, not by model-generated queries.
    return json.dumps({**model, 'views': {f'analytics.{name}': {k:v for k,v in spec.items() if k != 'sql'}
                        for name,spec in model['views'].items()}}, indent=2)



CATEGORY_GROUPS = {
    'products': ('product', 'sub_product'),
    'issue_hierarchy': ('product', 'issue', 'sub_issue'),
    'companies': ('company',),
    'company_responses': ('company_response',),
}


def category_context(executor, question, revision):
    """Read bounded, current category labels; retain actual parent/child combinations."""
    tokens = list(dict.fromkeys(re.findall(r"[^\W_]{3,}", question.lower())))[:12]
    catalog = {}
    for name, columns in CATEGORY_GROUPS.items():
        fields = ', '.join(columns)  # Constant allowlisted identifiers, never user input.
        matches = [
            f"strpos(lower(COALESCE({column}, '')), {exp.Literal.string(token).sql(dialect='postgres')}) > 0"
            for column in columns for token in tokens
        ]
        relevance = ('CASE WHEN ' + ' OR '.join(matches) + ' THEN 0 ELSE 1 END, ') if matches else ''
        query = (f'SELECT {fields} FROM (SELECT DISTINCT {fields} '
                 f'FROM analytics.complaint_facts) AS categories '
                 f'ORDER BY {relevance}{fields}')
        result = executor.execute(query)
        if result.get('dataset_revision') != revision:
            raise ValueError('Dataset changed while loading category context. Please retry.')
        catalog[name] = {'columns': list(columns), 'rows': result['rows'],
                         'complete': not result['truncated'], 'limit': result['row_limit']}
    return {'dataset_revision': revision, 'groups': catalog,
            'interpretation': 'Observed labels in the whole prepared corpus, not just the requested dates. '
            'Rows preserve stored category relationships. NULL means missing information. '
            'Lists marked complete=false are bounded and prioritize question-token matches; '
            'an omitted value is not evidence of absence. Ask for clarification if a requested label '
            'cannot be grounded. Category labels do not classify narrative concepts.'}

def install_views(db_url=None, reader_role=None, connection=None):
    model = load_model()
    with (nullcontext(connection) if connection is not None else connect_database(db_url)) as conn:
        conn.execute('CREATE SCHEMA IF NOT EXISTS analytics')
        for name, spec in model['views'].items():
            conn.execute(sql.SQL('CREATE OR REPLACE VIEW analytics.{} AS ').format(sql.Identifier(name)) + sql.SQL(spec['sql']))
        if reader_role:
            conn.execute(sql.SQL('GRANT USAGE ON SCHEMA analytics TO {}').format(sql.Identifier(reader_role)))
            for name in model['views']:
                conn.execute(sql.SQL('GRANT SELECT ON analytics.{} TO {}').format(sql.Identifier(name), sql.Identifier(reader_role)))
    return list(model['views'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reader-role', default='complaints_reader')
    args = parser.parse_args()
    print('Installed semantic views:', ', '.join(install_views(reader_role=args.reader_role)))

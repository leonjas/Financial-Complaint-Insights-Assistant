"""Independent raw-CSV SQL expectations. No application SQL or network calls."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import sys


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def company_ranking(rows, limit=5):
    """Rows are (ID, ISO date, exact Issue, company); exclude NULL and whitespace-only names."""
    counts = Counter(r[3].strip() for r in rows if r[3] is not None and r[3].strip())
    return [[name, count] for name, count in sorted(counts.items(), key=lambda x: (-x[1], x[0]))[:limit]]


def calculate(rows):
    if len({r[0] for r in rows}) != len(rows):
        raise ValueError('Duplicate complaint IDs; review sources before establishing an oracle.')
    with sqlite3.connect(':memory:') as db:
        db.execute('CREATE TABLE facts (id TEXT PRIMARY KEY, date TEXT, issue TEXT, company TEXT)')
        db.executemany('INSERT INTO facts VALUES (?,?,?,?)', rows)
        queries = {
            'monthly': "SELECT substr(date,1,7)||'-01', COUNT(*) FROM facts GROUP BY substr(date,1,7) ORDER BY 1",
            'company_ranking': "SELECT trim(company), COUNT(*) FROM facts WHERE company IS NOT NULL AND trim(company) <> '' GROUP BY trim(company) ORDER BY COUNT(*) DESC, trim(company) COLLATE BINARY ASC LIMIT 5",
            'fees_exact_count': "SELECT COUNT(*) FROM facts WHERE date >= '2025-07-01' AND date < '2025-08-01' AND issue = 'Fees or interest'",
            'fees_august_count_and_examples': "SELECT COUNT(*) FROM facts WHERE date >= '2025-08-01' AND date < '2025-09-01' AND issue = 'Fees or interest'",
            'company_august_count': "SELECT COUNT(*) FROM facts WHERE date >= '2025-08-01' AND date < '2025-09-01' AND company = 'JPMORGAN CHASE & CO.'",
        }
        values = {key: [list(r) for r in db.execute(sql)] for key, sql in queries.items()}
    monthly = Counter(r[1][:7] + '-01' for r in rows)
    if values['monthly'] != [[m, n] for m, n in sorted(monthly.items())] or values['company_ranking'] != company_ranking(rows):
        raise ValueError('Independent SQLite and Python aggregations disagree.')
    for key, month in [('fees_exact_count', '2025-07'), ('fees_august_count_and_examples', '2025-08')]:
        if values[key] != [[sum(r[1].startswith(month) and r[2] == 'Fees or interest' for r in rows)]]:
            raise ValueError('Independent exact Issue counts disagree.')
    july, august = monthly['2025-07-01'], monthly['2025-08-01']
    values.update(july_count=[[july]], august_count=[[august]], year_count=[[len(rows)]],
        monthly_growth=[[(august-july)/july*100]], all_months=values['monthly'],
        july_count_and_examples=[[july]], chase_august_count_and_examples=values['company_august_count'],
        year_trend_and_examples=values['monthly'])
    del values['monthly']
    return values, queries


def build(raw_dir, dataset_path):
    dataset = json.loads(Path(dataset_path).read_text())
    scope = dataset['scope']
    if (scope['product'], scope['start_date'], scope['end_date']) != ('Credit card', '2025-01-01', '2025-12-31'):
        raise ValueError('Review oracle scope before changing the original benchmark.')
    rows, sources = [], []
    csv.field_size_limit(sys.maxsize)
    for path in sorted(Path(raw_dir).glob('*.csv')):
        count = 0
        with path.open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                if row['Product'] == scope['product'] and scope['start_date'] <= row['Date received'] <= scope['end_date']:
                    rows.append((row['Complaint ID'].strip(), row['Date received'], row['Issue'], row['Company']))
                    count += 1
        sources.append(dict(file=path.name, sha256=file_hash(path), scoped_rows=count))
    values, queries = calculate(rows)
    if len(rows) != scope['complaint_count']:
        raise ValueError('Raw CSV corpus does not match the frozen benchmark population.')
    definitions = {c['id']: c for c in dataset['cases']}
    # Eligibility is an existing independently verified reference; not an application result.
    values['narrative_coverage'] = definitions['narrative_coverage']['expected_sql_result']['expected_rows']
    cases = []
    for cid, expected in values.items():
        prior = definitions[cid].get('expected_sql_result')
        if prior and cid != 'monthly_growth' and prior['expected_rows'] != expected:
            raise ValueError('Independent oracle conflicts with existing reference: ' + cid)
        if cid == 'monthly_growth' and abs(expected[0][0] - prior['expected_rows'][0][0]) > .0001:
            raise ValueError('Growth calculation conflicts with existing reference.')
        cases.append(dict(id=cid, question=definitions[cid]['question'], expected_rows=expected,
            absolute_tolerance=.005 if cid == 'monthly_growth' else 0,
            provenance='existing_independent_eligible_narrative_reference' if cid == 'narrative_coverage'
                       else 'raw_CSV_scan_cross_checked_with_in_memory_SQLite',
            prior_reference=prior, status='independent_oracle_prepared_not_an_application_score'))
    return dict(format='answer-audit-sql-oracle-v1', dataset_sha256=file_hash(dataset_path), scope=scope,
        sources=sources, reference_queries=queries, cases=cases,
        company_policy=dict(null_and_blank_names='excluded', order='count DESC, trimmed company ASC (binary)',
            ties_at_cutoff='exactly five; use company name to break ties',
            observed_missing_names=sum(r[3] is None or not r[3].strip() for r in rows)),
        comparison_policy='Compare ordered numeric results independently; inspect SQL conditions and displayed answer separately. Unknown result layouts require review, never automatic pass.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', required=True, type=Path)
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Refusing to overwrite an existing oracle.')
    result = build(args.raw_dir, args.dataset)
    with args.output.open('x') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({c['id']: c['expected_rows'] for c in result['cases']}, indent=2))

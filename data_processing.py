"""Prepare a single PostgreSQL population and an audit summary; do not sample narratives."""
import json
import os
import uuid
import warnings
from psycopg import sql
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from dataset import connect_database, project_path, SOURCE_COLUMNS
from semantic import install_views

REQUIRED_COLUMNS = SOURCE_COLUMNS[:-2]
PLACEHOLDER_TEXT = {'', 'n/a', 'na', 'none', 'null',
                    'i would like to provide this complaint anonymously'}


def is_meaningful_narrative(text: str, min_chars: int) -> bool:
    value = (text or '').strip()
    return value.lower() not in PLACEHOLDER_TEXT and len(value) >= min_chars


def prepare_data(csv_path: Path, db_url=None, target_product='Credit card',
                 start_date='2025-01-01', end_date='2025-12-31', min_narrative_chars=30,
                 chunk_size=50000, summary_path=None) -> dict:
    csv_path = Path(csv_path)
    sources = sorted(csv_path.glob('*.csv')) if csv_path.is_dir() else [csv_path]
    if not sources or any(not path.is_file() for path in sources):
        raise ValueError('No source CSV files found; existing outputs were preserved.')
    start, end = pd.Timestamp(start_date).normalize(), pd.Timestamp(end_date).normalize()
    if pd.isna(start) or pd.isna(end) or start > end:
        raise ValueError('A valid start_date <= end_date is required.')
    target_product = target_product.strip()
    if not target_product or min_narrative_chars < 1 or chunk_size < 1:
        raise ValueError('Product must be nonempty and narrative length/chunk size must be positive.')
    for source in sources:
        missing = set(REQUIRED_COLUMNS) - set(pd.read_csv(source, nrows=0).columns)
        if missing:
            raise ValueError(f'Missing expected columns in {source.name}: {sorted(missing)}')
    parts, raw_rows, invalid_dates, source_counts = [], 0, 0, []
    for source in sources:
        source_rows = 0
        for chunk in pd.read_csv(source, usecols=REQUIRED_COLUMNS, dtype=str, chunksize=chunk_size):
            raw_rows += len(chunk)
            source_rows += len(chunk)
            dates = pd.to_datetime(chunk['Date received'], errors='coerce').dt.normalize()
            invalid_dates += int(dates.isna().sum())
            selected = chunk[(chunk['Product'] == target_product) & dates.between(start, end)].copy()
            selected['Date received'] = dates.loc[selected.index].dt.strftime('%Y-%m-%d')
            if not selected.empty:
                parts.append(selected)
        source_counts.append({'csv_name': source.name, 'raw_records': source_rows})
    scoped = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=REQUIRED_COLUMNS)
    if scoped.empty:
        raise ValueError('No complaints match the requested scope; existing outputs were preserved.')
    scoped['Complaint ID'] = scoped['Complaint ID'].fillna('').str.strip()
    if not scoped['Complaint ID'].str.fullmatch(r'[0-9]{6,}').all():
        raise ValueError('Missing or invalid Complaint ID in scoped records; existing outputs were preserved.')
    scoped['Consumer complaint narrative'] = scoped['Consumer complaint narrative'].fillna('').str.strip()
    before = len(scoped)
    scoped = scoped.drop_duplicates().copy()
    if scoped['Complaint ID'].duplicated().any():
        raise ValueError('Conflicting rows share a Complaint ID; resolve the source data before processing.')
    scoped['month'] = scoped['Date received'].str[:7]
    scoped['has_meaningful_narrative'] = scoped['Consumer complaint narrative'].map(
        lambda text: int(is_meaningful_narrative(text, min_narrative_chars)))
    scoped = scoped.sort_values('Complaint ID').reset_index(drop=True)
    narratives = scoped[scoped['has_meaningful_narrative'] == 1]
    summary = {
        'schema_version': 3,
        'storage': 'PostgreSQL',
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'source': {'files': source_counts, 'raw_records': raw_rows},
        'scope': {'product': target_product, 'start_date': str(start.date()), 'end_date': str(end.date())},
        'validation': {'invalid_source_dates_excluded': invalid_dates,
                       'identical_duplicate_rows_removed': before - len(scoped),
                       'minimum_narrative_characters': min_narrative_chars},
        'sql_population': {'total_records': len(scoped), 'distinct_complaint_ids': len(scoped),
                           'narrative_records': len(narratives),
                           'narrative_coverage_pct': round(100 * len(narratives) / len(scoped), 2)},
        'rag_corpus': {'selection': 'all records where has_meaningful_narrative = 1; no sampling',
                       'eligible_records': len(narratives),
                       'month_distribution': {str(k): int(v) for k, v in narratives['month'].value_counts().sort_index().items()},
                       'note': 'Eligible records are not an assertion that the vector index has been built.'},
    }
    # A transaction preserves the previous population if any write/validation fails.
    persist_population(scoped, summary, db_url)
    summary_path = Path(summary_path) if summary_path else project_path('data/processed/phase1_summary.json')
    summary_tmp = summary_path.with_name(f'.{summary_path.name}.{uuid.uuid4().hex}.tmp')
    try:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_tmp.write_text(json.dumps(summary, indent=2), encoding='utf-8')
        os.replace(summary_tmp, summary_path)
    except OSError as exc:
        warnings.warn(f'PostgreSQL ingestion succeeded; summary export failed ({type(exc).__name__}). '
                      'dataset_metadata.summary remains authoritative.', RuntimeWarning)
    finally:
        try:
            summary_tmp.unlink(missing_ok=True)
        except OSError:
            pass
    return summary



def persist_population(scoped: pd.DataFrame, summary: dict, db_url=None) -> None:
    """Atomically replace the prepared population, with a revision for index checks."""
    with connect_database(db_url) as conn:
        # Serialize simultaneous ingestion runs for this application's database.
        conn.execute("SELECT pg_advisory_xact_lock(18472659)")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS complaints (
                "Date received" DATE NOT NULL,
                "Product" TEXT NOT NULL,
                "Sub-product" TEXT,
                "Issue" TEXT,
                "Sub-issue" TEXT,
                "Consumer complaint narrative" TEXT NOT NULL DEFAULT '',
                "Company" TEXT,
                "Company response to consumer" TEXT,
                "Complaint ID" TEXT PRIMARY KEY CHECK ("Complaint ID" ~ '^[0-9]{6,}$'),
                month TEXT NOT NULL,
                has_meaningful_narrative SMALLINT NOT NULL CHECK (has_meaningful_narrative IN (0,1))
            )
        """)
        conn.execute('CREATE INDEX IF NOT EXISTS complaint_scope ON complaints(lower("Product"), "Date received")')
        conn.execute('CREATE INDEX IF NOT EXISTS narrative_eligibility ON complaints(has_meaningful_narrative)')
        conn.execute("""
            CREATE TABLE IF NOT EXISTS dataset_metadata (
                singleton BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (singleton),
                revision TEXT NOT NULL,
                prepared_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
                summary JSONB NOT NULL
            )
        """)
        # Readers see the prior committed rows until the entire replacement commits.
        conn.execute('DELETE FROM complaints')
        columns = sql.SQL(', ').join(map(sql.Identifier, SOURCE_COLUMNS))
        statement = sql.SQL('COPY complaints ({}) FROM STDIN').format(columns)
        with conn.cursor().copy(statement) as copy:
            for row in scoped[SOURCE_COLUMNS].itertuples(index=False, name=None):
                values = [None if pd.isna(value) else value for value in row]
                values[-1] = int(values[-1])
                copy.write_row(values)
        if conn.execute('SELECT COUNT(*) FROM complaints').fetchone()[0] != len(scoped):
            raise RuntimeError('PostgreSQL row count verification failed; transaction rolled back.')
        conn.execute("""
            INSERT INTO dataset_metadata(singleton, revision, summary) VALUES(TRUE, %s, %s::jsonb)
            ON CONFLICT(singleton) DO UPDATE SET revision=EXCLUDED.revision,
                summary=EXCLUDED.summary, prepared_at=CURRENT_TIMESTAMP
        """, (uuid.uuid4().hex, json.dumps(summary)))
        # Any direct row changes also invalidate the version used by cached RAG readiness.
        conn.execute("""
            CREATE OR REPLACE FUNCTION bump_complaint_revision() RETURNS TRIGGER
            LANGUAGE plpgsql AS $$
            BEGIN
              UPDATE dataset_metadata SET revision=md5(clock_timestamp()::text || random()::text)
              WHERE singleton=TRUE;
              RETURN NULL;
            END;
            $$
        """)
        conn.execute('DROP TRIGGER IF EXISTS complaint_revision_changed ON complaints')
        conn.execute("""
            CREATE TRIGGER complaint_revision_changed AFTER INSERT OR UPDATE OR DELETE OR TRUNCATE
            ON complaints FOR EACH STATEMENT EXECUTE FUNCTION bump_complaint_revision()
        """)

        install_views(connection=conn)


def main() -> None:
    summary = prepare_data(
        project_path(os.getenv('CSV_PATH', 'data/raw')),
        target_product=os.getenv('TARGET_PRODUCT', 'Credit card'),
        start_date=os.getenv('START_DATE', '2025-01-01'), end_date=os.getenv('END_DATE', '2025-12-31'),
        min_narrative_chars=int(os.getenv('MIN_NARRATIVE_CHARS', '30')))
    print(json.dumps(summary, indent=2))
    print('Prepared PostgreSQL. See any summary-export warning above. Run python rag.py --index-only to synchronize the vector index.')


if __name__ == '__main__':
    main()

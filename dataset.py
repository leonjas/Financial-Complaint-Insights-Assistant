"""PostgreSQL access for complaint statistics and the narrative corpus."""
import os
from pathlib import Path
from typing import Optional

import pandas as pd
import psycopg
from psycopg.conninfo import make_conninfo
from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent
load_dotenv(PROJECT_DIR / '.env')

SOURCE_COLUMNS = [
    'Date received', 'Product', 'Sub-product', 'Issue', 'Sub-issue',
    'Consumer complaint narrative', 'Company', 'Company response to consumer', 'Complaint ID',
    'month', 'has_meaningful_narrative',
]


def verified_company_label(value, stored_labels):
    """Expand the reviewed Chase alias only when the stored names corroborate it."""
    if value.strip().casefold() == 'chase':
        candidates = {name for name in stored_labels if 'chase' in name.casefold()}
        if len(candidates) == 1:
            label = next(iter(candidates))
            if label.casefold() == 'jpmorgan chase & co.':
                return label
    return value


def project_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_DIR / path


def database_url(value: Optional[str] = None) -> str:
    """Resolve PostgreSQL credentials without exposing them in logs."""
    if value:
        return str(value)
    if os.getenv('DATABASE_URL'):
        return os.environ['DATABASE_URL']
    password = os.getenv('POSTGRES_PASSWORD')
    if not password:
        raise ValueError('Set POSTGRES_PASSWORD (or DATABASE_URL) in .env. See README.md.')
    return make_conninfo(host=os.getenv('POSTGRES_HOST', '127.0.0.1'),
                         port=os.getenv('POSTGRES_PORT', '5432'),
                         dbname=os.getenv('POSTGRES_DB', 'complaints'),
                         user=os.getenv('POSTGRES_USER', 'complaints_app'), password=password)


def connect_database(url=None, readonly=False):
    conn = psycopg.connect(database_url(url), connect_timeout=10,
                          application_name='complaint_insights',
                          options='-c search_path=public -c statement_timeout=60000')
    conn.read_only = readonly
    if readonly:
        conn.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
    return conn


def connect_readonly(url=None):
    return connect_database(url, readonly=True)


def load_narratives(url=None) -> pd.DataFrame:
    with connect_readonly(url) as conn:
        cur = conn.execute('SELECT * FROM complaints WHERE has_meaningful_narrative = 1 ORDER BY "Complaint ID" COLLATE "C"')
        df = pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])
    # Canonical strings keep the fingerprint compatible with existing Chroma embeddings.
    if not df.empty:
        df['Date received'] = df['Date received'].map(lambda value: value.isoformat() if hasattr(value, 'isoformat') else str(value)[:10])
    return df


def dataset_scope(url=None) -> dict:
    with connect_readonly(url) as conn:
        total, narratives, start, end = conn.execute(
            'SELECT COUNT(*), COALESCE(SUM(has_meaningful_narrative),0), '
            'MIN("Date received"), MAX("Date received") FROM complaints'
        ).fetchone()
        products = [r[0] for r in conn.execute('SELECT DISTINCT "Product" FROM complaints ORDER BY "Product"')]
        metadata = conn.execute('SELECT summary FROM dataset_metadata WHERE singleton').fetchone()
        configured = (metadata[0].get('scope', {}) if metadata else {})
    return {'total_records': total, 'narrative_records': narratives,
            'start_date': configured.get('start_date') or (start.isoformat() if start else None),
            'end_date': configured.get('end_date') or (end.isoformat() if end else None),
            'observed_start': start.isoformat() if start else None,
            'observed_end': end.isoformat() if end else None, 'products': products}


def dataset_version(url=None) -> str:
    with connect_readonly(url) as conn:
        row = conn.execute('SELECT revision FROM dataset_metadata WHERE singleton = TRUE').fetchone()
    if not row:
        raise RuntimeError('PostgreSQL data is not prepared. Run python3 data_processing.py.')
    return row[0]


def describe_scope(scope: dict) -> str:
    return (f"SQL population: {scope['total_records']:,} complaints; products: "
            f"{', '.join(scope['products'])}; dates: {scope['start_date']} to {scope['end_date']}. "
            f"RAG corpus: all {scope['narrative_records']:,} eligible narratives, without sampling. "
            'Retrieved examples are not population prevalence estimates.')

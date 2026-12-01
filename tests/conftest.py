import os
import uuid

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict, make_conninfo
import pytest


@pytest.fixture(autouse=True)
def offline_reranking(monkeypatch):
    """Existing tests must not use a developer's real Cohere credentials."""
    monkeypatch.setenv('RAG_RERANK_ENABLED', 'false')
    monkeypatch.delenv('COHERE_API_KEY', raising=False)
    monkeypatch.delenv('RAG_RERANK_MIN_SCORE', raising=False)


@pytest.fixture(autouse=True)
def no_tokenizer_downloads(monkeypatch):
    """Application regressions require cached encodings and never fetch them."""
    def reject_download(path):
        raise AssertionError('Tokenizer cache missing: prepare tiktoken encodings before running offline tests.')
    monkeypatch.setattr('tiktoken.load.read_file', reject_download)


@pytest.fixture
def pg_database():
    """Each integration test uses a separate disposable PostgreSQL database."""
    url = os.getenv('TEST_DATABASE_URL')
    if not url:
        pytest.skip('Set TEST_DATABASE_URL to run PostgreSQL integration tests.')
    name = 'complaints_test_' + uuid.uuid4().hex
    options = conninfo_to_dict(url)
    with psycopg.connect(url, autocommit=True) as admin:
        admin.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(name)))
    options['dbname'] = name
    try:
        yield make_conninfo(**options)
    finally:
        with psycopg.connect(url, autocommit=True) as admin:
            admin.execute(sql.SQL('DROP DATABASE {} WITH (FORCE)').format(sql.Identifier(name)))

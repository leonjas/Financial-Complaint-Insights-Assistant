"""Cohere second-stage ranking; extracted from the tested isolated prototype.

Keep source objects intact. Scores order sources, not certify their relevance or
truth. An optional minimum score must be calibrated outside the application.
"""
import math
import os
import time

import httpx
import yaml

MODEL = 'rerank-v5.0-pro'
ENDPOINT = 'https://api.cohere.com/v2/rerank'
MAX_TOKENS_PER_DOC = 30000


class RerankUnavailable(Exception):
    """Sanitized failure reason, safe to log without credentials or source text."""


class CohereReranker:
    def __init__(self):
        flag = os.getenv('RAG_RERANK_ENABLED', 'true').strip().lower()
        if flag not in ('true', 'false', '1', '0'):
            raise ValueError('RAG_RERANK_ENABLED must be true or false.')
        self.enabled = flag in ('true', '1')
        self.api_key = os.getenv('COHERE_API_KEY', '').strip()
        value = os.getenv('RAG_RERANK_MIN_SCORE', '').strip()
        self.min_score = None
        if value:
            try:
                threshold = float(value)
            except ValueError:
                raise ValueError('RAG_RERANK_MIN_SCORE must be blank or a finite number from 0 to 1.') from None
            if not math.isfinite(threshold) or not 0 <= threshold <= 1:
                raise ValueError('RAG_RERANK_MIN_SCORE must be blank or a finite number from 0 to 1.')
            self.min_score = threshold

    @property
    def available(self):
        return self.enabled and bool(self.api_key)

    def _request(self, body):
        # One bounded attempt, no implicit retries, redirects, alternate models
        # or endpoints. Callers explicitly report a semantic-search fallback.
        try:
            with httpx.Client(timeout=15.0, follow_redirects=False, trust_env=False) as client:
                response = client.post(ENDPOINT, json=body,
                    headers={'Authorization': 'Bearer ' + self.api_key})
                if response.status_code != 200:
                    raise RerankUnavailable('http_' + str(response.status_code))
                return response.json()
        except httpx.TransportError as exc:
            raise RerankUnavailable(type(exc).__name__) from None
        except ValueError:
            raise RerankUnavailable('invalid_json') from None

    def rank(self, question, candidates, limit):
        """Stable full ranking, optional score filtering, then at most limit.

        The caller checks metadata scope before sending any text to Cohere.
        Full narratives and verified metadata use the prototype's YAML format.
        Provider index/score validation prevents misattributing a source.
        """
        if not self.available:
            raise RerankUnavailable('disabled' if not self.enabled else 'missing_api_key')
        if not candidates:
            return [], {'type': 'reranking', 'status': 'empty_candidate_pool', 'ranking': []}
        ids = [c.complaint_id for c in candidates]
        if len(ids) != len(set(ids)) or any(not c.citable or not c.narrative.strip() for c in candidates):
            raise RerankUnavailable('invalid_candidate_sources')
        documents = [yaml.safe_dump({
            **{key: getattr(c, key) for key in ('company', 'product', 'date_received', 'issue', 'sub_issue')},
            'narrative': c.narrative}, allow_unicode=True, sort_keys=False) for c in candidates]
        started = time.monotonic()
        raw = self._request({'model': MODEL, 'query': question, 'documents': documents,
                             'top_n': len(candidates), 'max_tokens_per_doc': MAX_TOKENS_PER_DOC})
        rows = raw.get('results') if isinstance(raw, dict) else None
        if not isinstance(rows, list) or len(rows) != len(candidates):
            raise RerankUnavailable('incomplete_ranking')
        seen = set()
        for row in rows:
            if (not isinstance(row, dict) or type(row.get('index')) is not int
                    or not 0 <= row['index'] < len(candidates) or row['index'] in seen
                    or type(row.get('relevance_score')) not in (int, float)
                    or not math.isfinite(row['relevance_score'])
                    or not 0 <= row['relevance_score'] <= 1):
                raise RerankUnavailable('invalid_ranking')
            seen.add(row['index'])
        ranked = sorted(rows, key=lambda row: (-row['relevance_score'], row['index']))
        qualifying = [row for row in ranked if self.min_score is None or row['relevance_score'] >= self.min_score]
        selected = [candidates[row['index']] for row in qualifying[:limit]]
        detail = {'type': 'reranking', 'status': 'ranked', 'model': MODEL,
            'candidate_count': len(candidates), 'threshold': self.min_score,
            'threshold_applied': self.min_score is not None,
            'qualifying_count': len(qualifying), 'selected_ids': [c.complaint_id for c in selected],
            'ranking': [{'rank': n, 'semantic_rank': row['index']+1,
                         'complaint_id': ids[row['index']], 'relevance_score': row['relevance_score']}
                        for n, row in enumerate(ranked, 1)],
            'max_tokens_per_doc': MAX_TOKENS_PER_DOC,
            'elapsed_seconds': round(time.monotonic()-started, 3),
            'message': 'Ranking diagnostics only; only evidence rows can support citations. Scores are not relevance probabilities.'}
        meta = raw.get('meta')
        if isinstance(meta, dict) and isinstance(meta.get('billed_units'), dict):
            detail['billed_units'] = meta['billed_units']
        if not selected:
            detail.update(type='rerank_no_qualifying_evidence', status='insufficient_matching_evidence',
                message='No candidate passed the configured relevance threshold. This is insufficient matching evidence in the retrieved pool, not proof that no matching complaint exists in the database.')
        return selected, detail

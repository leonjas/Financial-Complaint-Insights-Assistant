"""Evaluation-only HTTP request cap and API usage ledger; never changes prompts."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import hashlib
import threading
import time
from unittest.mock import patch

import httpx


MINI_MODEL = 'gpt-5.4-mini-2026-03-17'
# Standard USD per million uncached input, cached input, output tokens.
CHAT_PRICES = {'gpt-4o-mini': (0.15, 0.075, 0.60), MINI_MODEL: (0.75, 0.075, 4.50)}


class RequestGuardStopped(BaseException):
    """Bypass SDK/application retry handlers when the guard refuses a request."""


class RequestGuard:
    def __init__(self, max_requests=25, max_requests_per_case=8, outer_model='gpt-4o-mini',
                 allow_async=False, evaluation_texts=None, capture_responses=False):
        if outer_model not in CHAT_PRICES:
            raise ValueError('Unsupported evaluation outer model.')
        self.outer_model = outer_model
        self.allow_async = allow_async
        self.evaluation_texts = evaluation_texts
        self.capture_responses = capture_responses
        if any(type(n) is not int or n < 1 for n in (max_requests, max_requests_per_case)):
            raise ValueError('Request limits must be positive integers.')
        self.max_requests = max_requests
        self.max_requests_per_case = max_requests_per_case
        self.case_id = None
        self.records = []
        self.stopped_reason = None
        self.lock = threading.Lock()

    def stop(self, reason):
        self.stopped_reason = reason
        raise RequestGuardStopped(reason)

    def start_case(self, case_id):
        self.case_id = case_id

    def _reserve(self, request):
        with self.lock:
            if self.stopped_reason:
                self.stop(self.stopped_reason)
            if self.case_id is None:
                self.stop('No active evaluation case.')
            if len(self.records) >= self.max_requests:
                self.stop('Total outbound request limit reached.')
            if sum(r['case_id'] == self.case_id for r in self.records) >= self.max_requests_per_case:
                self.stop('Per-case outbound request limit reached.')
            url = request.url
            if (request.method != 'POST' or url.scheme != 'https' or url.host != 'api.openai.com'
                    or url.port not in (None, 443) or url.query
                    or url.path not in ('/v1/chat/completions', '/v1/embeddings')):
                self.stop('Unexpected HTTP endpoint blocked.')
            try:
                body = json.loads(request.content)
            except (ValueError, httpx.RequestNotRead):
                self.stop('Unreadable HTTP request blocked.')
            if not isinstance(body, dict):
                self.stop('Non-object API request blocked.')
            kind = 'chat' if url.path.endswith('/completions') else 'query_embedding'
            model = body.get('model')
            allowed = {self.outer_model, 'gpt-4o-mini'} if kind == 'chat' else {'text-embedding-3-small'}
            if model not in allowed or body.get('stream'):
                self.stop('Unapproved model or streaming request blocked.')
            if model == MINI_MODEL and (body.get('reasoning_effort') != 'none' or body.get('temperature') != 0.1):
                self.stop('Unapproved Mini reasoning or temperature blocked.')
            if self.outer_model == MINI_MODEL and model == 'gpt-4o-mini':
                if body.get('tools') or body.get('response_format', {}).get('type') != 'json_schema':
                    self.stop('Only the unchanged SQL planner may use GPT-4o-mini in this comparison.')
            if kind == 'query_embedding' and self.evaluation_texts is not None:
                inputs = body.get('input')
                text = inputs if isinstance(inputs, str) else (inputs[0] if isinstance(inputs, list) and len(inputs) == 1 else None)
                if not isinstance(text, str) or text not in self.evaluation_texts.get(self.case_id, ()):
                    self.stop('Only frozen answer/reference embeddings are permitted.')
                kind = 'answer_embedding'
            elif kind == 'query_embedding':
                inputs = body.get('input')
                if (not isinstance(inputs, list) or len(inputs) != 1
                        or not isinstance(inputs[0], str) or not 1 <= len(inputs[0]) <= 4000):
                    self.stop('Only single query embeddings are permitted.')
            record = {'number': len(self.records) + 1, 'case_id': self.case_id,
                      'kind': kind, 'model': model,
                      'request_parameters': {k: body[k] for k in ('reasoning_effort', 'temperature', 'tool_choice') if k in body},
                      'started_at': datetime.now(timezone.utc).isoformat(),
                      'http_status': None, 'usage': None, 'estimated_usd': None}
            self.records.append(record)  # Reserve before dispatch, including failed attempts/retries.
            return record

    @staticmethod
    def _usage(record, response):
        record['http_status'] = response.status_code
        record['request_id'] = response.headers.get('x-request-id')
        if not response.is_success:
            return
        try:
            body = response.json()
            usage = body.get('usage')
            if not isinstance(usage, dict):
                return
            prompt = usage['prompt_tokens']
            completion = usage.get('completion_tokens', 0)
            cached = (usage.get('prompt_tokens_details') or {}).get('cached_tokens', 0)
            if any(type(n) is not int or n < 0 for n in (prompt, completion, cached)) or cached > prompt:
                return
            record['usage'] = {'prompt_tokens': prompt, 'completion_tokens': completion,
                               'cached_prompt_tokens': cached, 'total_tokens': prompt + completion}
            record['response_model'] = body.get('model')
            record['reasoning_tokens'] = (usage.get('completion_tokens_details') or {}).get('reasoning_tokens')
            record['finish_reasons'] = [c.get('finish_reason') for c in body.get('choices', [])]
            rates = CHAT_PRICES[record['model']] if record['kind'] == 'chat' else (0.02, 0, 0)
            record['estimated_usd'] = ((prompt - cached) * rates[0] + cached * rates[1] + completion * rates[2]) / 1_000_000
        except (ValueError, KeyError, TypeError, AttributeError):
            return  # Missing/malformed usage remains explicitly unknown, never zero-filled.

    @contextmanager
    def installed(self):
        original_send = httpx.Client.send
        original_async_send = httpx.AsyncClient.send

        def send(client, request, **kwargs):
            record = self._reserve(request)
            # Redirects could otherwise issue uncounted HTTP requests inside Client.send.
            kwargs['follow_redirects'] = False
            started = time.monotonic()
            try:
                response = original_send(client, request, **kwargs)
                response.read()
                self._usage(record, response)
                if self.capture_responses and record['kind'] == 'chat':
                    record['response_text'] = response.text
                # Fail closed before SDK or application-level handlers can retry a rejected configuration.
                if self.outer_model == MINI_MODEL and response.status_code in {400, 401, 403, 404, 422}:
                    self.stop('API rejected request/access/configuration (HTTP %s); no fallback permitted.' % response.status_code)
                return response
            except BaseException as exc:
                record['exception_type'] = type(exc).__name__
                raise
            finally:
                record['elapsed_seconds'] = round(time.monotonic() - started, 3)

        async def async_send(client, request, **kwargs):
            if not self.allow_async:
                self.stop('Unexpected asynchronous HTTP request blocked.')
            record = self._reserve(request)
            kwargs['follow_redirects'] = False
            started = time.monotonic()
            try:
                response = await original_async_send(client, request, **kwargs)
                await response.aread()
                self._usage(record, response)
                if self.capture_responses and record['kind'] == 'chat':
                    record['response_text'] = response.text
                if self.outer_model == MINI_MODEL and response.status_code in {400, 401, 403, 404, 422}:
                    self.stop('API rejected request/access/configuration (HTTP %s); no fallback permitted.' % response.status_code)
                return response
            except BaseException as exc:
                record['exception_type'] = type(exc).__name__
                raise
            finally:
                record['elapsed_seconds'] = round(time.monotonic() - started, 3)

        with patch.object(httpx.Client, 'send', send), patch.object(httpx.AsyncClient, 'send', async_send):
            yield self

    def summary(self, case_id=None):
        records = [r for r in self.records if case_id is None or r['case_id'] == case_id]
        usage = [r['usage'] for r in records if r['usage'] is not None]
        known_cost = sum(r['estimated_usd'] for r in records if r['estimated_usd'] is not None)
        unknown = sum(r['usage'] is None for r in records)
        return {'outbound_requests': len(records),
                'chat_requests': sum(r['kind'] == 'chat' for r in records),
                'query_embedding_requests': sum(r['kind'] == 'query_embedding' for r in records),
                'answer_embedding_requests': sum(r['kind'] == 'answer_embedding' for r in records),
                'requests_without_usage': unknown,
                'reported_tokens': {key: sum(u[key] for u in usage) for key in
                    ('prompt_tokens', 'completion_tokens', 'cached_prompt_tokens', 'total_tokens')},
                'known_usage_estimated_usd': round(known_cost, 9),
                'total_estimated_usd': None if unknown else round(known_cost, 9)}

    def report(self):
        return {'outer_model': self.outer_model, 'max_requests': self.max_requests, 'max_requests_per_case': self.max_requests_per_case,
                'limit_type': 'HTTP requests including SDK/application retries; not a dollar cap',
                'async_enabled': self.allow_async, 'answer_embeddings_allowlisted': self.evaluation_texts is not None,
                'stopped_reason': self.stopped_reason, 'summary': self.summary(), 'requests': self.records}


class EndToEndRequestGuard(RequestGuard):
    """Same HTTP guard, extended to the production Cohere endpoint and frozen cases."""
    def __init__(self, case_ids, max_requests=100, max_requests_per_case=7):
        super().__init__(max_requests, max_requests_per_case, MINI_MODEL, capture_responses=True)
        if not case_ids or len(set(case_ids)) != len(case_ids):
            raise ValueError('Select unique approved cases.')
        if max_requests > 100 or max_requests_per_case > 7:
            raise ValueError('Limits exceed the prepared 22-case plan.')
        self.allowed_cases = set(case_ids)
        self.started_cases = set()
        self.lock = threading.RLock()

    def start_case(self, case_id):
        if case_id not in self.allowed_cases or case_id in self.started_cases:
            self.stop('Unknown or already started case; automatic reruns are forbidden.')
        self.started_cases.add(case_id)
        super().start_case(case_id)

    def _reserve(self, request):
        with self.lock:
            if self.stopped_reason:
                self.stop(self.stopped_reason)
            if self.case_id not in self.allowed_cases:
                self.stop('No approved active case.')
            try:
                body = json.loads(request.content)
            except (ValueError, httpx.RequestNotRead):
                self.stop('Unreadable request.')
            fingerprint = hashlib.sha256(str(request.url).encode() + b'\n' + request.content).hexdigest()
            if sum(r.get('fingerprint') == fingerprint and r['case_id'] == self.case_id for r in self.records) >= 2:
                self.stop('Two attempts per identical request reached.')
            if request.url.host != 'api.cohere.com':
                record = super()._reserve(request)
            else:
                if len(self.records) >= self.max_requests:
                    self.stop('Total outbound request limit reached.')
                if sum(r['case_id'] == self.case_id for r in self.records) >= self.max_requests_per_case:
                    self.stop('Per-case outbound request limit reached.')
                if (request.method != 'POST' or str(request.url) != 'https://api.cohere.com/v2/rerank'
                        or not isinstance(body, dict)
                        or set(body) != {'model', 'query', 'documents', 'top_n', 'max_tokens_per_doc'}
                        or body['model'] != 'rerank-v5.0-pro' or not isinstance(body['query'], str)
                        or not 1 <= len(body['query']) <= 4000
                        or not isinstance(body['documents'], list) or not 1 <= len(body['documents']) <= 10
                        or not all(isinstance(d, str) and d.strip() for d in body['documents'])
                        or body['top_n'] != len(body['documents']) or body['max_tokens_per_doc'] != 30000):
                    self.stop('Unapproved Cohere request blocked.')
                record = dict(number=len(self.records)+1, case_id=self.case_id, kind='rerank',
                    model=body['model'], started_at=datetime.now(timezone.utc).isoformat(),
                    http_status=None, usage=None, estimated_usd=None)
                self.records.append(record)
            record.update(request_body=body, fingerprint=fingerprint)
            return record

    def _usage(self, record, response):
        record['response_text'] = response.text
        if record['kind'] != 'rerank':
            return super()._usage(record, response)
        record['http_status'] = response.status_code
        if not response.is_success:
            return
        try:
            units = response.json().get('meta', {}).get('billed_units', {})
            record['billed_units'] = units
            tokens = units.get('input_tokens')
            if type(tokens) is int and tokens >= 0:
                record['usage'] = dict(prompt_tokens=tokens, completion_tokens=0,
                    cached_prompt_tokens=0, total_tokens=tokens)
                record['estimated_usd'] = tokens * .05 / 1_000_000
        except (ValueError, TypeError, AttributeError):
            pass  # Missing usage remains unknown, including trial requests.

    def report(self):
        return {**super().report(), 'max_attempts_per_identical_request': 2,
                'rerank_requests': sum(r['kind'] == 'rerank' for r in self.records),
                'cohere_price_usd_per_million_input_tokens': .05}

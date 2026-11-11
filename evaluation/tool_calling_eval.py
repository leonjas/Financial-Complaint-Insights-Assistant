"""Phase one: actual application tool selection scored with Ragas; default is a plan."""
import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import time
import warnings

# Ragas imports transitive tracing libraries; no external tracking is enabled here.
os.environ['RAGAS_DO_NOT_TRACK'] = 'true'
os.environ['LANGSMITH_TRACING'] = 'false'
os.environ['LANGCHAIN_TRACING_V2'] = 'false'
os.environ['ANONYMIZED_TELEMETRY'] = 'False'

from evaluation.schema import DEFAULT_DATASET, ROOT, argument_errors, canonical_call, load_dataset
from evaluation.request_guard import RequestGuard, RequestGuardStopped, CHAT_PRICES, MINI_MODEL

RAGAS_VERSION = '0.4.3'
REPORT_VERSION = 3


def ragas_types():
    if version('ragas') != RAGAS_VERSION:
        raise RuntimeError(f'Install requirements-evaluation.txt: scoring is pinned to ragas=={RAGAS_VERSION}.')
    from ragas.metrics.collections import ToolCallAccuracy
    from ragas.messages import HumanMessage, AIMessage, ToolCall
    return ToolCallAccuracy, HumanMessage, AIMessage, ToolCall


class SelectionTrace:
    """Observe the actual completion message before any tool executes."""
    def __init__(self):
        self.calls = []
        self.raw_model_answer = None

    def observe(self, message):
        if not message.tool_calls:
            self.raw_model_answer = message.content
        for selected in message.tool_calls or []:
            raw = selected.function.arguments
            call = {'name': selected.function.name, 'arguments': None,
                    'tool_call_id': selected.id, 'raw_arguments': raw}
            try:
                args = json.loads(raw or '{}')
                if not isinstance(args, dict):
                    raise ValueError('Tool arguments must be a JSON object.')
                call['arguments'] = args
            except (TypeError, ValueError):
                call['capture_error'] = 'invalid_argument_json'
            self.calls.append(call)


def to_ragas_messages(question, calls):
    """Selection-only projection; never invent tool outcomes or demonstration calls."""
    _, HumanMessage, AIMessage, ToolCall = ragas_types()
    messages = [HumanMessage(content=question)]
    if calls:
        messages.append(AIMessage(content='', tool_calls=[
            ToolCall(name=c['name'], args=c['arguments']) for c in calls]))
    return messages


def comparison_details(expected, actual, strict):
    """Pair exact calls first, then explain remaining same-tool mismatches."""
    details, remaining = [], list(enumerate(actual))
    unmatched = []
    for ref in expected:
        match = next((i for i, (_, got) in enumerate(remaining) if got == ref), None)
        if match is None:
            unmatched.append(ref)
        else:
            remaining.pop(match)
    unordered_exact = not unmatched and not remaining
    if strict and unordered_exact and actual != expected:
        details.append({'kind': 'wrong_order', 'expected': expected, 'actual': actual})
    for ref in unmatched:
        match = next((i for i, (_, got) in enumerate(remaining) if got['name'] == ref['name']), None)
        if match is None:
            details.append({'kind': 'missing_call', 'expected': ref})
            continue
        actual_index, got = remaining.pop(match)
        keys = sorted(set(ref['arguments']) | set(got['arguments']))
        differences = {key: {'expected': ref['arguments'].get(key), 'actual': got['arguments'].get(key)}
                       for key in keys if key not in ref['arguments'] or key not in got['arguments']
                       or ref['arguments'][key] != got['arguments'][key]}
        details.append({'kind': 'incorrect_arguments', 'tool': ref['name'],
                        'actual_index': actual_index, 'differences': differences,
                        'unexpected_argument_keys': sorted(set(got['arguments']) - set(ref['arguments']))})
    for index, got in remaining:
        details.append({'kind': 'unexpected_call', 'actual_index': index, 'actual': got})
    if any(d['kind'] == 'missing_call' for d in details) and any(d['kind'] == 'unexpected_call' for d in details):
        details.append({'kind': 'wrong_tool_selection'})
    if strict and not unordered_exact and [c['name'] for c in expected] != [c['name'] for c in actual]:
        if Counter(c['name'] for c in expected) == Counter(c['name'] for c in actual):
            details.append({'kind': 'wrong_order'})
    return details


async def score_case(case, calls):
    """Ragas score plus an exact-argument pass gate; no LLM judge is used."""
    invalid = []
    for index, call in enumerate(calls):
        errors = ([call['capture_error']] if call.get('capture_error') else
                  argument_errors(call['name'], call['arguments']))
        if errors:
            invalid.append({'kind': 'invalid_tool_call', 'actual_index': index, 'errors': errors})
    if invalid:
        return {'ragas_score': None, 'score': 0.0, 'passed': False,
                'matched_reference_plan': None, 'failure_details': invalid,
                'manual_review_required': False}
    actual = [canonical_call(c) for c in calls]
    plans = [case.expected_tool_calls] + [alternative.calls for alternative in case.accepted_alternatives]
    ToolCallAccuracy, _, _, ToolCall = ragas_types()
    results = []
    for index, plan in enumerate(plans):
        expected = [canonical_call(c.model_dump()) for c in plan]
        details = comparison_details(expected, actual, case.order == 'strict')
        if not expected:
            raw = float(not actual)  # Explicit no-tool assertion, not vacuous success.
            method = 'deterministic_no_tool_assertion'
        else:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                metric = await ToolCallAccuracy(strict_order=case.order == 'strict').ascore(
                    user_input=to_ragas_messages(case.question, actual),
                    reference_tool_calls=[ToolCall(name=c['name'], args=c['arguments']) for c in expected])
            raw, method = float(metric.value), 'ragas.ToolCallAccuracy'
        # Ragas 0.4.3 compares reference keys only. Do not allow an extra filter
        # to retain a perfect score. Keep its unmodified score for transparency.
        unexpected_keys = any(d.get('unexpected_argument_keys') for d in details)
        score = 0.0 if unexpected_keys else raw
        results.append({'ragas_score': raw if expected else None, 'score': score,
            'passed': raw == 1.0 and not details, 'scoring_method': method,
            'matched_reference_plan': index, 'failure_details': details,
            'canonical_expected_calls': expected, 'canonical_actual_calls': actual,
            'manual_review_required': any('question' in d.get('differences', {}) for d in details)})
    # Alternatives are independently authored, finite accepted plans; never derived from predictions.
    result = max(results, key=lambda r: (r['passed'], r['score'], -len(r['failure_details'])))
    result['free_text_only_mismatch'] = bool(result['failure_details']) and all(
        d['kind'] == 'incorrect_arguments' and set(d['differences']) == {'question'}
        for d in result['failure_details'])
    return result


async def evaluate_case(case, ask):
    trace = SelectionTrace()
    started = time.monotonic()
    result, request_error = {}, None
    try:
        result = ask(case.question, on_tool_selection=trace.observe)
    except (Exception, RequestGuardStopped) as exc:
        # Exceptions may contain connection credentials; retain the type, not a raw traceback.
        request_error = {'kind': 'application_exception', 'exception_type': type(exc).__name__}
    tool_errors = [{'tool': c['tool_name'], 'status': c['result'].get('status'),
                    'error': c['result'].get('error')}
                   for c in result.get('tool_calls', [])
                   if c['result'].get('status') == 'error' or (
                       c['result'].get('error') and c['result'].get('status', 'error') == 'error')]
    try:
        scored = await score_case(case, trace.calls)
    except Exception as exc:
        scored = {'ragas_score': None, 'score': 0.0, 'passed': False,
                  'failure_details': [{'kind': 'scoring_error', 'exception_type': type(exc).__name__}],
                  'manual_review_required': True, 'matched_reference_plan': None}
    if request_error or tool_errors:
        scored['selection_score_before_execution_error'] = scored['score']
        scored['score'], scored['passed'] = 0.0, False
        scored['failure_details'].append({'kind': 'execution_error'})
    scored['selection_assessment'] = (
        'manual_review_free_text' if scored.get('free_text_only_mismatch') else
        'reference_match' if not any(d['kind'] != 'execution_error' for d in scored['failure_details']) else
        'reference_mismatch')
    return {'id': case.id, 'question': case.question, 'category': case.category,
            'expected_tool_calls': [c.model_dump() for c in case.expected_tool_calls],
            'accepted_alternatives': [a.model_dump() for a in case.accepted_alternatives],
            'order': case.order, 'reference_review_status': case.review_status,
            'actual_tool_calls': trace.calls, **scored,
            'executed_tool_calls': result.get('tool_calls', []),
            'execution_error': request_error, 'tool_execution_errors': tool_errors,
            'raw_model_answer': trace.raw_model_answer,
            'final_answer': result.get('final_answer'), 'usage': result.get('usage'),
            'answer_validation_errors': result.get('validation_errors', []),
            'elapsed_seconds': round(time.monotonic() - started, 3)}


def summarize(results, planned):
    attempted = len(results)
    return {'planned': planned, 'attempted': attempted, 'not_run': planned - attempted,
            'passed': sum(r['passed'] for r in results),
            'execution_errors': sum(bool(r['execution_error'] or r['tool_execution_errors']) for r in results),
            'scoring_errors': sum(any(d['kind'] == 'scoring_error' for d in r['failure_details']) for r in results),
            'manual_review_required': sum(r['manual_review_required'] for r in results),
            'free_text_only_review': sum(r.get('free_text_only_mismatch', False) for r in results),
            'mean_tool_call_accuracy': sum(r['score'] for r in results) / attempted if attempted else None,
            'exact_pass_rate': sum(r['passed'] for r in results) / attempted if attempted else None}


def select_cases(dataset, ids=None, limit=None, include_manual=False):
    known = {case.id for case in dataset.cases}
    if ids and (set(ids) - known or len(set(ids)) != len(ids)):
        raise ValueError('Case selection contains unknown or duplicate IDs.')
    if limit is not None and limit < 1:
        raise ValueError('Limit must be positive.')
    cases = [c for c in dataset.cases if not ids or c.id in ids]
    if ids and not include_manual and any(c.review_status == 'manual_review' for c in cases):
        raise ValueError('Selected cases need reference review; use --include-manual-review only after reviewing them.')
    cases = [c for c in cases if include_manual or c.review_status == 'ready']
    return cases[:limit] if limit else cases


def execution_plan(dataset, cases):
    low = high = embeddings = 0
    for case in cases:
        ranges = []
        for calls in [case.expected_tool_calls] + [a.calls for a in case.accepted_alternatives]:
            sql = sum(c.name == 'query_complaints' for c in calls)
            rag = sum(c.name == 'retrieve_complaint_narratives' for c in calls)
            rounds = len(calls) if case.order == 'strict' else int(bool(calls))
            ranges.append((1 + rounds + sql, 1 + len(calls) + 2*sql, rag))
        low += min(r[0] for r in ranges)
        high += max(r[1] for r in ranges)
        embeddings += max(r[2] for r in ranges)
    base_chat = os.getenv('OPENAI_CHAT_MODEL', 'gpt-4o-mini')
    chat = os.getenv('OPENAI_TOOL_MODEL', base_chat)
    sql_model = os.getenv('OPENAI_SQL_MODEL', base_chat)
    embedding = os.getenv('OPENAI_EMBEDDING_MODEL', 'text-embedding-3-small')
    # Pricing snapshot is explicit, not a promise or a runtime spending cap.
    estimate = None
    if chat in CHAT_PRICES and sql_model == 'gpt-4o-mini' and embedding == 'text-embedding-3-small':
        # Conservatively price every projected chat at the outer-model rate.
        rates = CHAT_PRICES[chat]
        per_chat = (12000 * rates[0] + 750 * rates[2]) / 1_000_000
        embedding_cost = embeddings * 100 * 0.02 / 1_000_000
        estimate = [round(low*per_chat + embedding_cost, 4), round(high*per_chat + embedding_cost, 4)]
    selected = {c.id for c in cases}
    return {'mode': 'plan_only', 'dataset_id': dataset.dataset_id, 'case_count': len(cases),
        'case_ids': [c.id for c in cases],
        'not_selected': [{'id': c.id, 'review_status': c.review_status} for c in dataset.cases if c.id not in selected],
        'models': {'chat': chat, 'sql': sql_model, 'embedding': embedding},
        'outer_agent_parameters': {'temperature': 0.1, 'reasoning_effort': 'none' if chat == MINI_MODEL else None},
        'projected_chat_requests': [low, high], 'projected_query_embedding_requests_up_to': embeddings,
        'judge_requests': 0, 'narrative_embedding_requests': 0,
        'application_logical_call_ceiling': {'chat': len(cases)*31, 'query_embedding': len(cases)*12},
        'retry_note': 'Logical ceilings exclude SDK retries: chat requests can have 2 HTTP attempts; embedding requests up to 6. Actual plans can differ from references.',
        'estimated_usd': estimate, 'pricing_checked': '2026-11-11',
        'pricing_sources': ['https://developers.openai.com/api/docs/models/gpt-5.4-mini',
                            'https://developers.openai.com/api/docs/models/gpt-4o-mini',
                            'https://developers.openai.com/api/docs/models/text-embedding-3-small'],
        'estimate_assumptions': '12,000 input + 750 output tokens per chat; 100 tokens per query embedding; all chats conservatively priced at the configured outer-model uncached rates; embeddings $0.02 per million. Not measured usage or a spending cap. Recheck prices before approval; unknown model pricing is not guessed.',
        'approval_required': True,
        'data_sent_on_live_run': 'Questions, tool schemas, SQL/schema context, tool results, and retrieved complaint evidence go to configured OpenAI APIs. Ragas scoring itself is local.'}


def verify_live_dataset(dataset):
    from dataset import connect_readonly
    with connect_readonly() as conn:
        revision, summary = conn.execute('SELECT revision, summary FROM dataset_metadata WHERE singleton').fetchone()
        scope = summary['scope']
        counts = conn.execute('SELECT COUNT(*), SUM(has_meaningful_narrative) FROM complaints').fetchone()
    expected = dataset.scope
    if (revision != expected.revision or scope['product'] != expected.product
            or scope['start_date'] != expected.start_date or scope['end_date'] != expected.end_date
            or counts != (expected.complaint_count, expected.narrative_count)):
        raise ValueError('Prepared dataset differs from the reference snapshot. Review labels before evaluating.')


def source_hash():
    digest = hashlib.sha256()
    paths = list(ROOT.glob('*.py')) + [ROOT/'semantic_model.yaml'] + list((ROOT/'evaluation').glob('*.py'))
    for path in sorted(paths):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def save_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


async def run_live(dataset, cases, path, dataset_path, max_requests=25, max_requests_per_case=8):
    from tool_calling import ComplaintToolAgent
    verify_live_dataset(dataset)
    ragas_types()  # Dependency/version failure must happen before paid requests.
    guard = RequestGuard(max_requests, max_requests_per_case,
                         outer_model=execution_plan(dataset, cases)['models']['chat'])
    report = {'report_version': REPORT_VERSION, 'mode': 'live_application', 'status': 'running',
        'started_at': datetime.now(timezone.utc).isoformat(), 'dataset_id': dataset.dataset_id,
        'dataset_sha256': hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest(),
        'source_sha256': source_hash(), 'dataset_revision': dataset.scope.revision,
        'ragas_version': RAGAS_VERSION, 'normalization_version': 1,
        'package_versions': {name: version(name) for name in ['ragas','openai','chromadb','pydantic','tiktoken']},
        'plan': execution_plan(dataset, cases), 'cases': [], 'summary': summarize([], len(cases)),
        'api_accounting': guard.report()}
    save_report(path, report)
    try:
        for case in cases:
            guard.start_case(case.id)
            # A fresh application request, with no reference calls injected into its prompt.
            def ask(question, **kwargs):
                verify_live_dataset(dataset)
                result = ComplaintToolAgent().ask(question, **kwargs)
                verify_live_dataset(dataset)
                return result
            with guard.installed():
                item = await evaluate_case(case, ask)
            item['api_usage'] = guard.summary(case.id)
            report['cases'].append(item)
            report['summary'] = summarize(report['cases'], len(cases))
            report['api_accounting'] = guard.report()
            save_report(path, report)
            label = ('PASS' if item['passed'] else 'REVIEW' if item.get('free_text_only_mismatch')
                     and not item['execution_error'] and not item['tool_execution_errors'] else 'FAIL')
            print(case.id, label, item['score'], flush=True)
            if guard.stopped_reason or (len(guard.records) >= guard.max_requests and len(report['cases']) < len(cases)):
                report['status'] = 'request_guard_stopped'
                break
        else:
            report['status'] = 'complete'
    except BaseException:
        report['status'] = 'interrupted'
        raise
    finally:
        report['finished_at'] = datetime.now(timezone.utc).isoformat()
        report['api_accounting'] = guard.report()
        save_report(path, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
    parser.add_argument('--case', action='append', dest='ids')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--include-manual-review', action='store_true')
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--approve-api-calls', action='store_true', help='Explicit approval after reviewing cases, calls and estimated cost.')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--max-requests', type=int, default=25, help='Hard total outbound OpenAI HTTP request cap, including retries.')
    parser.add_argument('--max-requests-per-case', type=int, default=8, help='Hard per-case cap; any guard denial stops the run.')
    args = parser.parse_args(argv)
    if args.max_requests < 1 or args.max_requests_per_case < 1:
        parser.error('Request caps must be positive.')
    dataset = load_dataset(args.dataset)
    try:
        cases = select_cases(dataset, args.ids, args.limit, args.include_manual_review)
    except ValueError as exc:
        parser.error(str(exc))
    plan = execution_plan(dataset, cases)
    plan['enforced_request_limits'] = {'total': args.max_requests, 'per_case': args.max_requests_per_case,
        'includes_retries': True, 'dollar_cap': False}
    print(json.dumps(plan, indent=2))
    if args.output and args.output.exists():
        parser.error('Output already exists; choose a new path to preserve comparison history.')
    if not args.live:
        if args.output:
            save_report(args.output, plan)
        return 0
    if not args.approve_api_calls:
        parser.error('Live evaluation requires --approve-api-calls after reviewing the printed plan and obtaining approval.')
    if plan['estimated_usd'] is None:
        parser.error('No verified estimate for these configured models. Review and update pricing before live approval.')
    output = args.output or ROOT/'evaluation/results'/('tool-calling-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '.json')
    report = asyncio.run(run_live(dataset, cases, output, args.dataset, args.max_requests, args.max_requests_per_case))
    print(json.dumps(report['summary'], indent=2))
    return 0 if report['summary']['passed'] == len(cases) else 1


if __name__ == '__main__':
    raise SystemExit(main())

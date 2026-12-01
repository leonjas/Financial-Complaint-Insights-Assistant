"""Two deterministic tool-use checks: plan, approved live run, or offline replay."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import time
from unittest.mock import patch

os.environ['RAGAS_DO_NOT_TRACK'] = 'true'
os.environ['LANGSMITH_TRACING'] = 'false'
os.environ['LANGCHAIN_TRACING_V2'] = 'false'
os.environ['ANONYMIZED_TELEMETRY'] = 'False'

from evaluation.schema import DEFAULT_DATASET, ROOT, argument_errors, canonical_call, load_dataset
from evaluation.request_guard import RequestGuard, RequestGuardStopped, CHAT_PRICES, MINI_MODEL

REPORT_VERSION = 5
METRIC_VERSION = 'tool-selection-structured-arguments-v1'
ASSESSMENT_SCOPE = {
    'assessed': ['tool_selection', 'structured_arguments'],
    'not_assessed': ['free_text_argument_correctness', 'execution_quality',
        'sql_execution_accuracy', 'context_precision', 'answer_correctness', 'faithfulness'],
    'top_k_policy': 'Explicit reference depth is exact; otherwise accept the application schema range.',
}


class SelectionTrace:
    """Observe selections before dispatch, including malformed arguments."""
    def __init__(self):
        self.calls, self.raw_model_answer, self.completions = [], None, 0

    def observe(self, message):
        self.completions += 1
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


def argument_comparison(reference, actual):
    """Compare structured values; schema checks still apply to every argument."""
    expected = canonical_call(reference)['arguments']
    got = canonical_call(actual)['arguments']
    expected.pop('question', None)
    got.pop('question', None)
    if reference['name'] == 'retrieve_complaint_narratives' and 'top_k' not in reference['arguments']:
        expected.pop('top_k', None)
        got.pop('top_k', None)
    fields = sorted(set(expected) | set(got))
    differences = {key: {'expected': expected.get(key), 'actual': got.get(key)}
                   for key in fields if key not in expected or key not in got or expected[key] != got[key]}
    return differences, fields


def compare_plan(plan, calls, strict):
    """Pair calls bijectively; independent repeated tools can change order."""
    comparisons = {(i, j): argument_comparison(ref, got)
                   for i, ref in enumerate(plan) for j, got in enumerate(calls)
                   if ref['name'] == got['name']}
    if strict:
        pairs = {i: i for i in range(len(plan))}
    else:
        # Maximum matching prevents a flexible-depth call from consuming the
        # only match for another call with an explicit depth requirement.
        owners = {}
        def assign(i, seen):
            for j in range(len(calls)):
                if j in seen or (i, j) not in comparisons or comparisons[i, j][0]:
                    continue
                seen.add(j)
                if j not in owners or assign(owners[j], seen):
                    owners[j] = i
                    return True
            return False
        for i in range(len(plan)):
            assign(i, set())
        pairs = {i: j for j, i in owners.items()}
        # Name counts already match. Pair remaining same-tool calls only to
        # explain why a complete structured-argument match was impossible.
        for i, ref in enumerate(plan):
            if i not in pairs:
                pairs[i] = next(j for j, got in enumerate(calls)
                                if j not in pairs.values() and got['name'] == ref['name'])
    failures, checked = [], []
    for i, j in sorted(pairs.items()):
        differences, fields = comparisons[i, j]
        checked.append({'reference_index': i, 'actual_index': j, 'tool': calls[j]['name'], 'fields': fields})
        if differences:
            failures.append({'kind': 'incorrect_structured_arguments', 'actual_index': j,
                             'tool': calls[j]['name'], 'differences': differences})
    return {'failures': failures, 'checked_arguments': checked}


def score_case(case, calls, observed=True):
    """Case-level binary checks; no semantic judge, Ragas score, or answer grade."""
    deferred = [i for i, call in enumerate(calls)
                if isinstance(call.get('arguments'), dict) and 'question' in call['arguments']]
    result = {'free_text_argument_correctness': {
        'status': 'not_assessed' if deferred else 'not_applicable', 'call_indices': deferred}}
    if not observed:
        return {**result, 'tool_selection': {'status': 'unavailable', 'score': None},
                'structured_arguments': {'status': 'unavailable', 'score': None,
                    'reason': 'No model completion was observed.'}}
    schema_errors = []
    for index, call in enumerate(calls):
        errors = ([call['capture_error']] if call.get('capture_error') else
                  argument_errors(call['name'], call.get('arguments')))
        if errors:
            schema_errors.append({'actual_index': index, 'tool': call['name'], 'errors': errors})
    plans = [[c.model_dump() for c in plan] for plan in
             [case.expected_tool_calls] + [a.calls for a in case.accepted_alternatives]]
    names = [c['name'] for c in calls]
    patterns = [[c['name'] for c in plan] for plan in plans]
    matches = [i for i, expected in enumerate(patterns)
               if (names == expected if case.order == 'strict' else Counter(names) == Counter(expected))]
    result['tool_selection'] = {'status': 'pass' if matches else 'fail', 'score': int(bool(matches)),
        'actual_tools': names, 'approved_tool_plans': patterns,
        'matching_reference_plans': matches, 'order': case.order}
    arguments = {'schema_valid': not schema_errors if calls else None, 'schema_errors': schema_errors}
    if not matches:
        arguments.update(status='not_assessed', score=None, reason='No approved tool plan matches; argument comparison is conditional on selection.')
    elif not calls:
        arguments.update(status='not_applicable', score=None, reason='No tool calls have arguments.')
    elif schema_errors:
        arguments.update(status='fail', score=0, coverage='schema_invalid', failures=schema_errors)
    else:
        comparisons = [{**compare_plan(plans[i], calls, case.order == 'strict'), 'matched_reference_plan': i}
                       for i in matches]
        best = min(comparisons, key=lambda c: len(c['failures']))
        arguments.update(best, status='fail' if best['failures'] else 'pass', score=int(not best['failures']),
                         coverage='schema_and_values' if any(c['fields'] for c in best['checked_arguments']) else 'schema_only')
    result['structured_arguments'] = arguments
    return result


def evaluate_case(case, ask):
    trace = SelectionTrace()
    started = time.monotonic()
    response, error = {}, None
    try:
        response = ask(case.question, on_tool_selection=trace.observe)
    except (Exception, RequestGuardStopped) as exc:
        error = {'exception_type': type(exc).__name__}  # Do not log credentials from exception text.
    return {'id': case.id, 'question': case.question, 'category': case.category,
        'selection_observed': bool(trace.completions), **score_case(case, trace.calls, bool(trace.completions)),
        'trace': {'actual_tool_calls': trace.calls, 'executed_tool_calls': response.get('tool_calls', []),
            'execution_error': error, 'raw_model_answer': response.get('raw_model_answer', trace.raw_model_answer),
            'citation_repair': response.get('citation_repair'),
            'final_answer': response.get('final_answer'), 'usage': response.get('usage'),
            'answer_validation_errors': response.get('validation_errors', []),
            'elapsed_seconds': round(time.monotonic() - started, 3)}}


def summarize(results, planned):
    summary = {'planned': planned, 'attempted': len(results), 'not_run': planned - len(results)}
    for key in ('tool_selection', 'structured_arguments'):
        counts = Counter(r[key]['status'] for r in results)
        evaluated = counts['pass'] + counts['fail']
        summary[key] = {status: counts[status] for status in
            ('pass', 'fail', 'unavailable', 'not_assessed', 'not_applicable')}
        summary[key].update(evaluated=evaluated, accuracy=counts['pass']/evaluated if evaluated else None)
    summary['structured_arguments']['coverage'] = dict(Counter(
        r['structured_arguments'].get('coverage', 'excluded') for r in results))
    summary['free_text_argument_correctness'] = 'not_assessed'
    return summary


def select_cases(dataset, ids=None, limit=None):
    known = {case.id for case in dataset.cases}
    if ids and (set(ids) - known or len(set(ids)) != len(ids)):
        raise ValueError('Case selection contains unknown or duplicate IDs.')
    if limit is not None and limit < 1:
        raise ValueError('Limit must be positive.')
    cases = [c for c in dataset.cases if not ids or c.id in ids]
    if ids and any(c.review_status != 'ready' for c in cases):
        raise ValueError('Conditional/manual cases must have their reference policies resolved before selection.')
    ready = [c for c in cases if c.review_status == 'ready']
    return ready[:limit] if limit else ready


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
    chat = os.getenv('OPENAI_TOOL_MODEL', MINI_MODEL)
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
        'data_sent_on_live_run': 'Questions, tool schemas, SQL/schema context, tool results, and retrieved complaint evidence go to configured OpenAI APIs. Tool-selection and structured-argument scoring are local.'}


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
    paths = list(ROOT.glob('*.py')) + [ROOT/'semantic_model.yaml', ROOT/'requirements-evaluation.txt']
    paths += list((ROOT/'evaluation').rglob('*.py'))
    for path in sorted(paths):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def report_metadata(dataset, dataset_path):
    return {'report_version': REPORT_VERSION, 'metric_version': METRIC_VERSION,
        'assessment_scope': ASSESSMENT_SCOPE, 'dataset_id': dataset.dataset_id,
        'dataset_sha256': hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest(),
        'dataset_revision': dataset.scope.revision, 'evaluator_source_sha256': source_hash(),
        'package_versions': {name: version(name) for name in ['jsonschema', 'openai', 'chromadb', 'pydantic', 'tiktoken']}}


def save_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def replay_reports(dataset, cases, paths, dataset_path):
    """Read saved traces only; retain evidence for future metrics without scoring it."""
    metadata = report_metadata(dataset, dataset_path)
    selected = {c.id: c for c in cases}
    known = {c.id: c for c in dataset.cases}
    saved, sources = {}, []
    for path in paths:
        path = Path(path).resolve()
        content = path.read_bytes()
        report = json.loads(content)
        if report.get('mode') not in {'live_application', 'offline_replay'} or report.get('dataset_sha256') != metadata['dataset_sha256']:
            raise ValueError('Replay requires saved traces with the exact current reference dataset hash.')
        sources.append({'path': str(path), 'sha256': hashlib.sha256(content).hexdigest(),
            'application_source_sha256': report.get('source_sha256'), 'plan': report.get('plan'),
            'original_sources': report.get('sources', [])})
        for item in report['cases']:
            case_id = item['id']
            if case_id not in known or item.get('question') != known[case_id].question:
                raise ValueError('Saved case ID/question differs from the reference dataset.')
            if case_id not in selected:
                continue
            if case_id in saved:
                raise ValueError('Duplicate saved case; select exactly one run per case.')
            # Legacy live reports stored trace fields at the top level.
            trace = item.get('trace', item)
            calls = trace.get('actual_tool_calls')
            if not isinstance(calls, list) or any(not isinstance(c, dict) or not isinstance(c.get('name'), str)
                    or ('arguments' not in c and not c.get('capture_error')) for c in calls):
                raise ValueError('Saved report lacks a valid selection trace.')
            saved[case_id] = (item, trace, str(path))
    if set(saved) != set(selected):
        raise ValueError('Missing saved cases: ' + ', '.join(sorted(set(selected) - set(saved))))

    def no_http(*args, **kwargs):
        raise RuntimeError('Network requests are disabled during offline replay.')

    results = []
    with patch('httpx.Client.send', no_http), patch('httpx.AsyncClient.send', no_http), \
            patch('requests.sessions.Session.request', no_http):
        for case in cases:
            old, trace, path = saved[case.id]
            observed = old.get('selection_observed', bool(trace['actual_tool_calls']) or
                               trace.get('raw_model_answer') is not None)
            # Keep evidence, raw/final answers, diagnostics and original usage;
            # none of these fields are inputs to the two scores.
            fields = ('actual_tool_calls', 'executed_tool_calls', 'raw_model_answer', 'citation_repair', 'final_answer',
                      'execution_error', 'tool_execution_errors', 'answer_validation_errors',
                      'usage', 'elapsed_seconds', 'api_usage')
            retained = {key: trace[key] for key in fields if key in trace}
            legacy = old.get('historical_scores', {key: old[key] for key in ('ragas_score', 'score', 'passed') if key in old})
            results.append({'id': case.id, 'question': case.question, 'category': case.category,
                'source_report': path, 'selection_observed': observed,
                **score_case(case, trace['actual_tool_calls'], observed), 'trace': retained,
                'historical_scores': legacy})
    return {**metadata, 'mode': 'offline_replay', 'status': 'complete',
        'created_at': datetime.now(timezone.utc).isoformat(), 'sources': sources,
        'new_api_requests': 0, 'new_api_cost_usd': 0,
        'cases': results, 'summary': summarize(results, len(cases))}


def run_live(dataset, cases, path, dataset_path, max_requests=25, max_requests_per_case=8):
    from tool_calling import ComplaintToolAgent
    verify_live_dataset(dataset)
    guard = RequestGuard(max_requests, max_requests_per_case,
                         outer_model=execution_plan(dataset, cases)['models']['chat'])
    report = {**report_metadata(dataset, dataset_path), 'mode': 'live_application', 'status': 'running',
        'started_at': datetime.now(timezone.utc).isoformat(), 'source_sha256': source_hash(),
        'plan': execution_plan(dataset, cases), 'cases': [], 'summary': summarize([], len(cases)),
        'api_accounting': guard.report()}
    save_report(path, report)
    try:
        for case in cases:
            guard.start_case(case.id)
            def ask(question, **kwargs):
                verify_live_dataset(dataset)
                result = ComplaintToolAgent().ask(question, **kwargs)
                verify_live_dataset(dataset)
                return result
            with guard.installed():
                item = evaluate_case(case, ask)
            item['trace']['api_usage'] = guard.summary(case.id)
            report['cases'].append(item)
            report['summary'] = summarize(report['cases'], len(cases))
            report['api_accounting'] = guard.report()
            save_report(path, report)
            print(case.id, 'selection=' + item['tool_selection']['status'],
                  'arguments=' + item['structured_arguments']['status'], flush=True)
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
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--replay', type=Path, action='append', help='Offline rescore of saved traces; repeat for multiple runs.')
    parser.add_argument('--approve-api-calls', action='store_true', help='Explicit approval after reviewing cases, transmitted data, and request limits.')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--max-requests', type=int, default=25, help='Hard total HTTP request cap, including retries.')
    parser.add_argument('--max-requests-per-case', type=int, default=8, help='Hard per-case cap; any guard denial stops the run.')
    args = parser.parse_args(argv)
    if args.replay and (args.live or args.approve_api_calls):
        parser.error('Replay cannot be combined with live approval.')
    if args.replay and not args.output:
        parser.error('Replay requires a new --output path.')
    if args.output and args.output.exists():
        parser.error('Output already exists; choose a new path or explicitly remove an obsolete generated result.')
    if args.max_requests < 1 or args.max_requests_per_case < 1:
        parser.error('Request caps must be positive.')
    try:
        dataset = load_dataset(args.dataset)
        cases = select_cases(dataset, args.ids, args.limit)
        if args.replay:
            report = replay_reports(dataset, cases, args.replay, args.dataset)
            save_report(args.output, report)
            print(json.dumps(report['summary'], indent=2))
            return 0
    except ValueError as exc:
        parser.error(str(exc))
    plan = execution_plan(dataset, cases)
    plan['assessment_scope'] = ASSESSMENT_SCOPE
    plan['metric_version'] = METRIC_VERSION
    plan['enforced_request_limits'] = {'total': args.max_requests, 'per_case': args.max_requests_per_case,
        'includes_retries': True, 'dollar_cap': False}
    print(json.dumps(plan, indent=2))
    if not args.live:
        if args.output:
            save_report(args.output, plan)
        return 0
    if not args.approve_api_calls:
        parser.error('Live evaluation requires --approve-api-calls after reviewing the plan and obtaining approval.')
    if plan['estimated_usd'] is None:
        parser.error('No verified estimate for these configured models. Review pricing before live approval.')
    output = args.output or ROOT/'evaluation/results'/('tool-calling-' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '.json')
    report = run_live(dataset, cases, output, args.dataset, args.max_requests, args.max_requests_per_case)
    print(json.dumps(report['summary'], indent=2))
    # Exit status describes completion; metric outcomes are separate.
    return 0 if report['status'] == 'complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())

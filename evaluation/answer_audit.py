"""Original 22-case diagnostic: offline preparation, guarded capture, and evidence review.

Uses the existing production pipeline and evaluation scorers. Never runs Ragas.
"""
import argparse
import copy
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
from unittest.mock import patch

from evaluation.answer_quality import DEFAULT_REFERENCES, freeze_current, prepare, prepare_current, read, sha256
from evaluation.request_guard import EndToEndRequestGuard, MINI_MODEL, RequestGuardStopped
from evaluation.schema import ROOT, load_dataset
from evaluation.sql_execution.oracle import file_hash
from evaluation.tool_calling.run import SelectionTrace, score_case, select_cases, verify_live_dataset

REUSE_IDS = ('cancelled_subscription', 'july_count_and_examples')
DIMENSIONS = ('tool_selection', 'structured_arguments', 'free_text_arguments', 'sql_result',
              'sql_conditions', 'rendering', 'retrieval_relevance', 'evidence_delivery',
              'answer_relevance', 'factual_support', 'unsupported_inferences', 'chronology',
              'citation_support', 'categorization', 'completeness', 'reference_judge_limitation')
STATES = {'pass', 'fail', 'uncertain', 'unassessed', 'not_applicable'}


def now():
    return datetime.now(timezone.utc).isoformat()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def checkpoint(path, value):
    temporary = Path(str(path) + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    temporary.replace(path)


def check_hashes(hashes):
    for path, expected in hashes.items():
        if not Path(path).is_file() or file_hash(path) != expected:
            raise ValueError('Frozen input/configuration changed: ' + str(path))


def configuration():
    # Only inspect settings; no API or database call.
    from reranking import CohereReranker
    from rag import MAX_EVIDENCE_ITEMS, RERANK_CANDIDATE_K
    reranker = CohereReranker()
    actual = dict(outer_model=os.getenv('OPENAI_TOOL_MODEL', MINI_MODEL),
        sql_model=os.getenv('OPENAI_SQL_MODEL', os.getenv('OPENAI_CHAT_MODEL', 'gpt-4o-mini')),
        embedding_model=os.getenv('OPENAI_EMBEDDING_MODEL', 'text-embedding-3-small'),
        reranker_model='rerank-v5.0-pro', reranking_enabled=reranker.enabled,
        threshold=reranker.min_score, selector='undeployed', candidate_k=RERANK_CANDIDATE_K,
        per_retrieval_evidence_cap=MAX_EVIDENCE_ITEMS, default_top_k=int(os.getenv('RAG_TOP_K', '5')),
        evidence_budget=int(os.getenv('RAG_EVIDENCE_TOKEN_BUDGET', '6000')),
        temperature=.1, reasoning_effort='none')
    expected = dict(outer_model=MINI_MODEL, sql_model='gpt-4o-mini', embedding_model='text-embedding-3-small',
        reranker_model='rerank-v5.0-pro', reranking_enabled=True, threshold=None, selector='undeployed',
        candidate_k=10, per_retrieval_evidence_cap=5, default_top_k=5, evidence_budget=6000,
        temperature=.1, reasoning_effort='none')
    if actual != expected:
        raise ValueError('Production configuration differs from the approved design; do not change it automatically.')
    return actual, bool(reranker.available and os.getenv('OPENAI_API_KEY'))


def preflight(dataset_path, references_path, reuse_path, oracle_path):
    dataset = load_dataset(dataset_path)
    cases = select_cases(dataset)
    if len(cases) != 22:
        raise ValueError('Expected exactly the original 22 ready benchmark cases.')
    reused = prepare(reuse_path, dataset_path, references_path, list(REUSE_IDS))
    cfg, credentials = configuration()
    if any(c['model_settings'] != cfg for c in reused):
        raise ValueError('Reuse traces do not match the current configuration.')
    old_plan = json.loads(read(reuse_path)['source_plan']['text'])
    # Evaluator files may evolve; production, data, and configuration must match the saved run.
    production = {p: h for p, h in old_plan['protected_sha256'].items()
                  if '/evaluation/' not in p}
    check_hashes(production)
    oracle = read(oracle_path)
    expected_sql_ids = {c.id for c in cases if c.category in ('sql_only', 'combined')}
    if (oracle['dataset_sha256'] != sha256(dataset_path)
            or {c['id'] for c in oracle['cases']} != expected_sql_ids):
        raise ValueError('SQL oracle does not cover exactly the 13 applicable cases.')
    new_cases = [dict(id=c.id, question=c.question, category=c.category) for c in cases if c.id not in REUSE_IDS]
    evaluator_paths = [*Path(__file__).parent.glob('**/*.py'), Path(dataset_path), Path(references_path),
                       Path(reuse_path), Path(oracle_path)]
    frozen = {**production, **{str(p.resolve()): file_hash(p) for p in evaluator_paths}}
    return dict(format='answer-audit-plan-v1', status='ready_for_separate_live_authorization', prepared_at=now(),
        dataset_path=str(Path(dataset_path).resolve()), references_path=str(Path(references_path).resolve()),
        reuse_path=str(Path(reuse_path).resolve()), oracle_path=str(Path(oracle_path).resolve()),
        production_dataset_revision_from_last_verified_trace=dataset.scope.revision,
        benchmark_ids=[c.id for c in cases], reused_ids=list(REUSE_IDS), cases=new_cases,
        configuration=cfg, protected_sha256=frozen, credentials_present=credentials,
        runtime_database_and_provider_access_checked=False,
        limits=dict(total_http_attempts=100, per_case_http_attempts=7, identical_request_attempts=2,
                    citation_repairs_per_case=1, new_case_runs=20),
        estimated_normal_http_requests=[59, 74], estimated_normal_usd=[.20, .40],
        retry_repair_planning_allowance_usd=[.60, .80], cost_is_hard_cap=False,
        estimated_tokens=dict(mini_input=[200000,350000], mini_output=[6000,12000],
            sql_input=[30000,60000], sql_output=[600,2000], embeddings=[500,1500], cohere_input=[40000,80000]),
        data_transmission='OpenAI: questions, prompts, tool schemas, SQL/schema context and delivered narratives. Cohere: rewritten retrieval questions, up to ten filtered candidate narratives and configured metadata per retrieval.',
        scoring='Existing tool scorer + independent SQL expectations + manual claim/evidence review. No Ragas.',
        paid_api_calls=0, new_answers=0)


def capture_live(plan_path, output, approved=False):
    if not approved:
        raise ValueError('Separate live authorization is required before using --approved-live.')
    plan, output = read(plan_path), Path(output)
    check_hashes(plan['protected_sha256'])
    current, credentials = configuration()
    if current != plan['configuration'] or not credentials:
        raise ValueError('Configuration or required local credentials unavailable.')
    if output.exists():
        raise FileExistsError(output)
    dataset = load_dataset(plan['dataset_path'])
    expected = [c.id for c in select_cases(dataset) if c.id not in REUSE_IDS]
    if [c['id'] for c in plan['cases']] != expected or plan['limits'] != dict(
            total_http_attempts=100, per_case_http_attempts=7, identical_request_attempts=2,
            citation_repairs_per_case=1, new_case_runs=20):
        raise ValueError('Plan cases or request limits changed.')
    from dataset import dataset_version
    from rag import ComplaintRAG
    from reranking import CohereReranker
    from tool_calling import ComplaintToolAgent
    from llm import cited_complaint_ids
    verify_live_dataset(dataset)
    # A byte-identical runtime copy avoids modifying the frozen Chroma files.
    runtime = output.with_suffix('.chroma-runtime')
    if runtime.exists():
        raise FileExistsError('Existing run snapshot: inspect it instead of automatically rerunning.')
    shutil.copytree(ROOT/'data/processed/chroma_db', runtime)
    guard = EndToEndRequestGuard(expected)
    report = dict(status='running', started_at=now(), plan_sha256=sha256(plan_path),
                  source_plan=str(Path(plan_path).resolve()), configuration=current, cases=[])
    write_new(output, report)
    original_search, original_parse, original_rank = (ComplaintRAG._search_filtered,
        ComplaintRAG._parse_query_result, CohereReranker.rank)
    active = None

    def search(self, question, top_k, filters):
        nonlocal active
        active = dict(query=question, requested_top_k=top_k, filters=copy.deepcopy(filters))
        report['cases'][-1]['retrievals'].append(active)
        rows, warnings = original_search(self, question, top_k, filters)
        active.update(selected_ids=[r.complaint_id for r in rows], warnings=copy.deepcopy(warnings))
        return rows, warnings

    def parse(self, result):
        rows, warnings = original_parse(self, result)
        if active is not None:
            active['chroma_candidates'] = [asdict(r) for r in rows]
        return rows, warnings

    def rank(self, question, candidates, limit):
        if active is not None:
            active['cohere_candidates'] = [asdict(r) for r in candidates]
        rows, detail = original_rank(self, question, candidates, limit)
        if active is not None:
            active['ranking'] = copy.deepcopy(detail)
        return rows, detail

    try:
        with patch.dict(os.environ, {'CHROMA_DB_PATH': str(runtime)}), guard.installed(), \
                patch.object(ComplaintRAG, '_search_filtered', search), \
                patch.object(ComplaintRAG, '_parse_query_result', parse), patch.object(CohereReranker, 'rank', rank):
            for case in plan['cases']:
                if dataset_version() != dataset.scope.revision:
                    raise ValueError('Dataset revision changed during run.')
                guard.start_case(case['id'])
                item = dict(**case, started_at=now(), retrievals=[], model_selections=[])
                report['cases'].append(item)
                start = time.monotonic()
                try:
                    agent = ComplaintToolAgent()
                    if agent.model != MINI_MODEL or agent.text_sql.model != 'gpt-4o-mini':
                        raise ValueError('Unexpected application models.')
                    item['result'] = agent.ask(case['question'], on_tool_selection=lambda m: item['model_selections'].append(m.model_dump()))
                    item['final_cited_ids'] = sorted(cited_complaint_ids(item['result']['final_answer']))
                    item['rerank_fallback_observed'] = any(w.get('type') == 'rerank_fallback'
                        for r in item['retrievals'] for w in r.get('warnings', []))
                    if item['rerank_fallback_observed']:
                        guard.stop('Cohere fallback observed; preserve partial run and stop.')
                except (Exception, RequestGuardStopped) as exc:
                    item['execution_error'] = dict(exception_type=type(exc).__name__)
                    raise
                finally:
                    item['elapsed_seconds'] = round(time.monotonic()-start, 3)
                    item['api_usage'] = guard.summary(case['id'])
                    report['api_accounting'] = guard.report()
                    checkpoint(output, report)
        report['status'] = 'complete'
    except (Exception, RequestGuardStopped) as exc:
        report.update(status='stopped', error_type=type(exc).__name__)
    finally:
        report.update(finished_at=now(), api_accounting=guard.report())
        try:
            check_hashes(plan['protected_sha256'])
            report['protected_sources_unchanged'] = True
        except ValueError:
            report.update(protected_sources_unchanged=False, status='stopped')
        checkpoint(output, report)
    return report


def sql_comparison(case, oracle):
    """Result equivalence only. SQL semantics and rendering are separate review dimensions."""
    calls = [(index, c) for index, c in enumerate(case['executed_tool_calls'])
             if c['tool_name'] != 'retrieve_complaint_narratives']
    assessment = dict(status='unassessed', expected_rows=oracle['expected_rows'],
                      evidence=[], note='Result equality does not prove query conditions or correct rendering.')
    if len(calls) != 1:
        return {**assessment, 'reason': 'Multiple/no SQL calls require explicit result-to-question mapping.'}
    call_index, call = calls[0]
    result, actual = call['result'], None
    if result.get('error') or result.get('status', 'ok') != 'ok':
        return {**assessment, 'status': 'fail', 'actual': result, 'severity': 'high',
                'likely_stage': 'sql_execution', 'assessed_by': 'recorded_tool_error',
                'evidence': ['The recorded SQL tool result contains an execution error.']}
    rows = result.get('rows', [])
    cid = case['id']
    if cid == 'monthly_growth':
        values = [r[k] for r in rows for k in ('percentage_change', 'growth_pct') if r.get(k) is not None]
        if len(values) == 1:
            actual = [[values[0]]]
    elif cid in ('all_months', 'year_trend_and_examples'):
        if rows and all('complaint_count' in r and ('bucket' in r or 'month' in r) for r in rows):
            actual = [[str(r.get('bucket', r.get('month')))[:7]+'-01', r['complaint_count']] for r in rows]
    elif cid == 'company_ranking':
        if rows and all('company' in r and 'complaint_count' in r for r in rows):
            actual = [[r['company'], r['complaint_count']] for r in rows]
    elif 'count' in result:
        actual = [[result['count']]]
    elif 'total_count' in result:
        actual = [[result['total_count']]]
    elif len(rows) == 1 and len(rows[0]) == 1:
        actual = [list(rows[0].values())]
    if actual is None:
        return {**assessment, 'reason': 'Unrecognized result layout; review without guessing columns.'}
    expected = oracle['expected_rows']
    tolerance = oracle['absolute_tolerance']
    def equal(a, b):
        if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)):
            return abs(a-b) <= tolerance
        return a == b
    matches = len(actual) == len(expected) and all(len(a) == len(b) and all(equal(x,y) for x,y in zip(a,b)) for a,b in zip(actual,expected))
    return {**assessment, 'status': 'pass' if matches else 'fail', 'actual_rows': actual,
            'evidence': [f'executed_tool_calls[{call_index}].result compared with independent SQL oracle'],
            'assessed_by': 'deterministic_result_comparison', 'severity': 'high' if not matches else None,
            'likely_stage': 'sql_execution' if not matches else None}


def review_template(plan_path, result_path=None):
    plan = read(plan_path)
    check_hashes(plan['protected_sha256'])
    dataset = load_dataset(plan['dataset_path'])
    definitions = {c.id:c for c in select_cases(dataset)}
    reused = prepare(plan['reuse_path'], plan['dataset_path'], plan['references_path'], list(REUSE_IDS))
    inputs = {c['id']:c for c in reused}
    if result_path:
        capture = read(result_path)
        if capture['plan_sha256'] != sha256(plan_path) or capture['configuration'] != plan['configuration']:
            raise ValueError('Run does not match the frozen plan.')
        if not set(c['id'] for c in capture['cases']) <= {c['id'] for c in plan['cases']}:
            raise ValueError('Unexpected, supplementary, or reused case in new-run results.')
        inputs.update({c['id']:c for c in prepare_current(capture, read(plan['dataset_path']), read(plan['references_path']))})
    oracles = {c['id']:c for c in read(plan['oracle_path'])['cases']}
    output = []
    for cid, definition in definitions.items():
        saved = inputs.get(cid)
        checks = {d:dict(status='unassessed', severity=None, evidence=[], likely_stage=None, assessed_by=None) for d in DIMENSIONS}
        sql = definition.category in ('sql_only', 'combined')
        rag = definition.category in ('rag_only', 'combined')
        for d in ('sql_result', 'sql_conditions') if not sql else ():
            checks[d]['status'] = 'not_applicable'
        for d in ('retrieval_relevance', 'evidence_delivery', 'citation_support', 'chronology', 'categorization') if not rag else ():
            checks[d]['status'] = 'not_applicable'
        if saved:
            trace = SelectionTrace()
            for message in saved['capture']['model_selections']:
                tools = [SimpleNamespace(id=t['id'], function=SimpleNamespace(**{k:t['function'][k] for k in ('name','arguments')})) for t in message.get('tool_calls', []) or []]
                trace.observe(SimpleNamespace(tool_calls=tools, content=message.get('content')))
            scores = score_case(definition, trace.calls, bool(trace.completions))
            for key in ('tool_selection', 'structured_arguments'):
                score = scores[key]
                status = score['status'] if score['status'] in STATES else 'unassessed'
                checks[key].update(status=status, evidence=[score], assessed_by='existing_tool_calling_scorer',
                    severity='medium' if status == 'fail' else None, likely_stage='tool_calling' if status == 'fail' else None)
            if not scores['free_text_argument_correctness']['call_indices']:
                checks['free_text_arguments']['status'] = 'not_applicable'
            if sql:
                checks['sql_result'].update(sql_comparison(saved, oracles[cid]))
        output.append(dict(id=cid, question=definition.question, category=definition.category,
            capture_status='reused_current' if cid in REUSE_IDS else 'new_capture' if saved else 'not_run',
            input=saved, sql_oracle=oracles.get(cid), checks=checks, claims=[],
            review_notes='Review actual delivered evidence, not candidate membership alone. Broad references are illustrative. Mark absent current evidence unassessed; historical errors are not current defects.'))
    return dict(format='answer-audit-review-v1', cohort='original_22_development_regression',
                plan_sha256=sha256(plan_path), benchmark_ids=plan['benchmark_ids'], cases=output, paid_judges=0)


def summarize_review(review):
    cases = review['cases']
    if len({c['id'] for c in cases}) != len(cases):
        raise ValueError('Duplicate reviewed cases.')
    if review['cohort'] == 'original_22_development_regression':
        original_ids = {c.id for c in select_cases(load_dataset())}
        if len(cases) != 22 or {c['id'] for c in cases} != original_ids or set(review['benchmark_ids']) != original_ids:
            raise ValueError('The diagnostic denominator must contain exactly the original 22 ready IDs.')
    result = {}
    for dimension in DIMENSIONS:
        groups = {s:[] for s in STATES}
        details = []
        for case in cases:
            check = case['checks'][dimension]
            status = check['status']
            if status not in STATES:
                raise ValueError('Unknown review status.')
            if status in ('pass','fail') and (not check.get('assessed_by') or not check.get('evidence')):
                raise ValueError('Assessed verdicts require reviewer/method and evidence.')
            if status == 'fail':
                if check.get('severity') not in ('low','medium','high') or not check.get('likely_stage'):
                    raise ValueError('Failures require severity and likely stage.')
                details.append(dict(id=case['id'], **check))
            groups[status].append(case['id'])
        denominator = len(groups['pass']) + len(groups['fail'])
        result[dimension] = dict(affected_unique_cases=len(groups['fail']), assessed_unique_cases=denominator,
            fraction=f"{len(groups['fail'])}/{denominator}", rate=len(groups['fail'])/denominator if denominator else None,
            uncertain_ids=groups['uncertain'], unassessed_ids=groups['unassessed'],
            not_applicable_ids=groups['not_applicable'], failures=details)
    return dict(cohort=review['cohort'], total_cases=len(cases), patterns=result,
                note='No unassessed or uncertain case is a pass. Citation ID validity is not semantic support. This is a diagnostic report, not a new Ragas metric.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze','preflight','live','review','summarize'))
    parser.add_argument('--dataset', type=Path, default=ROOT/'evaluation/dataset.json')
    parser.add_argument('--references', type=Path, default=DEFAULT_REFERENCES)
    parser.add_argument('--oracle', type=Path, default=ROOT/'evaluation/sql_execution/expected_results.json')
    parser.add_argument('--reuse', type=Path)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--results', type=Path)
    parser.add_argument('--capture-plan', type=Path)
    parser.add_argument('--review', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--approved-live', action='store_true')
    args = parser.parse_args()
    from dotenv import load_dotenv
    load_dotenv(ROOT/'.env')
    if args.action == 'freeze':
        if not args.results or not args.capture_plan: parser.error('--results and --capture-plan required')
        freeze_current(args.results, args.capture_plan, args.dataset, args.references, list(REUSE_IDS), args.output)
        print('Frozen exactly the two approved current-version reuse cases; no API calls.')
        return
    if args.action == 'preflight':
        if not args.reuse: parser.error('--reuse required')
        value = preflight(args.dataset, args.references, args.reuse, args.oracle)
    elif args.action == 'live':
        if not args.plan: parser.error('--plan required')
        value = capture_live(args.plan, args.output, args.approved_live)
        print(json.dumps(dict(status=value['status'], usage=value.get('api_accounting', {}).get('summary')), indent=2))
        if value['status'] != 'complete': raise SystemExit(1)
        return
    elif args.action == 'review':
        if not args.plan: parser.error('--plan required')
        value = review_template(args.plan, args.results)
    else:
        if not args.review: parser.error('--review required')
        value = summarize_review(read(args.review))
    write_new(args.output, value)
    print(json.dumps(dict(action=args.action, output=str(args.output), paid_api_calls=0), indent=2))


if __name__ == '__main__':
    main()

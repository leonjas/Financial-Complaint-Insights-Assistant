"""Shared preparation/runner for two standard Ragas answer metrics; offline by default."""
import argparse
import asyncio
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import time
from unittest.mock import patch

os.environ['RAGAS_DO_NOT_TRACK'] = 'true'
from evaluation.request_guard import CHAT_PRICES, MINI_MODEL, RequestGuard, RequestGuardStopped

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCES = ROOT / 'evaluation/response_quality/answer_correctness/references.json'
BUNDLE_FORMAT = 'answer-quality-current-trace-v1'
EVALUATION_SPLITS = ('development_regression', 'reserved_evaluation')
JUDGE_SETTINGS = dict(temperature=0.1, reasoning_effort='none', max_completion_tokens=4096)
EMBEDDING_MODEL = 'text-embedding-3-small'
METRIC_VERSION = 'ragas-0.4.3-answer-quality-v1'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def _index(records):
    indexed = {c['id']: c for c in records}
    if len(indexed) != len(records):
        raise ValueError('Duplicate case IDs.')
    return indexed


def _select(definitions, default_ids, case_ids, split):
    if split is not None and split not in EVALUATION_SPLITS:
        raise ValueError('Invalid evaluation split: ' + str(split))
    for definition in definitions.values():
        if definition.get('split', 'development_regression') not in EVALUATION_SPLITS:
            raise ValueError('Invalid evaluation split in case record.')
    selected = list(default_ids if case_ids is None else case_ids)
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= definitions.keys():
        raise ValueError('Select unique, known case IDs from the saved evaluation records.')
    if split is not None:
        matching = [cid for cid in selected
                    if definitions[cid].get('split', 'development_regression') == split]
        if case_ids is not None and matching != selected:
            raise ValueError('Selected case does not belong to the requested split.')
        selected = matching
    if not selected:
        raise ValueError('No cases in the requested evaluation split.')
    return selected


def _evidence_rows(calls, cid):
    rows = []
    for call in calls:
        result = call['result']
        if not isinstance(result, dict):
            raise ValueError('Invalid recorded tool result: ' + cid)
        if call['tool_name'] != 'retrieve_complaint_narratives':
            continue
        if 'rows' not in result and not result.get('error'):
            raise ValueError('Missing delivered evidence: ' + cid)
        for row in result.get('rows', []):
            text = row.get('excerpt')
            start, end, size = (row.get(k) for k in ('excerpt_start', 'excerpt_end', 'original_char_count'))
            if (not isinstance(text, str) or not text.strip() or not row.get('complaint_id')
                    or row.get('evidence_status') not in ('complete_narrative', 'truncated_prefix')
                    or any(type(n) is not int for n in (start, end, size))
                    or start != 0 or end != len(text) or size < end
                    or (row['evidence_status'] == 'complete_narrative' and end != size)
                    or (row['evidence_status'] == 'truncated_prefix' and end >= size)):
                raise ValueError('Missing/invalid post-budget evidence: ' + cid)
            rows.append(row)
    return rows


def _prepare_legacy(trace_path, dataset_path, references_path, case_ids=None, split=None):
    """Reuse saved answers/tool results only; never reretrieve or generate answers."""
    trace, dataset, references = read(trace_path), read(dataset_path), read(references_path)
    if trace['dataset_sha256'] != sha256(dataset_path) or trace['dataset_revision'] != dataset['scope']['revision']:
        raise ValueError('Trace does not match the frozen dataset.')
    if references['dataset_sha256'] != sha256(dataset_path):
        raise ValueError('References do not match the frozen dataset.')
    cases, definitions, refs = map(_index, (trace['cases'], dataset['cases'], references['cases']))
    registry = {cid: dict(c, split=refs.get(cid, {}).get('split', c.get('split', 'development_regression')))
                for cid, c in definitions.items() if cid in cases}
    selected = _select(registry, refs, case_ids, split)
    sources = {}
    for source in trace['sources']:
        path = Path(source['path'])
        if not path.is_absolute():
            path = Path(trace_path).parent / path
        if not path.exists() or sha256(path) != source['sha256']:
            raise ValueError('Original execution report missing or changed: ' + str(path))
        sources[source['path']] = _index(read(path)['cases'])
    output = []
    for cid in selected:
        case, definition, ref = cases[cid], definitions[cid], refs.get(cid, {})
        question = definition['question']
        if (definition['review_status'] != 'ready' or case['question'] != question
                or (ref and ref['question'] != question)):
            raise ValueError('Question mismatch or unapproved test case: ' + cid)
        saved = case['trace']
        original = sources[case['source_report']][cid]
        for key in ('executed_tool_calls', 'raw_model_answer', 'final_answer', 'execution_error', 'answer_validation_errors'):
            if saved.get(key) != original.get(key):
                raise ValueError('Edited execution field: ' + cid + '/' + key)
        contexts = []
        source_ids = [r['complaint_id'] for r in _evidence_rows(saved['executed_tool_calls'], cid)]
        for call in saved['executed_tool_calls']:
            result = call['result']
            if not isinstance(result, dict):
                raise ValueError('Invalid recorded tool result.')
            # Exact same serialization as the application's tool-message content.
            # Includes successful SQL results AND tool error/no-evidence boundaries.
            contexts.append(json.dumps(result, ensure_ascii=False))
        output.append(dict(id=cid, split=registry[cid]['split'], user_input=question, response=saved.get('final_answer'),
            raw_model_answer=saved.get('raw_model_answer'), retrieved_contexts=contexts,
            source_ids=source_ids, reference=ref, source_report=case['source_report'],
            evidence_boundary='logged_post_budget_tool_results; not an HTTP request capture',
            execution_error=saved.get('execution_error'),
            answer_validation_errors=saved.get('answer_validation_errors', [])))
    return output


def prepare_current(capture, dataset, references, case_ids=None):
    """Adapt HTTP captures, checking the evidence actually sent, not retrieved candidates."""
    from llm import cited_complaint_ids, serialize_tool_result
    definitions, refs = _index(dataset['cases']), _index(references['cases'])
    records = _index(capture['cases'])
    eligible = {cid: definitions[cid] for cid in records
                if cid in definitions and definitions[cid]['review_status'] == 'ready'}
    selected = _select(eligible, eligible, case_ids, None)
    output = []
    for cid in selected:
        case, definition, ref = records[cid], definitions[cid], refs.get(cid, {})
        question = definition['question']
        if case['question'] != question or (ref and ref['question'] != question):
            raise ValueError('Question mismatch: ' + cid)
        result = case.get('result', {})
        if result and result.get('question') != question:
            raise ValueError('Result question mismatch: ' + cid)
        requests = [r for r in capture['api_accounting']['requests'] if r['case_id'] == cid]
        chats = [r for r in requests if r['kind'] == 'chat' and r['http_status'] == 200
                 and r['model'] == capture['configuration']['outer_model']]
        responses = [(r, json.loads(r['response_text'])['choices'][0]['message']) for r in chats]
        raw = result.get('raw_model_answer')
        matching = [(r, m) for r, m in responses if (m.get('content') or '') == raw]
        contexts, final_request, evidence = [], None, []
        if result:
            if not matching:
                raise ValueError('Raw answer has no matching HTTP response: ' + cid)
            final_request = matching[0][0]['request_body']
            messages = final_request['messages']
            if [m['content'] for m in messages if m['role'] == 'user'] != [question]:
                raise ValueError('HTTP question mismatch: ' + cid)
            cfg = capture['configuration']
            if (final_request.get('model') != cfg['outer_model']
                    or any(final_request.get(k) != cfg[k] for k in ('temperature', 'reasoning_effort'))):
                raise ValueError('HTTP model parameters mismatch: ' + cid)
            contexts = [m['content'] for m in messages if m['role'] == 'tool']
            calls = result['tool_calls']
            if contexts != [serialize_tool_result(c['tool_name'], c['result']) for c in calls]:
                raise ValueError('Delivered HTTP evidence differs from tool results: ' + cid)
            selections = {t['id']: t['function'] for m in messages
                          for t in m.get('tool_calls', []) or []}
            for call, message in zip(calls, (m for m in messages if m['role'] == 'tool')):
                selected_call = selections.get(message.get('tool_call_id'), {})
                try:
                    http_arguments = json.loads(selected_call.get('arguments') or '{}')
                except (ValueError, TypeError):
                    if not call['result'].get('error'):
                        raise ValueError('Malformed tool arguments lack a recorded error: ' + cid)
                    http_arguments = {}  # Application logs its initial args={} on JSON parse failure.
                if (selected_call.get('name') != call['tool_name']
                        or http_arguments != call['arguments']):
                    raise ValueError('HTTP tool selection mismatch: ' + cid)
            evidence = _evidence_rows(calls, cid)
            repair = result.get('citation_repair')
            if repair and repair.get('answer') is not None:
                repair_requests = [r for r, m in responses if m.get('content') == repair['answer']]
                if not repair_requests or any([m['content'] for m in r['request_body']['messages']
                                               if m['role'] == 'tool'] != contexts for r in repair_requests):
                    raise ValueError('Citation repair HTTP provenance mismatch: ' + cid)
            if sorted(cited_complaint_ids(result['final_answer'])) != case['final_cited_ids']:
                raise ValueError('Displayed citation IDs mismatch: ' + cid)
        output.append(dict(id=cid, split='development_regression', user_input=question,
            response=result.get('final_answer'), raw_model_answer=raw, retrieved_contexts=contexts,
            source_ids=[r['complaint_id'] for r in evidence], delivered_evidence=evidence,
            reference=ref, evidence_boundary='exact_HTTP_tool_messages_post_budget',
            final_generation_request=final_request, executed_tool_calls=result.get('tool_calls', []),
            citation_repair=result.get('citation_repair'), citations=case.get('final_cited_ids', []),
            model_settings=capture['configuration'], capture=case, http_requests=requests,
            execution_error=case.get('execution_error') or (None if result else 'incomplete_capture'),
            answer_validation_errors=result.get('validation_errors', [])))
    return output


def freeze_current(capture_path, plan_path, dataset_path, references_path, case_ids, output):
    """Portable local input bundle; exact source JSON is embedded, with original hashes."""
    capture_text, plan_text = Path(capture_path).read_text(), Path(plan_path).read_text()
    capture, plan = json.loads(capture_text), json.loads(plan_text)
    if capture['plan_sha256'] != sha256(plan_path) or capture['configuration'] != plan['configuration']:
        raise ValueError('Capture/plan provenance mismatch.')
    dataset, references = read(dataset_path), read(references_path)
    if (references['dataset_sha256'] != sha256(dataset_path)
            or plan['production_dataset_revision_from_last_verified_trace'] != dataset['scope']['revision']):
        raise ValueError('Dataset/reference provenance mismatch.')
    prepared = prepare_current(capture, dataset, references, case_ids)
    if any(c['execution_error'] for c in prepared):
        raise ValueError('Only completed captures may be frozen for reuse.')
    bundle = dict(format=BUNDLE_FORMAT, dataset_sha256=sha256(dataset_path),
        references_sha256=sha256(references_path), case_ids=case_ids,
        source_capture=dict(path=str(capture_path), sha256=sha256(capture_path), text=capture_text),
        source_plan=dict(path=str(plan_path), sha256=sha256(plan_path), text=plan_text))
    with Path(output).open('x') as f:
        json.dump(bundle, f, ensure_ascii=False, indent=2)
    return prepared


def prepare(trace_path, dataset_path, references_path, case_ids=None, split=None):
    source = read(trace_path)
    if source.get('format') != BUNDLE_FORMAT:
        return _prepare_legacy(trace_path, dataset_path, references_path, case_ids, split)
    if split not in (None, 'development_regression'):
        raise ValueError('Current benchmark captures are development/regression cases.')
    for name in ('source_capture', 'source_plan'):
        if hashlib.sha256(source[name]['text'].encode()).hexdigest() != source[name]['sha256']:
            raise ValueError('Embedded source changed: ' + name)
    capture, plan = (json.loads(source[k]['text']) for k in ('source_capture', 'source_plan'))
    if (source['dataset_sha256'] != sha256(dataset_path)
            or source['references_sha256'] != sha256(references_path)
            or capture['plan_sha256'] != source['source_plan']['sha256']
            or capture['configuration'] != plan['configuration']
            or plan['production_dataset_revision_from_last_verified_trace'] != read(dataset_path)['scope']['revision']):
        raise ValueError('Frozen current-trace provenance mismatch.')
    selected = source['case_ids'] if case_ids is None else case_ids
    if not set(selected) <= set(source['case_ids']):
        raise ValueError('Case is outside the explicitly frozen reuse cohort.')
    cases = prepare_current(capture, read(dataset_path), read(references_path), selected)
    for case in cases:
        case['source_report'] = source['source_capture']['path']
        case['source_capture_sha256'] = source['source_capture']['sha256']
        case['source_plan_sha256'] = source['source_plan']['sha256']
    return cases


def readiness(case, metric):
    if case.get('execution_error'):
        return 'execution_failed'
    if not isinstance(case.get('response'), str) or not case['response'].strip():
        return 'missing_answer'
    if metric == 'faithfulness':
        return 'ready' if case['retrieved_contexts'] else 'no_recorded_tool_evidence'
    ref = case['reference']
    if not isinstance(ref.get('answer'), str) or not ref['answer'].strip():
        return 'missing_reference'
    review = ref.get('review', {})
    if review.get('status') != 'approved' or not review.get('reviewed_by') or not review.get('reviewed_at'):
        return 'reference_pending_review'
    if not ref.get('sources'):
        return 'reference_missing_sources'
    return 'ready'


def make_metric(kind, client):
    from ragas.llms import llm_factory
    from ragas.embeddings.openai_provider import OpenAIEmbeddings
    from ragas.metrics.collections import Faithfulness, AnswerCorrectness
    if version('ragas') != '0.4.3':
        raise ValueError('This runner is validated with installed Ragas 0.4.3; review before changing versions.')
    judge = llm_factory(MINI_MODEL, client=client, adapter='instructor', max_retries=1, **JUDGE_SETTINGS)
    judge.model_args.pop('max_tokens', None)
    if kind == 'faithfulness':
        return Faithfulness(llm=judge)
    return AnswerCorrectness(llm=judge, embeddings=OpenAIEmbeddings(client=client, model=EMBEDDING_MODEL))


@contextmanager
def record_judge(metric, records):
    """Record standard prompt outputs, without changing prompts or metric logic."""
    original = metric.llm.agenerate
    async def generate(prompt, response_model):
        result = await original(prompt, response_model)
        records.append(dict(schema=response_model.__name__, prompt=prompt,
                            output=result.model_dump(mode='json')))
        return result
    with patch.object(metric.llm, 'agenerate', generate):
        yield


async def score_case(case, kind, metric):
    status = readiness(case, kind)
    result = dict(id=case['id'], status=status, score=None, raw_ragas_score=None,
                  judge_stages=[], diagnostics=dict(coverage='not_reviewed', citation_support='not_reviewed'))
    if status != 'ready':
        return result
    kwargs = dict(user_input=case['user_input'], response=case['response'])
    kwargs.update(retrieved_contexts=case['retrieved_contexts']) if kind == 'faithfulness' else kwargs.update(reference=case['reference']['answer'])
    with record_judge(metric, result['judge_stages']):
        raw = await metric.ascore(**kwargs)
    value = float(raw.value)
    result['raw_ragas_score'] = value if math.isfinite(value) else None
    result['raw_nonfinite'] = None if math.isfinite(value) else str(value)
    # Ragas 0.4.3 AnswerCorrectness assigns factuality=1 if either statement
    # extraction is empty. Keep that raw result, but never publish it as a pass.
    empty_statements = any('statements' in stage['output'] and not stage['output']['statements']
                           for stage in result['judge_stages'])
    if empty_statements or not math.isfinite(value):
        result['status'] = 'unscorable_no_claims'
    else:
        result.update(status='scored', score=value)
    return result


def summarize(results, expected):
    scored = [r['score'] for r in results if r.get('status') == 'scored']
    return dict(selected_cases=expected, scored_cases=len(scored),
                unscored_cases=expected-len(scored),
                mean=sum(scored)/len(scored) if scored else None,
                missing_scores_are_not_passes=True)


async def run(kind, cases, output, client, guard, provenance):
    metric = make_metric(kind, client)
    report = dict(metric=kind, metric_version=METRIC_VERSION, status='running',
        started_at=datetime.now(timezone.utc).isoformat(), provenance=provenance,
        models=dict(judge=MINI_MODEL, embeddings=EMBEDDING_MODEL if kind == 'answer_correctness' else None),
        judge_settings=JUDGE_SETTINGS, sdk_retries=0, instructor_max_attempts=1,
        configuration=dict(weights=[0.75,0.25], beta=1.0) if kind == 'answer_correctness' else {},
        prompts={name:getattr(metric,name).instruction for name in
            (('statement_generator_prompt','nli_statement_prompt') if kind=='faithfulness' else
             ('statement_generator_prompt','correctness_classifier_prompt'))},
        prices_usd_per_million=dict(judge=list(CHAT_PRICES[MINI_MODEL]), embeddings=0.02),
        packages={p:version(p) for p in ('ragas','openai','instructor','httpx')},
        inputs=cases, cases=[])
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as f:
        json.dump(report,f,indent=2,ensure_ascii=False,allow_nan=False)
    def checkpoint():
        report['request_guard'] = guard.report()
        report['summary'] = summarize(report['cases'],len(cases))
        temp=output.with_suffix(output.suffix+'.tmp')
        temp.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
        temp.replace(output)
    try:
        with guard.installed():
            for case in cases:
                guard.start_case(case['id'])
                start=time.monotonic()
                result=dict(id=case['id'],status='running',score=None)
                report['cases'].append(result)
                try:
                    result.update(await score_case(case,kind,metric))
                except (Exception,RequestGuardStopped) as exc:
                    result.update(status='stopped' if isinstance(exc,RequestGuardStopped) else 'error',
                                  score=None,error_type=type(exc).__name__)
                    raise
                finally:
                    result.update(elapsed_seconds=round(time.monotonic()-start,3),usage=guard.summary(case['id']))
                    # Raw HTTP completion outputs survive even a parse/metric error.
                    checkpoint()
                if len(guard.records)>=guard.max_requests or guard.summary(case['id'])['outbound_requests']>=guard.max_requests_per_case:
                    guard.stop('Approved request limit reached; stopping run.')
        report['status']='complete'
    except (Exception,RequestGuardStopped) as exc:
        report.update(status='stopped',error_type=type(exc).__name__)
    finally:
        report['finished_at']=datetime.now(timezone.utc).isoformat()
        checkpoint()
    return report


def main(kind):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trace',type=Path,default=ROOT/'evaluation/results/tool_calling.json')
    parser.add_argument('--dataset',type=Path,default=ROOT/'evaluation/dataset.json')
    parser.add_argument('--references',type=Path,default=DEFAULT_REFERENCES)
    parser.add_argument('--case',action='append',dest='case_ids')
    parser.add_argument('--approved-live',action='store_true')
    parser.add_argument('--max-requests',type=int)
    parser.add_argument('--max-per-case',type=int)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    cases=prepare(args.trace,args.dataset,args.references,args.case_ids)
    states={c['id']:readiness(c,kind) for c in cases}
    if not args.approved_live:
        print(json.dumps(dict(mode='offline_plan',metric=kind,cases=states,
            expected_requests_per_scorable_case=2 if kind=='faithfulness' else 5,
            note='No API calls. Reference approval and execution approval are separate.'),indent=2))
        return
    if not args.output or args.output.exists() or not args.max_requests or not args.max_per_case:
        parser.error('Live mode requires a new output path and explicit positive total/per-case caps.')
    if kind=='answer_correctness' and any(s!='ready' for s in states.values()):
        parser.error('All selected correctness references/answers must be ready; no silent partial approval.')
    from dotenv import load_dotenv
    from openai import AsyncOpenAI
    load_dotenv(ROOT/'.env')
    guard=RequestGuard(args.max_requests,args.max_per_case,MINI_MODEL,allow_async=True,
        evaluation_texts={c['id']:(c['response'],c['reference'].get('answer')) for c in cases}
            if kind=='answer_correctness' else {},capture_responses=True)
    provenance={str(p):sha256(p) for p in (args.trace,args.dataset,args.references,Path(__file__),Path(__file__).with_name('request_guard.py'))}
    async def execute():
        async with AsyncOpenAI(base_url='https://api.openai.com/v1',max_retries=0,timeout=60) as client:
            return await run(kind,cases,args.output,client,guard,provenance)
    result=asyncio.run(execute())
    print(json.dumps(dict(status=result['status'],summary=result['summary'],usage=guard.summary()),indent=2))
    if result['status']!='complete':raise SystemExit(1)

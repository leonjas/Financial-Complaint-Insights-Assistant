"""Score approved saved evidence with Ragas; no retrieval or application imports."""
import argparse
import asyncio
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import time

os.environ['RAGAS_DO_NOT_TRACK'] = 'true'

from langchain_core.callbacks import BaseCallbackHandler
from openai import OpenAI
from ragas import SingleTurnSample
from ragas.llms import llm_factory
from ragas.metrics import IDBasedContextPrecision, LLMContextPrecisionWithReference

from evaluation.request_guard import CHAT_PRICES, MINI_MODEL, RequestGuard, RequestGuardStopped
from evaluation.retrieval_quality.prepare import (
    ROOT, METADATA_CONTEXT, build_review_pool, judge_context, reviewed_reference_ids, sha256,
)

JUDGE_SETTINGS = dict(temperature=0.1, top_p=0.1, reasoning_effort='none', max_completion_tokens=512)
SCENARIO_CRITERIA = """Evaluate reference-answer usefulness in relation to the question:
- For a focused scenario, the narrative must establish the defining conditions of the requested experience and support at least part of the reference answer. General similarity or shared consequences are insufficient when a defining condition is missing; give verdict 0 in that case.
- For a broad exploratory question, substantive narrative support for at least one reference-answer theme is sufficient. Do not require support for the entire answer or every example.
- Verified metadata can establish company, product, receipt date and category scope. It cannot substitute for narrative evidence of the requested experience; matching Issue/Sub-issue labels alone is insufficient.
- Judge meaning, not identical wording or matching complaint IDs. Explain which narrative evidence supports a reference theme and whether a defining scenario condition is missing."""


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def validate_pool(pool, dataset_path, trace_path, require_approval=True):
    """Reject stale inputs, edited evidence, or references without recorded approval."""
    original = build_review_pool(dataset_path, trace_path)
    context_format = pool.get('context_format', 'narrative_only')
    if context_format not in ('narrative_only', METADATA_CONTEXT):
        raise ValueError('Unknown judge context format.')
    if context_format == METADATA_CONTEXT and require_approval:
        approval = pool.get('approval', {})
        if (approval.get('status') != 'approved' or not approval.get('approved_by')
                or not approval.get('approved_at')):
            raise ValueError('Revised references and metadata input format need explicit approval.')
    for key in ('dataset_sha256', 'trace_sha256', 'dataset_revision', 'boundary'):
        if pool[key] != original[key]:
            raise ValueError('Review/source mismatch: ' + key)
    if [c['id'] for c in pool['cases']] != [c['id'] for c in original['cases']]:
        raise ValueError('Case selection/order differs from the approved sample.')
    for case, saved in zip(pool['cases'], original['cases']):
        for key in ('question', 'category', 'retrieval_information_need', 'expected_filters',
                    'actual_arguments', 'applied_filters', 'metadata_diagnostic'):
            if case[key] != saved[key]:
                raise ValueError('Edited saved field: ' + case['id'] + '/' + key)
        if require_approval and (not case['reference_answer'] or not case['reference_reviewed_by'] or not case['reference_reviewed_at']):
            raise ValueError('Reference answer needs explicit approval: ' + case['id'])
        if not case['candidates'] or len(case['candidates']) != len(saved['candidates']):
            raise ValueError('Missing/changed evidence: ' + case['id'])
        for candidate, source in zip(case['candidates'], saved['candidates']):
            for key in ('complaint_id', 'returned_rank', 'context_sha256', 'saved_row'):
                if candidate[key] != source[key]:
                    raise ValueError('Edited saved context: ' + case['id'] + '/' + key)
        if context_format == METADATA_CONTEXT:
            if case['metadata_diagnostic']['status'] != 'pass':
                raise ValueError('Cannot present failed metadata checks as verified.')
            for candidate in case['candidates']:
                judge_context(candidate, context_format)
    cases = {c['id']: c for c in pool['cases']}
    subset = pool['id_evaluation_case_ids']
    if len(set(subset)) != len(subset) or not set(subset) <= set(cases):
        raise ValueError('Invalid ID-scoring subset.')
    for cid in subset:
        reviewed_reference_ids(cases[cid])


def make_judge(client):
    judge = llm_factory(MINI_MODEL, client=client, adapter='instructor',
                        max_retries=1, **JUDGE_SETTINGS)
    # Ragas 0.4.3 supplies legacy max_tokens by default. Use the explicit
    # Chat Completions max_completion_tokens above, without changing its prompt.
    judge.model_args.pop('max_tokens', None)
    return judge


def make_metric(judge=None, judge_criteria='standard'):
    """Change only the instruction through Ragas' supported prompt interface."""
    if judge_criteria not in ('standard', 'scenario_v1'):
        raise ValueError('Unknown judge criteria.')
    metric = LLMContextPrecisionWithReference(llm=judge)
    if judge_criteria == 'scenario_v1':
        prompt_name = metric.context_precision_prompt.name
        prompt = metric.get_prompts()[prompt_name]
        prompt.instruction += '\n\n' + SCENARIO_CRITERIA
        metric.set_prompts(**{prompt_name: prompt})
    return metric


class VerdictRecorder(BaseCallbackHandler):
    """Capture standard Ragas prompt results, preserving sequential context order."""
    raise_error = True
    run_inline = True

    def __init__(self, candidates, destination, checkpoint, context_format='narrative_only'):
        self.candidates, self.destination, self.checkpoint = candidates, destination, checkpoint
        self.context_format = context_format
        self.contexts = {}

    def on_chain_start(self, serialized, inputs, *, run_id, **kwargs):
        data = inputs.get('data') if isinstance(inputs, dict) else None
        if data is not None and hasattr(data, 'context'):
            self.contexts[run_id] = data.context

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        if run_id not in self.contexts:
            return
        values = outputs['output']
        if len(values) != 1 or type(values[0].verdict) is not int or values[0].verdict not in (0, 1):
            raise ValueError('Expected one binary Ragas verdict per context.')
        candidate = self.candidates[len(self.destination)]
        context = self.contexts.pop(run_id)
        if context != judge_context(candidate, self.context_format):
            raise ValueError('Judge callback context/order mismatch.')
        self.destination.append(dict(complaint_id=candidate['complaint_id'],
            returned_rank=candidate['returned_rank'], context_sha256=candidate['context_sha256'],
            judge_context_sha256=sha256(context.encode()),
            verdict=values[0].verdict, reason=values[0].reason))
        self.checkpoint()


async def score_case(case, metric, result, checkpoint, context_format='narrative_only'):
    sample = SingleTurnSample(
        user_input=case['question'] if case['category'] == 'rag_only' else case['retrieval_information_need'],
        retrieved_contexts=[judge_context(c, context_format) for c in case['candidates']],
        reference=case['reference_answer'])
    recorder = VerdictRecorder(case['candidates'], result['verdicts'], checkpoint, context_format)
    score = await metric.single_turn_ascore(sample, callbacks=[recorder])
    if len(result['verdicts']) != len(case['candidates']) or not math.isfinite(score):
        raise ValueError('Incomplete/nonfinite Ragas result; no final case score.')
    return score


def calibration(cases, pool):
    """A comparison of existing binary judgments, not another retrieval metric."""
    by_id = {c['id']: c for c in pool['cases']}
    pairs = []
    for result in cases:
        if result['id'] not in pool['id_evaluation_case_ids']:
            continue
        candidates = {c['complaint_id']: c for c in by_id[result['id']]['candidates']}
        for verdict in result['verdicts']:
            candidate = candidates[verdict['complaint_id']]
            pairs.append(dict(case_id=result['id'], **verdict,
                reviewed_relevance=candidate['relevance'], reviewed_reason=candidate['reason'],
                agrees=bool(verdict['verdict']) == candidate['relevance']))
    return dict(compared_pairs=len(pairs), agreement_count=sum(p['agrees'] for p in pairs),
        disagreements=[p for p in pairs if not p['agrees']],
        false_negatives_against_reviewed_labels=sum(not p['verdict'] and p['reviewed_relevance'] for p in pairs),
        false_positives_against_reviewed_labels=sum(bool(p['verdict']) and not p['reviewed_relevance'] for p in pairs))


def macro(cases, key, expected):
    values = [c[key] for c in cases if c.get(key) is not None]
    return dict(completed_cases=len(values), expected_cases=expected,
                mean=sum(values) / len(values) if values else None)


def consistency_cases(pool, require_approval=True):
    """Select only reviewed pairs; retain original ranks, IDs and full narratives."""
    review = pool['judge_consistency_review']
    approval = review.get('approval', {})
    if require_approval and (approval.get('status') != 'approved'
            or not approval.get('approved_by') or not approval.get('approved_at')):
        raise ValueError('Consistency inputs and judgments need explicit approval.')
    cases = {c['id']: c for c in pool['cases']}
    excluded = {(p['case_id'], p['complaint_id']) for p in review.get('excluded_pairs', [])}
    selected, seen = [], set()
    for pair in review['pairs']:
        key = pair['case_id'], pair['complaint_id']
        if key in seen or key in excluded or pair['proposed_usefulness'] not in ('useful', 'not_useful'):
            raise ValueError('Duplicate, excluded or uncertain consistency pair.')
        seen.add(key)
        case = cases[pair['case_id']]
        matches = [c for c in case['candidates'] if c['complaint_id'] == pair['complaint_id']]
        if (len(matches) != 1 or matches[0]['returned_rank'] != pair['returned_rank']
                or not case['reference_answer']):
            raise ValueError('Consistency pair/reference differs from saved evidence.')
        selected.append(dict(case, candidates=matches, consistency_review=pair))
    if not selected:
        raise ValueError('No consistency pairs selected.')
    return selected


def consistency_summary(results, expected):
    complete = [r for r in results if r['status'] == 'complete']
    groups = {}
    for label, verdict in (('useful', 1), ('not_useful', 0)):
        group = [r for r in complete if r['expected_usefulness'] == label]
        groups[label] = dict(completed=len(group), agreements=sum(r['verdicts'][0]['verdict'] == verdict for r in group))
    return dict(expected_pairs=expected, completed_pairs=len(complete), by_expected_usefulness=groups,
                agreements=sum(g['agreements'] for g in groups.values()),
                limitation='Purposive reference-usefulness diagnostic; not topic relevance, overall judge accuracy or a retrieval-ranking score.')


async def run(pool_path, output, client, guard, dataset_path, trace_path, consistency=False,
              judge_criteria='standard', llm_only=False):
    pool_bytes = pool_path.read_bytes()
    pool = json.loads(pool_bytes)
    validate_pool(pool, dataset_path, trace_path, require_approval=not consistency)
    selected = consistency_cases(pool) if consistency else pool['cases']
    context_format = pool.get('context_format', 'narrative_only')
    if version('ragas') != '0.4.3':
        raise ValueError('This evaluation is validated with pinned Ragas 0.4.3.')
    metric = make_metric(make_judge(client), judge_criteria)
    report = dict(status='running', started_at=utc_now(),
        mode='consistency_check' if consistency else 'full_context_precision',
        judge_criteria=judge_criteria,
        metrics=['LLMContextPrecisionWithReference'] if consistency or llm_only else ['LLMContextPrecisionWithReference', 'IDBasedContextPrecision'],
        context_format=context_format,
        judge_model=MINI_MODEL, judge_settings=JUDGE_SETTINGS, sdk_retries=client.max_retries,
        instructor_max_attempts=1, prices_usd_per_million=CHAT_PRICES[MINI_MODEL],
        dependencies={p: version(p) for p in ('ragas', 'openai', 'instructor', 'httpx')},
        runner_sha256=sha256(Path(__file__).read_bytes()),
        ragas_prompt=metric.context_precision_prompt.to_string(),
        ragas_prompt_sha256=sha256(metric.context_precision_prompt.to_string().encode()),
        approved_pool_sha256=sha256(pool_bytes), approved_pool=pool, cases=[])
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation reserves this run; never overwrite or resume historical results.
    with output.open('x') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)

    def checkpoint():
        report['request_guard'] = guard.report()
        temporary = output.with_suffix(output.suffix + '.tmp')
        temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
        temporary.replace(output)

    try:
        # ID scores are optional; LLM-only runs preserve previously calculated ID results.
        for case in selected:
            result = dict(id=case['id'], status='pending', llm_context_precision=None,
                          id_context_precision=None, verdicts=[])
            if consistency:
                result = dict(id=case['id'], complaint_id=case['candidates'][0]['complaint_id'],
                              expected_usefulness=case['consistency_review']['proposed_usefulness'],
                              status='pending', verdicts=[])
            elif not llm_only and case['id'] in pool['id_evaluation_case_ids']:
                result['reference_context_ids'] = reviewed_reference_ids(case)
                result['id_context_precision'] = await IDBasedContextPrecision().single_turn_ascore(
                    SingleTurnSample(retrieved_context_ids=[c['complaint_id'] for c in case['candidates']],
                                     reference_context_ids=result['reference_context_ids']))
            report['cases'].append(result)
        checkpoint()
        with guard.installed():
            for case, result in zip(selected, report['cases']):
                guard.start_case(case['id'])
                request_start = len(guard.records)
                started = time.monotonic()
                result['status'] = 'running'
                try:
                    score = await score_case(case, metric, result, checkpoint, context_format)
                    if not consistency:
                        result['llm_context_precision'] = score
                    result['status'] = 'complete'
                except BaseException as exc:
                    result['status'] = 'stopped' if isinstance(exc, RequestGuardStopped) else 'error'
                    result['error_type'] = type(exc).__name__
                    # Avoid copying potentially sensitive provider request bodies into console output.
                    result['error'] = str(exc) if isinstance(exc, RequestGuardStopped) else 'Judge failed; no automatic case retry.'
                    raise
                finally:
                    result['elapsed_seconds'] = round(time.monotonic() - started, 3)
                    result['usage'] = guard.summary(case['id'])
                    if consistency:
                        # The cap accumulates by original question; usage here belongs to this pair only.
                        ledger = RequestGuard(guard.max_requests, guard.max_requests_per_case, MINI_MODEL)
                        ledger.records = guard.records[request_start:]
                        result['usage'] = ledger.summary()
                    checkpoint()
                print(case['id'] + ': complete; HTTP attempts=' + str(result['usage']['outbound_requests']), flush=True)
                if len(guard.records) >= guard.max_requests or guard.summary(case['id'])['outbound_requests'] >= guard.max_requests_per_case:
                    guard.stop('Approved request limit reached; stopping entire run.')
        report['status'] = 'complete'
    except (Exception, RequestGuardStopped) as exc:
        report['status'] = 'stopped'
        report['error_type'] = type(exc).__name__
        print('Run stopped: ' + type(exc).__name__ + '; partial results preserved.', flush=True)
    finally:
        report['finished_at'] = utc_now()
        if consistency:
            report['summary'] = consistency_summary(report['cases'], len(selected))
        else:
            report['summary'] = dict(
                llm_context_precision=macro(report['cases'], 'llm_context_precision', len(pool['cases'])))
            if not llm_only:
                report['summary']['id_context_precision'] = macro(report['cases'], 'id_context_precision', len(pool['id_evaluation_case_ids']))
            report['calibration'] = calibration(report['cases'], pool)
        checkpoint()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--approved-live', action='store_true', help='Requires separate authorization for a new run.')
    parser.add_argument('--consistency', action='store_true', help='Only the approved diagnostic pairs, not full retrieval scores.')
    parser.add_argument('--llm-only', action='store_true', help='Skip ID-based scoring; preserve existing ID results.')
    parser.add_argument('--judge-criteria', choices=('standard', 'scenario_v1'), default='scenario_v1',
                        help='Current evaluation uses scenario_v1; standard selects the uncustomized Ragas prompt.')
    parser.add_argument('--pool', type=Path, default=ROOT / 'evaluation/results/retrieval_review.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'evaluation/results/retrieval_quality.json')
    args = parser.parse_args()
    pool = json.loads(args.pool.read_text())
    validate_pool(pool, ROOT / 'evaluation/dataset.json', ROOT / 'evaluation/results/tool_calling.json',
                  require_approval=args.approved_live and not args.consistency)
    selected = consistency_cases(pool, require_approval=args.approved_live) if args.consistency else pool['cases']
    if not args.approved_live:
        print(json.dumps(dict(status=pool['status'],
            judge_criteria=args.judge_criteria,
            llm_only=args.llm_only,
            context_format=pool.get('context_format', 'narrative_only'),
            cases=len(selected), contexts=sum(len(c['candidates']) for c in selected),
            note='Local input validation only. No API calls; draft approval is not execution approval.'), indent=2))
        return
    if args.output.exists():
        parser.error('Output already exists. No overwrite or automatic rerun permitted.')
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env')
    guard = RequestGuard(max_requests=12 if args.consistency else 100,
                         max_requests_per_case=3 if args.consistency else 12, outer_model=MINI_MODEL)
    with OpenAI(base_url='https://api.openai.com/v1', max_retries=0, timeout=60) as client:
        report = asyncio.run(run(args.pool, args.output, client, guard,
            ROOT / 'evaluation/dataset.json', ROOT / 'evaluation/results/tool_calling.json',
            consistency=args.consistency, judge_criteria=args.judge_criteria, llm_only=args.llm_only))
    print(json.dumps(dict(status=report['status'], summary=report['summary'], usage=guard.summary()), indent=2))
    if report['status'] != 'complete':
        raise SystemExit(1)


if __name__ == '__main__':
    main()

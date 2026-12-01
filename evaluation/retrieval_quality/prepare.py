"""Prepare a local relevance-review pool from saved traces. No retrieval or API calls."""
import argparse
import csv
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import date
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
# Coverage chosen before relevance scoring: all eight ready RAG-only intents,
# plus two combined questions. The other two combined intents overlap these.
CASE_IDS = (
    'dispute_examples', 'fees_july_examples', 'chase_august_examples',
    'citi_july_examples', 'capital_one_september_examples', 'exact_subissue_examples',
    'cancelled_subscription', 'prequalification_inquiry',
    'july_count_and_examples', 'fees_august_count_and_examples',
)
FILTERS = ('product', 'company', 'start_date', 'end_date', 'issue', 'sub_issue')
METADATA_CONTEXT = 'verified_metadata_and_narrative_v1'


def judge_context(candidate, context_format='narrative_only'):
    """Format saved evidence; IDs, labels, reviewer notes and rank stay in the trace."""
    row = candidate['saved_row']
    if context_format == 'narrative_only':
        return row['excerpt']
    if context_format != METADATA_CONTEXT:
        raise ValueError('Unknown judge context format.')
    fields = ('company', 'product', 'date_received', 'issue', 'sub_issue')
    metadata = {key: row[key] for key in fields}
    if any(not isinstance(value, str) for value in metadata.values()):
        raise ValueError('Judge metadata must contain saved string values.')
    return ('Verified CFPB record metadata (date_received is the complaint receipt date, '
            'not necessarily the date of the events described):\n'
            + json.dumps(metadata, ensure_ascii=False)
            + '\n\nOriginal complaint narrative:\n' + row['excerpt'])


def reference_draft(pool, raw_dir):
    """Select additional source evidence without vector search or judge outputs.

    Sampling is deliberately small and stratified, not exhaustive ground truth.
    Original answers are retained for review; an author must draft replacements.
    """
    draft = deepcopy(pool)
    draft.update(status='draft_references_and_input_format_need_approval',
                 context_format=METADATA_CONTEXT,
                 approval={'status': 'pending', 'approved_by': '', 'approved_at': None})
    focused = {'cancelled_subscription', 'prequalification_inquiry'}
    original_ids = {s['complaint_id'] for c in pool['cases'] for s in c['reference_sources']}
    excluded = original_ids | {d['complaint_id'] for c in pool['cases'] for d in c['candidates']}
    topic_categories = {
        'dispute_examples': 'Problem with a purchase shown on your statement',
        'citi_july_examples': 'Problem when making payments',
        'capital_one_september_examples': 'Closing your account',
    }
    broad = {'chase_august_examples', 'july_count_and_examples'}
    counts, candidates, originals = defaultdict(Counter), defaultdict(dict), {}
    cases = [c for c in draft['cases'] if c['id'] not in focused]
    csv.field_size_limit(10_000_000)
    for path in sorted(Path(raw_dir).glob('*.csv')):
        with path.open(newline='', encoding='utf-8-sig') as stream:
            for number, row in enumerate(csv.DictReader(stream), 2):
                cid = row['Complaint ID'].strip()
                text = (row['Consumer complaint narrative'] or '').strip()
                if (row['Product'] != 'Credit card' or len(text) < 30
                        or text.lower() == 'i would like to provide this complaint anonymously'):
                    continue
                received = row['Date received']
                if '/' in received:
                    month, day, year = received.split('/')
                    received = f'{int(year):04}-{int(month):02}-{int(day):02}'
                source = dict(complaint_id=cid, date_received=received,
                    company=row['Company'], product=row['Product'], issue=row['Issue'],
                    sub_issue=row['Sub-issue'], narrative=text, source_file=path.name,
                    csv_record_number=number, text_sha256=sha256(text.encode()),
                    verification='original_local_cfpb_csv_export')
                if cid in original_ids:
                    originals[cid] = source
                if cid in excluded:
                    continue
                for case in cases:
                    filters = case['expected_filters']
                    if any(filters.get(k) and source[k] != filters[k]
                           for k in ('company', 'product', 'issue', 'sub_issue')):
                        continue
                    if not filters['start_date'] <= received <= filters['end_date']:
                        continue
                    if case['id'] in topic_categories and source['issue'] != topic_categories[case['id']]:
                        continue
                    stratum = source['issue' if case['id'] in broad else 'sub_issue']
                    counts[case['id']][stratum] += 1
                    priority = sha256(('reference-themes-v1|' + case['id'] + '|' + cid).encode())
                    bucket = candidates[case['id']].setdefault(stratum, [])
                    bucket.append((priority, source))
                    bucket.sort(key=lambda item: item[0])
                    del bucket[2:]
    file_hashes = {}
    for case in draft['cases']:
        case['previous_reference_answer'] = case['reference_answer']
        for source in case['reference_sources']:
            raw = originals[source['complaint_id']]
            if raw['text_sha256'] != source['text_sha256']:
                raise ValueError('Original reference source text changed.')
            source['narrative'] = raw['narrative']
        case['additional_reference_candidates'] = []
        if case['id'] in focused:
            continue
        strata = sorted(counts[case['id']], key=lambda key: (-counts[case['id']][key], key))
        strata = strata[:4 if case['id'] in broad else 2]
        selected = []
        for stratum in strata:
            selected.extend(source for _, source in candidates[case['id']][stratum][
                :2 if len(strata) == 1 else 1])
        if not selected:
            raise ValueError('No independent sources for ' + case['id'])
        for source in selected:
            path = Path(raw_dir) / source['source_file']
            if path.name not in file_hashes:
                h = hashlib.sha256()
                with path.open('rb') as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b''):
                        h.update(block)
                file_hashes[path.name] = h.hexdigest()
            source['source_sha256'] = file_hashes[path.name]
            source['overlap_with_evaluated_contexts'] = []
        case.update(additional_reference_candidates=selected, reference_answer=None,
                    reference_status='draft_needs_authoring_and_user_approval',
                    reference_reviewed_by='', reference_reviewed_at=None,
                    source_selection={'stratum_counts': dict(counts[case['id']]),
                                      'selected_strata': strata,
                                      'sampling_issue': topic_categories.get(case['id'])})
    draft['reference_preparation'] = {
        'method': 'Independent CSV category-stratified SHA-256 selection; seed reference-themes-v1.',
        'rules': 'Exclude all 80 evaluated IDs and 26 original source IDs from additional sampling. '
                 'Broad company/month questions: one source per four largest Issue strata. '
                 'Other thematic questions: one source per two largest Sub-issue strata, or two '
                 'sources when only one stratum exists. Topic-specific sampling Issue is recorded.',
        'limitation': 'Small independent illustrative pool, not exhaustive or a prevalence estimate. '
                      'Questions and authors have already seen the earlier run; this is a development revision, not held-out validation.',
    }
    return draft


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def metadata_diagnostic(expected, arguments, applied, rows):
    """Exact categorical scope and inclusive received dates, separate from relevance."""
    errors = []
    for key in FILTERS:
        for origin, values in (('arguments', arguments), ('applied', applied)):
            if (values.get(key) or '') != (expected.get(key) or ''):
                errors.append({'origin': origin, 'field': key})
    for rank, row in enumerate(rows, 1):
        for key in ('product', 'company', 'issue', 'sub_issue'):
            if expected.get(key) and row.get(key) != expected[key]:
                errors.append({'rank': rank, 'field': key})
        try:
            received = date.fromisoformat(row['date_received'])
            if (expected.get('start_date') and received < date.fromisoformat(expected['start_date'])
                    or expected.get('end_date') and received > date.fromisoformat(expected['end_date'])):
                errors.append({'rank': rank, 'field': 'date_received'})
        except (KeyError, TypeError, ValueError):
            errors.append({'rank': rank, 'field': 'date_received'})
    return {'status': 'fail' if errors else 'pass', 'errors': errors,
            'checked_rows': len(rows), 'boundary': 'saved_post_budget_evidence'}


def build_review_pool(dataset_path, trace_path):
    dataset_bytes, trace_bytes = dataset_path.read_bytes(), trace_path.read_bytes()
    dataset, report = json.loads(dataset_bytes), json.loads(trace_bytes)
    if report['dataset_sha256'] != sha256(dataset_bytes):
        raise ValueError('Dataset hash differs from the saved trace.')
    references = {c['id']: c for c in dataset['cases']}
    traces = {c['id']: c for c in report['cases']}
    if len(traces) != len(report['cases']):
        raise ValueError('Duplicate case IDs in trace.')
    cases = []
    for case_id in CASE_IDS:
        ref, trace = references[case_id], traces[case_id]
        if ref['review_status'] != 'ready' or ref['question'] != trace['question']:
            raise ValueError('Reference/trace question or eligibility mismatch: ' + case_id)
        expected_calls = [c for c in ref['expected_tool_calls'] if c['name'] == 'retrieve_complaint_narratives']
        calls = [c for c in trace['trace']['executed_tool_calls']
                 if c['tool_name'] == 'retrieve_complaint_narratives']
        if len(calls) != 1 or len(expected_calls) != 1:
            raise ValueError('Preparation requires one recorded retrieval: ' + case_id)
        call, expected = calls[0], expected_calls[0]['arguments']
        result, arguments = call['result'], call['arguments']
        rows = result.get('rows', [])
        ids = [str(row['complaint_id']) for row in rows]
        if len(ids) != len(set(ids)):
            raise ValueError('Duplicate complaint IDs: ' + case_id)
        candidates = []
        for rank, row in enumerate(rows, 1):
            text = row.get('excerpt')
            if not isinstance(text, str) or not text.strip():
                raise ValueError('Missing saved narrative: ' + case_id)
            if row.get('evidence_status') == 'complete_narrative' and (
                    row.get('excerpt_start') != 0 or row.get('excerpt_end') != len(text)
                    or row.get('original_char_count') != len(text)):
                raise ValueError('Complete-narrative offsets disagree: ' + case_id)
            candidates.append({
                'complaint_id': str(row['complaint_id']), 'returned_rank': rank,
                'context_sha256': sha256(text.encode()), 'saved_row': deepcopy(row),
                'relevance': None, 'reason': '', 'reviewed_by': '', 'reviewed_at': None,
                'judge_audit_sample': rank in (1, len(rows)),
            })
        cases.append({
            'id': case_id, 'category': ref['category'], 'question': ref['question'],
            'retrieval_information_need': expected['question'],
            'expected_filters': {k: expected[k] for k in FILTERS if expected.get(k)},
            'actual_arguments': deepcopy(arguments), 'applied_filters': deepcopy(result.get('filters', {})),
            'recorded_status': result.get('status'), 'source_report': deepcopy(trace['source_report']),
            'recorded_scope': deepcopy(result.get('evidence_scope')),
            'warnings': deepcopy(result.get('warnings', [])),
            'metadata_diagnostic': metadata_diagnostic(expected, arguments, result.get('filters', {}), rows),
            'candidates': candidates,
            'legacy_seed_ids_not_ground_truth': ref.get('reference_context_ids') or [],
            'reference_answer': None, 'reference_source_ids': [],
            'reference_reviewed_by': '', 'reference_reviewed_at': None,
        })
    return {
        'status': 'draft_unreviewed_not_scored', 'dataset_id': dataset['dataset_id'],
        'dataset_sha256': sha256(dataset_bytes), 'trace_sha256': sha256(trace_bytes),
        'dataset_revision': report['dataset_revision'],
        'trace_path': str(trace_path), 'boundary': 'saved_post_budget_evidence',
        'cases': cases,
    }


def reviewed_reference_ids(case):
    """Do not let Ragas' ID-set comparison turn unknown labels into negatives."""
    if not case['candidates']:
        raise ValueError('No recorded contexts; report unavailable, not a precision score.')
    for candidate in case['candidates']:
        if (type(candidate['relevance']) is not bool or not candidate['reason'].strip()
                or not candidate['reviewed_by'].strip() or not candidate['reviewed_at']):
            raise ValueError('Every scored candidate needs a reviewed relevance judgment.')
        if sha256(candidate['saved_row']['excerpt'].encode()) != candidate['context_sha256']:
            raise ValueError('Narrative changed after preparation.')
    return [c['complaint_id'] for c in case['candidates'] if c['relevance']]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--traces', type=Path, default=ROOT / 'evaluation/results/tool_calling.json')
    parser.add_argument('--reference-draft', type=Path, help='Approved pool from which to prepare independent reference evidence; no scoring.')
    parser.add_argument('--raw', type=Path, default=ROOT / 'data/raw')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or ROOT / ('evaluation/results/retrieval_review_draft.json'
                                   if args.reference_draft else 'evaluation/results/retrieval_review.json')
    if output.exists():
        parser.error('Output exists; reviewed inputs and drafts must not be overwritten.')
    pool = (reference_draft(json.loads(args.reference_draft.read_text()), args.raw)
            if args.reference_draft else build_review_pool(ROOT / 'evaluation/dataset.json', args.traces))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as stream:  # Never overwrite reviewed labels or history.
        json.dump(pool, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    print(f"Prepared {len(pool['cases'])} cases / "
          f"{sum(len(c['candidates']) for c in pool['cases'])} saved question-document pairs.")
    print('No metric scores or API calls. Review materials:', output)


if __name__ == '__main__':
    main()

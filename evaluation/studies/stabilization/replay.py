"""Offline replay of already-generated answers and independent numerical expectations."""
import argparse
from hashlib import sha256
import json

from .compare import SOURCE, use_baseline_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('version', choices=['before','after'])
    args = parser.parse_args()
    if args.version == 'before':
        use_baseline_snapshot()
    from evaluation.answer_audit import sql_comparison
    from tool_calling import ComplaintToolAgent
    agent = ComplaintToolAgent.__new__(ComplaintToolAgent)
    results = {}
    for case in json.loads(SOURCE.read_text())['cases']:
        saved = case['input']
        calls = saved['executed_tool_calls']
        assert not saved['citation_repair'], 'This cohort assumes the original displayed draft.'
        answer, errors = agent._validate_answer(saved['raw_model_answer'], calls, saved['user_input'])
        entry = dict(answer_sha256=sha256(answer.encode()).hexdigest(), errors=errors)
        oracle = case['sql_oracle']
        if oracle:
            check = sql_comparison(saved, oracle)
            if case['id'] == 'narrative_coverage':
                rows = next(c['result']['rows'] for c in calls if c['tool_name'] == 'query_complaints')
                check['status'] = 'pass' if [[r['narrative_count']] for r in rows] == oracle['expected_rows'] else 'fail'
            if case['id'] in ('company_august_count','chase_august_count_and_examples'):
                result = next(c['result'] for c in calls if c['tool_name'] == 'analyze_complaints')
                check['status'] = 'pass' if [[result['matched_total']]] == oracle['expected_rows'] else 'fail'
            entry['saved_sql_result'] = check['status']
        results[case['id']] = entry
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()

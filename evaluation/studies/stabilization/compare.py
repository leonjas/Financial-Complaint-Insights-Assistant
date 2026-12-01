"""Compare final answers on fixed evidence. No routing, retrieval, embeddings or model judges."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import sys
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from openai import OpenAI
from dotenv import load_dotenv
from evaluation.schema import ROOT

SOURCE = ROOT / 'evaluation/results/answer-quality-22/review-completed.json'
SCENARIOS = Path(__file__).with_name('scenarios.json')
OUTPUT = ROOT / 'evaluation/results/stabilization'
MODEL = 'gpt-5.4-mini-2026-03-17'


def use_baseline_snapshot():
    archive = OUTPUT / 'before-source.zip'
    try:
        with ZipFile(archive) as snapshot:
            if not {'llm.py', 'tool_calling.py'}.issubset(snapshot.namelist()):
                raise SystemExit(
                    f'Incomplete historical stabilization snapshot at {archive}. Expected llm.py and tool_calling.py.'
                )
    except FileNotFoundError:
        raise SystemExit(
            f'Missing historical stabilization snapshot: {archive}. Restore the original archive to run the baseline.'
        ) from None
    except BadZipFile:
        raise SystemExit(f'Invalid historical stabilization snapshot at {archive}. Expected a ZIP archive.') from None
    sys.path.insert(0, str(archive))


def synthetic_case(template, scenario):
    question = scenario['question']
    rows = [dict(complaint_id=k, excerpt=v, citable=True, evidence_status='complete_narrative')
            for k, v in scenario['sources'].items()]
    name = 'retrieve_complaint_narratives'
    result = dict(status='ok', rows=rows)
    request = deepcopy(template)
    request['messages'] = [request['messages'][0], dict(role='user', content=question),
        dict(role='assistant', tool_calls=[dict(id='fixed', type='function',
            function=dict(name=name, arguments=json.dumps({'question': question})))]),
        dict(role='tool', tool_call_id='fixed', content=json.dumps(result))]
    return dict(id=scenario['id'], user_input=question, final_generation_request=request,
                executed_tool_calls=[dict(tool_name=name, result=result)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['baseline','candidate','adjustment'])
    parser.add_argument('--approved-live', action='store_true', required=True)
    parser.add_argument('--case', action='append')
    args = parser.parse_args()
    # Load the actual pre-change renderer and tool schema for a paired baseline.
    load_dotenv(ROOT / '.env')
    if args.phase == 'baseline':
        use_baseline_snapshot()
    import llm
    from tool_calling import ComplaintToolAgent
    saved = [c['input'] for c in json.loads(SOURCE.read_text())['cases']]
    synthetic = [synthetic_case(saved[0]['final_generation_request'], s)
                 for s in json.loads(SCENARIOS.read_text())]
    cases = synthetic if args.phase == 'baseline' else saved + synthetic
    if args.case:
        cases = [c for c in cases if c['id'] in args.case]
        if {c['id'] for c in cases} != set(args.case):
            parser.error('Unknown case')
    OUTPUT.mkdir(parents=True, exist_ok=True)
    client = OpenAI(base_url='https://api.openai.com/v1', max_retries=0, timeout=60)
    agent = ComplaintToolAgent.__new__(ComplaintToolAgent)
    for c in cases:
        path = OUTPUT / f"{args.phase}-{c['id']}.json"
        if path.exists() and 'error' not in json.loads(path.read_text()):
            continue
        request = deepcopy(c['final_generation_request'])
        if request['model'] != MODEL:
            raise ValueError('Unexpected model in saved request')
        calls = c['executed_tool_calls']
        request.update(tool_choice='none', tools=agent._tool_specs(), max_completion_tokens=1500)
        if args.phase != 'baseline':
            request['messages'] = llm.narrative_followup_messages(request['messages'], calls)
        record = dict(case=c['id'], phase=args.phase, timestamp=datetime.now(timezone.utc).isoformat(),
                      request_sha256=hashlib.sha256(json.dumps(request,sort_keys=True).encode()).hexdigest())
        # One exclusive slot per attempted generation, including failures and interrupted runs.
        for number in range(1, 41):
            try:
                with (OUTPUT / f'attempt-{number:02d}.json').open('x') as f:
                    json.dump(record,f)
                break
            except FileExistsError:
                continue
        else:
            raise SystemExit('40-attempt limit reached')
        try:
            response = client.chat.completions.create(**request)
            answer = response.choices[0].message.content or ''
            rendered, errors = agent._validate_answer(answer, calls, question=c['user_input'])
            record.update(raw=answer, displayed=rendered, errors=errors, usage=response.usage.model_dump(),
                          finish_reason=response.choices[0].finish_reason)
        except Exception as exc:
            record.update(error=type(exc).__name__, status=getattr(exc,'status_code',None),
                          code=getattr(exc,'code',None))
            (OUTPUT / f'attempt-{number:02d}.json').write_text(json.dumps(record,indent=2))
            path.write_text(json.dumps(record,indent=2))
            raise SystemExit(f"Stopped: {record['error']}, HTTP {record['status']}, code {record['code']}")
        path.write_text(json.dumps(record,indent=2,ensure_ascii=False))
        print(c['id'], 'complete', flush=True)


if __name__ == '__main__':
    main()

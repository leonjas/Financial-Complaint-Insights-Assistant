"""One paired final-generation comparison on fixed delivered evidence."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic
from zipfile import ZipFile

from dotenv import load_dotenv
from openai import OpenAI
from evaluation.studies.stabilization.compare import MODEL, ROOT, SCENARIOS, SOURCE, synthetic_case

RUN_DIR = ROOT / 'evaluation/results/targeted-rag'
NEW_CASES = Path(__file__).with_name('scenarios.json')
STAGES = ('baseline', 'candidate')
REQUEST_LIMIT = 38


def cases():
    cohort = json.loads(SOURCE.read_text())['cases']
    historical = [case['input'] for case in cohort if case['category'] in ('rag_only', 'combined')]
    no_matches = [s for s in json.loads(SCENARIOS.read_text()) if s['id'] in ('missing_reversal','no_cross_source_join')]
    synthetic = no_matches + json.loads(NEW_CASES.read_text())
    template = historical[0]['final_generation_request']
    result = historical + [synthetic_case(template, s) for s in synthetic]
    if len({c['id'] for c in result}) != len(result) or len(result)*2 != REQUEST_LIMIT:
        raise ValueError('Cohort differs from the planned 19 pairs.')
    return result


def prepare(phase, agent, guide, case):
    request = deepcopy(case['final_generation_request'])
    if request['model'] != MODEL:
        raise ValueError('Model differs from the original comparison.')
    request.update(tool_choice='none', tools=agent._tool_specs(), max_completion_tokens=1500)
    request['messages'] = guide(request['messages'],case['executed_tool_calls'])
    digest = sha256(json.dumps(request,sort_keys=True).encode()).hexdigest()
    stem = f"{phase}-{case['id']}"
    return request, dict(phase=phase, case=case['id'], request_sha256=digest), stem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=STAGES)
    parser.add_argument('--approved-live',action='store_true')
    args = parser.parse_args()
    load_dotenv(ROOT / '.env')
    if args.phase == 'baseline':
        archive = RUN_DIR / 'before-source.zip'
        with ZipFile(archive) as z:
            if 'llm.py' not in z.namelist() or 'tool_calling.py' not in z.namelist():
                raise ValueError('Missing baseline application snapshot.')
        sys.path.insert(0,str(archive))
    from llm import narrative_followup_messages
    from tool_calling import ComplaintToolAgent
    agent = ComplaintToolAgent.__new__(ComplaintToolAgent)
    cohort = cases()
    prepared = [prepare(args.phase,agent,narrative_followup_messages,c) for c in cohort]
    if not args.approved_live:
        print(json.dumps([meta for _,meta,_ in prepared],indent=2))
        return
    plan = json.loads((RUN_DIR / f'{args.phase}-plan.json').read_text())
    if plan != [meta for _,meta,_ in prepared]:
        raise SystemExit('Live requests differ from the reviewed offline plan.')
    client = OpenAI(base_url='https://api.openai.com/v1',timeout=60,max_retries=0)
    for case,(request,meta,stem) in zip(cohort,prepared):
        dest = RUN_DIR / (stem + '.json')
        if dest.exists():
            prior = json.loads(dest.read_text())
            if prior.get('request_sha256') != meta['request_sha256'] or 'usage' not in prior:
                raise SystemExit('Saved attempt failed or differs from frozen request.')
            continue
        # One exclusive slot per condition and question. A failed or interrupted attempt stays spent.
        with (RUN_DIR / ('attempt-' + stem + '.json')).open('x') as f:
            json.dump(meta,f)
        start = monotonic()
        try:
            response = client.chat.completions.create(**request)
            raw = response.choices[0].message.content or ''
            displayed, failures = agent._validate_answer(raw,case['executed_tool_calls'],question=case['user_input'])
            meta.update(raw=raw, displayed=displayed, errors=failures, usage=response.usage.model_dump(),
                        finish_reason=response.choices[0].finish_reason)
        except Exception as exc:
            meta.update(error=type(exc).__name__,status=getattr(exc,'status_code',None))
        meta['elapsed_seconds'] = round(monotonic()-start,3)
        with dest.open('x') as f:
            json.dump(meta,f,ensure_ascii=False,indent=2)
        if 'error' in meta:
            raise SystemExit(f"Stopped: {meta['error']}, HTTP {meta['status']}")
        print(stem,flush=True)


if __name__ == '__main__':
    main()

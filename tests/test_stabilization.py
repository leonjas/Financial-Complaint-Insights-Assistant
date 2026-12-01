"""Deterministic answer-contract checks. These tests do not grade a model."""
import json
import sys
from zipfile import ZipFile

import pytest

from llm import EXCERPT_ERROR, INSUFFICIENT_NARRATIVES, render_source_excerpts
from tool_calling import ComplaintToolAgent
from test_application_safeguards import scripted_routing_turn, routing_scope, routing_rag_result
from evaluation.stabilization.compare import SCENARIOS
from evaluation.studies.stabilization import compare, replay


SCENARIOS_BY_ID = {s['id']: s for s in json.loads(SCENARIOS.read_text())}


@pytest.mark.parametrize('state', ['Missing', 'Invalid', 'Incomplete'])
def test_before_replay_stops_on_unavailable_snapshot(tmp_path, monkeypatch, capsys, state):
    archive = tmp_path / 'before-source.zip'
    if state == 'Invalid':
        archive.write_bytes(b'not a ZIP')
    elif state == 'Incomplete':
        with ZipFile(archive, 'w') as snapshot:
            snapshot.writestr('llm.py', '')
    monkeypatch.setattr(compare, 'OUTPUT', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['replay', 'before'])
    with pytest.raises(SystemExit, match=f'{state} historical stabilization snapshot') as error:
        replay.main()
    assert str(archive) in str(error.value)
    assert capsys.readouterr().out == ''


def selection(pairs):
    return 'SOURCE_EXCERPTS\n' + json.dumps([{'id': k, 'quote': v} for k, v in pairs])


@pytest.mark.parametrize('case', SCENARIOS_BY_ID.values(), ids=SCENARIOS_BY_ID)
def test_review_fixture_selection_through_chat(case):
    scope = routing_scope()
    result = routing_rag_result(scope)
    result['rows'] = [dict(complaint_id=k, excerpt=v, citable=True) for k, v in case['sources'].items()]
    pairs = [(k, case['sources'][k]) for k in case['expected']]
    output, requests, executed = scripted_routing_turn(case['question'],
        [('retrieve_complaint_narratives', {'question':case['question'], **scope})],
        {'retrieve_complaint_narratives':result}, selection(pairs))
    assert not output['validation_errors'] and output['citation_repair'] is None
    assert len(executed) == 1 and len(requests) == 2
    answer = output['final_answer']
    for cid in case['sources']:
        assert (f'#{cid}' in answer) == (cid in case['expected'])
    if not pairs:
        assert answer == INSUFFICIENT_NARRATIVES
    assert 'SOURCE_EXCERPTS' not in answer


@pytest.mark.parametrize('reply', [
    selection([('810010','The issuer mailed the check.')]),
    selection([('810012','I paid on time.')]),
    selection([('810010','I paid on time.'), ('810010','They waived my fee.')]),
    'SOURCE_EXCERPTS\ninvalid', 'SOURCE_EXCERPTS\n{}',
    'SOURCE_EXCERPTS\n[] extra claims', 'SOURCE_EXCERPTS\n[{"id":"810010"}]',
])
def test_unsupported_passage_rejected_as_a_whole(reply):
    agent = ComplaintToolAgent.__new__(ComplaintToolAgent)
    rows = [dict(complaint_id='810010', excerpt='I paid on time.')]
    answer, errors = agent._validate_answer(reply, [dict(tool_name='retrieve_complaint_narratives',
                                                        result=dict(status='ok',rows=rows))])
    assert errors == [EXCERPT_ERROR] and 'SOURCE_EXCERPTS' not in answer


def test_quote_is_verified_against_delivered_excerpt_only_and_is_displayed_literally():
    row = dict(complaint_id='810010', excerpt='My [link](url)\n was not a *refund*.',
               narrative='Extra omitted text', citable=True)
    answer = render_source_excerpts(selection([('810010','My [link](url) was not a *refund*.')]), [row])
    assert r'\[link\]\(url\)' in answer and r'\*refund\*' in answer
    for rows, text in (([row], 'Extra omitted text'), ([dict(row,citable=False)], 'My [link](url)')):
        with pytest.raises(ValueError):
            render_source_excerpts(selection([('810010',text)]), rows)


def test_abstention_keeps_scoped_sql_statistics_and_scope_mismatch_fails():
    agent = ComplaintToolAgent.__new__(ComplaintToolAgent)
    rag = dict(tool_name='retrieve_complaint_narratives',result=dict(rows=[
        dict(complaint_id='810010',excerpt='A charge.')],evidence_scope={'company':['A']}))
    sql = dict(tool_name='get_complaint_count',result=dict(count=17,population_analysis=True,evidence_scope={'company':['A']}))
    answer, errors = agent._validate_answer(selection([]), [sql,rag])
    assert not errors and '17' in answer and INSUFFICIENT_NARRATIVES in answer
    sql['result']['evidence_scope'] = {'company':['B']}
    _, errors = agent._validate_answer(selection([]), [sql,rag])
    assert errors and 'scope' in errors[0]


def test_malformed_wrapped_excerpt_with_otherwise_valid_citation_fails_closed():
    answer = 'Here is the result.\nSOURCE_EXCERPTS\n[]\nA claim (#810010).'
    with pytest.raises(ValueError):
        render_source_excerpts(answer, [dict(complaint_id='810010',excerpt='A charge.')])


@pytest.mark.parametrize('response, expected, error', [
    (selection([]), INSUFFICIENT_NARRATIVES, None),
    (selection([('1111111','A fee dispute.')]), '“A fee dispute.” (#1111111)', None),
    (selection([('1111111','The fee was reversed.')]), EXCERPT_ERROR, 'unsupported_excerpt'),
])
def test_direct_rag_focused_response(monkeypatch, response, expected, error):
    from types import SimpleNamespace
    from rag import ComplaintRAG
    rag = ComplaintRAG.__new__(ComplaintRAG)
    rag.top_k = 5
    source = SimpleNamespace(complaint_id='1111111',date_received='2025-08-01',company='Bank',
        product='Credit card',issue='Fees',sub_issue='',excerpt='A fee dispute.',excerpt_start=0,
        excerpt_end=14,citable=True,narrative='A fee dispute.',score=1,distance=0)
    monkeypatch.setattr(rag,'search',lambda *args,**kwargs:([source],[]))
    rag.llm = SimpleNamespace(answer_with_evidence=lambda **kwargs:dict(answer=response,usage={}))
    result = rag.answer_question('What happened to the fee?')
    assert expected in result['answer'] and result['validation_error'] == error


def test_repair_can_return_an_explicit_abstention():
    from test_application_safeguards import citation_repair_agent, Message
    agent, requests, _, _ = citation_repair_agent(Message(content=selection([])))
    result = agent.ask('What happened when the fee was reversed?')
    assert result['final_answer'] == INSUFFICIENT_NARRATIVES and not result['validation_errors']
    assert result['citation_repair']['status'] == 'succeeded' and len(requests) == 3

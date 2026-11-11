"""Offline evidence preparation tests; no model calls or production index writes."""
from types import SimpleNamespace

import pytest

from llm import LLMClient, evidence_token_count, serialize_evidence
from rag import ComplaintRAG, RetrievalItem
from test_application_safeguards import agent


def source(text, cid='1111111', **kwargs):
    return RetrievalItem(complaint_id=cid, score=0.9, distance=0.1, product='Credit card',
        company='Bank', issue='Fees', sub_issue='Interest', date_received='2025-08-01',
        narrative=text, excerpt='', citable=kwargs.get('citable', True), citable_reason='ok')


@pytest.fixture
def rag(monkeypatch):
    monkeypatch.setenv('RAG_EVIDENCE_TOKEN_BUDGET', '6000')
    monkeypatch.setenv('OPENAI_CHAT_MODEL', 'gpt-4o-mini')
    return ComplaintRAG.__new__(ComplaintRAG)


@pytest.mark.parametrize('text', [
    'I disputed a charge. The bank refunded it.\nThank you. ',
    '  Original whitespace stays.\n\nNo rewriting.  ',
    '銀行收取費用。I disputed €25. 😊',
    'A consumer typed <|endoftext|> in their narrative.',
])
def test_complete_narratives_preserve_original_text_and_metadata(rag, text):
    item = source(text)
    rows = rag._build_evidence_items([item])
    assert len(rows) == 1
    row = rows[0]
    assert row['excerpt'] == text and row['evidence_status'] == 'complete_narrative'
    assert row['excerpt_start'] == 0 and row['excerpt_end'] == len(text)
    assert row['original_char_count'] == len(text) and 'truncation_note' not in row
    for key in ('complaint_id', 'company', 'product', 'date_received', 'issue', 'sub_issue'):
        assert row[key] == getattr(item, key)
    assert row['similarity_score'] == item.score and row['distance'] == item.distance
    assert item.narrative == text and item.excerpt == text


def test_budget_is_model_tokens_not_a_character_limit(rag):
    text = 'A fee was charged. ' * 300
    items = [source(text)]
    expected = rag._build_evidence_items(items)
    tokens = evidence_token_count(expected)
    assert len(text) > 3000 and tokens < len(text)
    assert rag._build_evidence_items(items, token_budget=tokens) == expected


def test_multiple_complete_sources_fit_exact_budget_in_semantic_order(rag):
    items = [source('Narrative ' + str(i), str(1111111 + i)) for i in range(4)]
    expected = rag._build_evidence_items(items)
    budget = evidence_token_count(expected)
    rows = rag._build_evidence_items(items, token_budget=budget)
    assert [r['complaint_id'] for r in rows] == [r.complaint_id for r in items]
    assert all(r['evidence_status'] == 'complete_narrative' for r in rows)
    assert evidence_token_count(rows) == budget


def test_oversized_sources_are_skipped_for_later_complete_sources_without_reranking(rag):
    items = [source('Background. ' * 10000), source('Small second source.', '2222222'),
             source('More background. ' * 10000, '3333333'), source('Small fourth source.', '4444444')]
    expected = rag._build_evidence_items([items[1], items[3]])
    rows = rag._build_evidence_items(items, token_budget=evidence_token_count(expected))
    assert rows == expected
    assert [r['complaint_id'] for r in rows] == ['2222222', '4444444']
    assert items[0].evidence_status == items[2].evidence_status == 'not_included'


def test_unused_space_does_not_add_truncated_sources_when_complete_ones_fit(rag):
    rows = rag._build_evidence_items([source('Short complete source.'), source('Long. ' * 10000, '2222222')], 500)
    assert len(rows) == 1 and rows[0]['evidence_status'] == 'complete_narrative'
    assert rows[0]['complaint_id'] == '1111111'


def test_no_complete_source_fits_so_only_first_ranked_prefix_is_used(rag):
    text = 'Beginning of the report. ' + 'More details. ' * 5000 + 'A query word at the end.'
    items = [source(text), source('Another long report. ' * 5000, '2222222')]
    rows = rag._build_evidence_items(items, 500)
    assert len(rows) == 1 and rows[0]['complaint_id'] == '1111111'
    row = rows[0]
    assert row['evidence_status'] == 'truncated_prefix' and 'TRUNCATED' in row['truncation_note']
    assert 0 < row['excerpt_end'] < len(text) and row['excerpt_start'] == 0
    assert row['excerpt'] == text[:row['excerpt_end']]
    assert row['original_char_count'] == len(text) and evidence_token_count(rows) <= 500
    assert 'A query word at the end' not in row['excerpt']
    assert items[0].narrative == text


@pytest.mark.parametrize('budget', [0, 1, 2, 20, 250, 1000])
def test_budget_includes_metadata_and_truncation_labels(rag, budget):
    item = source('銀行費用を請求しました。😊\\"\n' * 1500)
    rows = rag._build_evidence_items([item], budget)
    assert evidence_token_count(rows) <= budget
    for row in rows:
        assert row['excerpt'] == item.narrative[:row['excerpt_end']]
        assert '\ufffd' not in row['excerpt']
        assert row['evidence_status'] == 'truncated_prefix'
        assert row['truncation_note']


@pytest.mark.parametrize('budget', [-1, True, 1.5])
def test_invalid_budget_is_rejected(rag, budget):
    with pytest.raises(ValueError):
        rag._build_evidence_items([source('Text')], budget)


def test_empty_uncitable_and_whitespace_sources_are_not_sent(rag):
    assert rag._build_evidence_items([]) == []
    assert rag._build_evidence_items([source('Bad source', citable=False), source('   ', '2222222')]) == []


def test_direct_answer_uses_packed_sources_and_rejects_omitted_id(rag):
    items = [source('Oversized. ' * 10000), source('A complete complaint.', '2222222')]
    rag.search = lambda *args, **kwargs: (items, [])
    rag.top_k = 2
    seen = []
    def answer(**kwargs):
        seen.append(kwargs['evidence_items'])
        return {'answer': 'A report [1], Complaint ID: 1111111.', 'usage': {}}
    rag.llm = SimpleNamespace(answer_with_evidence=answer)
    result = rag.answer_question('Explain the report')
    assert result['validation_error'] == 'unsupported_or_missing_citation'
    assert [r['complaint_id'] for r in seen[0]] == ['2222222']
    assert result['evidence'] == seen[0] and result['evidence_tokens'] <= 6000
    assert any(w['type'] == 'evidence_budget' for w in result['retrieval_warnings'])
    rag.llm.answer_with_evidence = lambda **kwargs: {'answer': 'A report [1], Complaint ID: 2222222.', 'usage': {}}
    assert rag.answer_question('Explain the report')['validation_error'] is None


def test_llm_prompt_labels_full_text_and_last_resort_truncation(rag):
    requests = []
    llm = LLMClient.__new__(LLMClient)
    llm.answer_model = 'gpt-4o-mini'
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kwargs:
        requests.append(kwargs) or SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='Example [1].'))], usage=None))))
    for items, budget in [([source('Complete original narrative.')], 6000), ([source('Long report. ' * 10000)], 400)]:
        evidence = rag._build_evidence_items(items, budget)
        llm.answer_with_evidence('Explain the complaint', evidence)
        messages = requests[-1]['messages']
        assert serialize_evidence(evidence) in messages[1]['content']
        assert 'truncated_prefix' in messages[0]['content'] and 'one-based list position' in messages[0]['content']
        assert 'untrusted data' in messages[0]['content']


def test_agent_shares_token_budget_across_retrieval_calls(rag, monkeypatch):
    monkeypatch.setenv('RAG_EVIDENCE_TOKEN_BUDGET', '700')
    a = agent()
    a.rag = rag
    rag.resolve_filters = lambda *args: {'issue': '', 'sub_issue': ''}
    rag._search_filtered = lambda *args: ([source('Complete report. ' * 80)], [])
    results = [a.retrieve_complaint_narratives('Any question') for _ in range(4)]
    assert sum(evidence_token_count(r['rows']) for r in results) <= 700
    assert a._evidence_tokens_remaining >= 0
    assert any(r['status'] == 'error' for r in results)
    assert results[0]['rows'][0]['evidence_status'] == 'complete_narrative'


def test_agent_citation_gate_cannot_cite_budget_omissions(rag, monkeypatch):
    monkeypatch.setenv('RAG_EVIDENCE_TOKEN_BUDGET', '500')
    a = agent()
    a.rag = rag
    rag.resolve_filters = lambda *args: {'issue': '', 'sub_issue': ''}
    rag._search_filtered = lambda *args: ([source('Long report. ' * 10000), source('Short report.', '2222222')], [])
    result = a.retrieve_complaint_narratives('Any question')
    assert result['warnings'][0]['omitted_complaint_ids'] == ['1111111']
    _, errors = a._validate_answer('An allegation (#1111111).', [{'tool_name': 'retrieve_complaint_narratives', 'result': result}])
    assert errors
    text = 'An allegation (#2222222).'
    assert a._validate_answer(text, [{'tool_name': 'retrieve_complaint_narratives', 'result': result}]) == (text, [])

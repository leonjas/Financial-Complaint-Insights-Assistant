import json
import pytest

from llm import EXCERPT_ERROR, INSUFFICIENT_NARRATIVES, PARTIAL_EVIDENCE, render_source_excerpts
from test_application_safeguards import routing_rag_result, routing_scope, scripted_routing_turn
from tool_calling import ComplaintToolAgent


ROWS = [
    dict(complaint_id='810101', excerpt='I returned the card. The fee still appeared on my statement.'),
    dict(complaint_id='810102', excerpt='I thought about returning the card. The issuer waived my fee.'),
]


def render(payload, rows=ROWS):
    return render_source_excerpts('SOURCE_EXCERPTS\n' + json.dumps(payload), rows)


def matrix(first, second):
    return dict(conditions=['actually returned the card', 'fee still billed afterward'],
                candidates=[dict(id='810101', support=first), dict(id='810102', support=second)])


def test_focused_requires_all_conditions_in_one_account_and_renders_source_sentences():
    result = render(matrix(['returned the card', 'still appeared'], [None, None]))
    assert 'I returned the card.' in result and 'The fee still appeared on my statement.' in result
    assert '#810102' not in result
    assert render(matrix(['returned the card', None], [None, 'waived my fee'])) == INSUFFICIENT_NARRATIVES


@pytest.mark.parametrize('edit', ['wrong_source','missing_row','duplicate','bad_support','wrong_length'])
def test_incomplete_or_unverifiable_focused_matrix_fails_closed(edit):
    payload = matrix(['returned the card','still appeared'],[None,None])
    if edit=='wrong_source': payload['candidates'][0]['support'][0]='waived my fee'
    if edit=='missing_row': payload['candidates'].pop()
    if edit=='duplicate': payload['candidates'][1]['id']='810101'
    if edit=='bad_support': payload['candidates'][0]['support']=None
    if edit=='wrong_length': payload['candidates'][0]['support'].pop()
    with pytest.raises(ValueError,match=EXCERPT_ERROR): render(payload)


@pytest.mark.parametrize('bad', [None, {'id':'999999','anchor':'wrong ID'},
                                {'id':'810101','anchor':'changed words'},
                                {'id':'810102','anchor':'issuer','claim':'unverified explanation'}])
def test_only_valid_independent_findings_displayed(bad):
    result = render([dict(id='810101',anchor='still appeared'),bad,dict(id='810102',anchor='waived my fee')])
    assert 'The fee still appeared on my statement.' in result and 'The issuer waived my fee.' in result
    assert PARTIAL_EVIDENCE in result and 'unverified explanation' not in result


def test_cannot_stitch_anchors_or_resolve_an_ambiguous_anchor():
    rows=[dict(complaint_id='810101',excerpt='The issuer called. The issuer wrote.')]
    for anchor in ['The issuer', 'called. The issuer wrote', 'called ... wrote']:
        with pytest.raises(ValueError): render([dict(id='810101',anchor=anchor)],rows)


def test_failed_cancellation_displays_requested_action_and_merchant_outcome_from_its_owner():
    question = ('Find complaints where the customer requested cancellation, '
                'but the merchant did not cancel the subscription and continued charging.')
    request = 'I asked the merchant to cancel my subscription.'
    outcome = 'The merchant did not cancel it and kept charging me for two months.'
    rows = [dict(complaint_id='810101', excerpt=f'I checked my mail. {request} {outcome} My card later expired.'),
            dict(complaint_id='810102', excerpt='I canceled the subscription but the shop kept billing me.')]
    picks = [dict(id='810101', anchor='asked the merchant', end_anchor='kept charging me'),
             dict(id='810102', anchor='canceled the subscription', end_anchor='did not cancel it')]
    answer = render_source_excerpts('SOURCE_EXCERPTS\n' + json.dumps(picks), rows, question)
    assert f'“{request} {outcome}” (#810101)' in answer and PARTIAL_EVIDENCE in answer
    assert '#810102' not in answer and 'mail' not in answer and 'expired' not in answer
    # Without an explicit second selection, adjacent text is never added by default.
    single = render([dict(id='810101', anchor='asked the merchant')], rows)
    assert request in single and outcome not in single


def test_paired_source_sentences_preserve_distinct_actors_negation_and_uncertainty_in_combined_answer():
    first = 'I asked the issuer to investigate the duplicate debit.'
    second = 'The merchant said a refund might arrive, but it had not posted.'
    scope = {'company': ['a']}
    rows = [dict(complaint_id='810101', excerpt=f'{first} {second} I later moved.')]
    calls = [dict(tool_name='get_complaint_count', result=dict(count=19, population_analysis=True, evidence_scope=scope)),
             dict(tool_name='retrieve_complaint_narratives', result=dict(rows=rows, evidence_scope=scope))]
    draft = 'SOURCE_EXCERPTS\n' + json.dumps([dict(id='810101', anchor='asked the issuer', end_anchor='a refund might')])
    answer, errors = ComplaintToolAgent.__new__(ComplaintToolAgent)._validate_answer(
        draft, calls, 'How many complaints were there? Show an example of what the issuer was asked and what the merchant said.')
    assert not errors and '19' in answer and f'“{first} {second}” (#810101)' in answer
    assert 'later moved' not in answer


@pytest.mark.parametrize('texts,start,end', [
    (['I called first. They wrote later.'], 'wrote later', 'called first'),
    (['I called first. A week passed. They wrote later.'], 'called first', 'wrote later'),
    (['I called first.', 'They wrote later.'], 'called first', 'wrote later'),
    (['I called first. They wrote later.'], 'called', 'first'),
    (['I called first. They wrote later. I called again.'], 'called', 'wrote later'),
    (['I called first. They wrote later.'], 'called first', None),
    (['I called first. They wrote ' + 'much ' * 100 + 'later.'], 'called first', 'later'),
])
def test_invalid_paired_selection_is_withheld_as_a_whole(texts, start, end):
    rows = [dict(complaint_id='810101', excerpt=t) for t in texts]
    with pytest.raises(ValueError, match=EXCERPT_ERROR):
        render([dict(id='810101', anchor=start, end_anchor=end)], rows)


def test_non_citable_and_omitted_evidence_cannot_contribute():
    rows=[ROWS[0],dict(ROWS[1],citable=False)]
    result = render([dict(id='810101',anchor='still appeared'), dict(id='810102',anchor='waived my fee')],rows)
    assert PARTIAL_EVIDENCE in result and '#810102' not in result


def test_combined_answer_selects_only_delivered_numbered_sentences():
    from test_application_safeguards import routing_sql_result
    from test_full_narrative_evidence import source
    from rag import ComplaintRAG

    scope = routing_scope()
    sql = routing_sql_result(scope, 'query_complaints')
    rag = routing_rag_result(scope)
    text = 'I called about the card. \n\nThe bank refused to send written terms. I could only get them by phone.'
    rag['rows'] = ComplaintRAG.__new__(ComplaintRAG)._build_evidence_items([source(text)])
    question = 'How many complaints were there, and what difficulties did people describe?'
    draft = 'An unsupported preface.\nSOURCE_EXCERPTS\n' + json.dumps([
        dict(id='1111111', sentences=[2, 3]), dict(id='9999999', sentences=[1])])
    result, requests, _ = scripted_routing_turn(question, [
        ('query_complaints', dict(question=question)), ('retrieve_complaint_narratives', dict(scope, question=question))
    ], {'query_complaints': sql, 'retrieve_complaint_narratives': rag}, draft)
    tool_msg = [m for m in requests[-1]['messages'] if m['role'] == 'tool'][-1]
    wire = json.loads(tool_msg['content'])['rows'][0]
    assert 'excerpt' not in wire and ''.join(wire['numbered_sentences'].values()) == text
    assert wire['numbered_sentences']['2'].strip() == 'The bank refused to send written terms.'
    assert result['tool_calls'][-1]['result']['rows'][0]['excerpt'] == text
    answer = result['final_answer']
    assert '**3**' in answer and '“The bank refused to send written terms. I could only get them by phone.” (#1111111)' in answer
    assert not result['validation_errors'] and PARTIAL_EVIDENCE in answer
    assert 'preface' not in answer and '#9999999' not in answer


@pytest.mark.parametrize('selection', [[], [0], [-1], [True], ['1'], [4], [1, 3], [2, 1], [1, 1], [1, 2, 3]])
def test_invalid_sentence_numbers_fail_closed(selection):
    rows = [dict(ROWS[0], evidence_format='numbered_sentences')]
    with pytest.raises(ValueError, match=EXCERPT_ERROR):
        render([dict(id='810101', sentences=selection)], rows)


@pytest.mark.parametrize('question', [
    'How many credit-card complaints were recorded in July 2025, and what difficulties did customers describe? Give three cited examples.',
    'What problems are consumers reporting in those complaints?',
    'Describe the difficulties customers faced.',
])
def test_broad_selections_are_separate_source_owned_quotes(question):
    rows = [dict(ROWS[0], evidence_format='numbered_sentences',
                 excerpt='My card was declined. I called twice. The bank could not verify my identity. A code never came.'),
            dict(ROWS[1], evidence_format='numbered_sentences')]
    draft = 'SOURCE_EXCERPTS\n' + json.dumps([dict(id='810101', sentences=[1, 3, 4]),
                                             dict(id='810102', sentences=[1, 3])])
    answer = render_source_excerpts(draft, rows, question)
    assert '- “My card was declined.” · “The bank could not verify my identity.” · “A code never came.” (#810101)' in answer
    assert 'I called twice' not in answer and '#810102' not in answer and PARTIAL_EVIDENCE in answer


@pytest.mark.parametrize('month,issuer,label', [
    ('August', 'Chase', 'JPMORGAN CHASE & CO.'),
    ('July', 'Example Bank', 'EXAMPLE BANK'),
])
def test_company_count_and_one_customer_example(month, issuer, label):
    question = f'How many of those {month} complaints were about {issuer}? What did one customer say happened?'
    scope = {'company': [label.casefold()]}
    row = dict(complaint_id='810101', company=label, evidence_format='numbered_sentences',
               excerpt='I requested a card. I called for help. I waited. I received an address alert. I had not requested a change.')
    calls = [dict(tool_name='get_complaint_count', result=dict(count=12, population_analysis=True, evidence_scope=scope)),
             dict(tool_name='retrieve_complaint_narratives', result=dict(rows=[row], evidence_scope=scope))]
    draft = 'SOURCE_EXCERPTS\n' + json.dumps([dict(id='810101', sentences=[2, 4, 5])])
    answer, errors = ComplaintToolAgent.__new__(ComplaintToolAgent)._validate_answer(draft, calls, question)
    assert not errors and '**12**' in answer
    assert '“I called for help.” · “I received an address alert.” · “I had not requested a change.” (#810101)' in answer


@pytest.mark.parametrize('question', [
    'How many of those August complaints were about Chase after refunds were promised? What did one customer say happened?',
    'How many of those August complaints were about Chase? What did one customer say happened after canceling?',
    'How many of those August complaints were about Another Bank? What did one customer say happened?',
])
def test_one_customer_followup_preserves_scenario_and_issuer_constraints(question):
    row = dict(ROWS[0], company='JPMORGAN CHASE & CO.', evidence_format='numbered_sentences',
               excerpt='I requested a refund. A week passed. A different purchase was refunded.')
    draft = 'SOURCE_EXCERPTS\n' + json.dumps([dict(id='810101', sentences=[1, 3])])
    with pytest.raises(ValueError, match=EXCERPT_ERROR):
        render_source_excerpts(draft, [row], question)


@pytest.mark.parametrize('question', [
    'What difficulties did customers describe after canceling a subscription?',
    'How many complaints concerned promised refunds, and what difficulties did customers describe?',
    'What difficulties did customers describe? Give examples where the payment posted before the fee.',
    'Has anyone complained about still being charged after canceling a subscription?',
])
def test_extra_scenario_conditions_keep_nonconsecutive_sentences_withheld(question):
    row = dict(ROWS[0], evidence_format='numbered_sentences',
               excerpt='I canceled my subscription. It ended successfully. I was charged for a different service.')
    draft = 'SOURCE_EXCERPTS\n' + json.dumps([dict(id='810101', sentences=[1, 3])])
    with pytest.raises(ValueError, match=EXCERPT_ERROR):
        render_source_excerpts(draft, [row], question)


@pytest.mark.parametrize('bad', [
    [0, 3], [True, 3], [1, '3'], [1, 1, 3], [3, 1], [1, 6], [1, 2, 3, 4, 5],
])
def test_broad_invalid_groups_do_not_hide_other_sources(bad):
    rows = [dict(row, evidence_format='numbered_sentences',
                 excerpt='My card stopped working. I called. I could not make a payment. I wrote. I got a reply.')
            for row in ROWS]
    draft = 'SOURCE_EXCERPTS\n' + json.dumps([dict(id='810101', sentences=bad), dict(id='810102', sentences=[1, 3])])
    answer = render_source_excerpts(draft, rows, 'What difficulties did people describe?')
    assert '#810102' in answer and '#810101' not in answer and PARTIAL_EVIDENCE in answer


def test_broad_groups_require_complete_unambiguous_citable_sentences_within_budget():
    row = dict(ROWS[0], evidence_format='numbered_sentences', excerpt='The bank called. I wrote. They kept the fee.')
    draft = 'SOURCE_EXCERPTS\n' + json.dumps([dict(id='810101', sentences=[1, 3])])
    for evidence in ([dict(row, citable=False)], [dict(row, evidence_status='truncated_prefix')],
                     [dict(row, complaint_id='810102')], [dict(row, evidence_format='plain')],
                     [row, dict(row, excerpt='The bank called. I wrote. They waived the fee.')],
                     [dict(row, excerpt='The bank called. I wrote. ' + 'word ' * 98 + 'end.')]):
        with pytest.raises(ValueError, match=EXCERPT_ERROR):
            render_source_excerpts(draft, evidence, 'What difficulties did people describe?')


def test_numbered_evidence_excludes_partial_uncitable_ambiguous_and_historical_references():
    row = dict(ROWS[0], evidence_format='numbered_sentences')
    item = dict(id='810101', sentences=[2])
    for rows in ([dict(row, evidence_status='truncated_prefix')], [dict(row, citable=False)],
                 [row, dict(row, excerpt='I kept the card. I received a refund.')], ROWS):
        with pytest.raises(ValueError, match=EXCERPT_ERROR):
            render([item], rows)
    with pytest.raises(ValueError, match=EXCERPT_ERROR):
        render([dict(item, sentences=[1, 2])], [dict(row, excerpt='I wrote. ' + 'fee ' * 101)])
    assert 'I returned the card.' in render([dict(item, sentences=[1])], [dict(row, evidence_status='truncated_prefix')])


def test_numbered_selection_retains_billing_timing_check_and_abstention():
    row = dict(complaint_id='810101', excerpt='My subscription renewed. I canceled it after seeing that charge.',
               evidence_format='numbered_sentences')
    draft = 'SOURCE_EXCERPTS\n' + json.dumps([dict(id='810101', sentences=[1, 2])])
    answer = render_source_excerpts(draft, [row], BILLING_QUESTION)
    assert '#810101' not in answer and 'do not clearly establish' in answer
    assert render_source_excerpts('SOURCE_EXCERPTS\n[]', [row], BILLING_QUESTION) == INSUFFICIENT_NARRATIVES


def test_sql_and_partial_narrative_findings_keep_verified_scope():
    agent=ComplaintToolAgent.__new__(ComplaintToolAgent)
    scope={'company':['A']}
    calls=[dict(tool_name='get_complaint_count',result=dict(count=19,population_analysis=True,evidence_scope=scope)),
           dict(tool_name='retrieve_complaint_narratives',result=dict(rows=ROWS,evidence_scope=scope))]
    response='SOURCE_EXCERPTS\n'+json.dumps([dict(id='810101',anchor='still appeared'),dict(id='810102',anchor='wrong')])
    answer,errors=agent._validate_answer(response,calls)
    assert not errors and '19' in answer and PARTIAL_EVIDENCE in answer and '#810101' in answer
    calls[1]['result']['evidence_scope']={'company':['B']}
    answer,errors=agent._validate_answer(response,calls)
    assert errors and '#810101' not in answer


def test_standalone_retrieval_preserves_original_when_model_appends_looser_alternatives():
    question='What happened when the merchant actually issued a refund?'
    scope=routing_scope()
    result,_,executed=scripted_routing_turn(question,
        [('retrieve_complaint_narratives',dict(scope,question=question+' Also include promised refunds.'))],
        {'retrieve_complaint_narratives':routing_rag_result(scope)},'An example #1111111.')
    assert executed[0][1]['question']==question
    assert result['tool_calls'][0]['arguments']['question']==question


def test_chat_instructs_focused_quote_selection_and_accepts_scoped_plain_abstention():
    scope = routing_scope()
    output, requests, _ = scripted_routing_turn(
        'Was the promised fee waiver completed?',
        [('retrieve_complaint_narratives', dict(scope, question='Was the fee waived?'))],
        {'retrieve_complaint_narratives': routing_rag_result(scope)}, INSUFFICIENT_NARRATIVES)
    guide = requests[-1]['messages'][-1]['content']
    assert 'within one complaint' in guide and 'id and anchor' in guide
    assert 'end_anchor' in guide and 'Omit accounts with missing conditions' in guide
    assert '[]' in guide and 'candidates' not in guide and 'ordinary prose' in guide
    assert output['final_answer'] == INSUFFICIENT_NARRATIVES and not output['validation_errors']
    assert output['citation_repair'] is None


def test_extra_commentary_after_verified_anchors_is_never_displayed():
    reply = 'SOURCE_EXCERPTS\n' + json.dumps([
        dict(id='810101', anchor='still appeared'), dict(id='810102', anchor='waived my fee')])
    result = render_source_excerpts(reply + '\nA refund was guaranteed.', ROWS)
    assert '#810101' in result and '#810102' in result
    assert 'guaranteed' not in result and PARTIAL_EVIDENCE in result


def test_two_named_complaints_cannot_share_an_unsupported_outcome():
    from llm import ATTRIBUTION_ERROR, attributed_prose
    draft = 'The first consumer (#810101) and the second consumer (#810102) both received a waiver.'
    with pytest.raises(ValueError, match=ATTRIBUTION_ERROR):
        attributed_prose(draft, ROWS)


@pytest.mark.parametrize('combined', [False, True])
def test_pooled_footer_does_not_attach_every_id_to_last_example(combined):
    scope = routing_scope()
    rag = dict(tool_name='retrieve_complaint_narratives', result=dict(rows=ROWS, evidence_scope=scope))
    sql = dict(tool_name='get_complaint_count', result=dict(count=19, population_analysis=True, evidence_scope=scope))
    calls = [sql, rag] if combined else [rag]
    agent = ComplaintToolAgent.__new__(ComplaintToolAgent)
    draft = '- I returned the card.\n- The issuer waived my fee.\nSupporting complaints: #810101, #810102'
    answer, errors = agent._validate_answer(draft, calls)
    assert errors and 'waived my fee' not in answer and '#810101' not in answer
    if combined:
        assert '19' in answer
    answer, errors = agent._validate_answer('- I returned the card. #810101\n' + draft, calls)
    assert not errors and 'I returned the card. #810101' in answer and '#810102' not in answer


@pytest.mark.parametrize('label', ['[1, 2]', '[1], [2]', '[810101, 810102]'])
def test_direct_rag_rejects_a_pooled_reference_to_incompatible_accounts(monkeypatch, label):
    from types import SimpleNamespace
    from rag import ComplaintRAG
    rag = ComplaintRAG.__new__(ComplaintRAG)
    rag.top_k = 5
    items = [SimpleNamespace(**row, citable=True, evidence_status='complete_narrative') for row in ROWS]
    monkeypatch.setattr(rag, 'search', lambda *args, **kwargs: (items, []))
    monkeypatch.setattr(rag, '_build_evidence_items', lambda items: ROWS)
    rag.llm = SimpleNamespace(answer_with_evidence=lambda **kwargs: dict(answer='I returned the card. ' + label, usage={}))
    output = rag.answer_question('What happened with the card?')
    assert output['validation_error'] and 'I returned the card.' not in output['answer']


BILLING_QUESTION = ('Show me complaints where a customer says they canceled a subscription and '
                    'the merchant continued charging them afterward. Cite each complaint ID.')


@pytest.mark.parametrize('format_name', ['anchors', 'prose'])
def test_post_cancellation_examples_require_source_timing(format_name):
    # Synthetic equivalents of the two clear cases, the ambiguous renewal, and the reversed sequence.
    rows = [
        dict(complaint_id='901001', excerpt='I canceled the subscription before my trial ended, but the shop kept billing me.'),
        dict(complaint_id='901002', excerpt='Written cancellation was sent before the disputed charges.'),
        dict(complaint_id='901003', excerpt='My card expired months ago. I disputed a renewal and said I canceled all subscriptions.'),
        dict(complaint_id='901004', excerpt='The renewal posted on Tuesday. I cancelled the membership after seeing the charge.'),
    ]
    draft = ('SOURCE_EXCERPTS\n' + json.dumps([dict(id=r['complaint_id'], anchor=r['excerpt']) for r in rows])
             if format_name == 'anchors' else
             '\n'.join('The customer was billed after cancellation. #' + r['complaint_id'] for r in rows))
    call = dict(tool_name='retrieve_complaint_narratives', result=dict(rows=rows))
    answer, errors = ComplaintToolAgent.__new__(ComplaintToolAgent)._validate_answer(draft, [call], BILLING_QUESTION)
    assert not errors and '#901003' not in answer and '#901004' not in answer
    for row in rows[:2]:
        assert f"“{row['excerpt']}” (#{row['complaint_id']})" in answer
    assert PARTIAL_EVIDENCE in answer


def test_temporal_near_misses_and_clipped_negation_cannot_confirm_a_match():
    rows = [dict(complaint_id='901003', excerpt='I am unsure whether charges continued after cancellation.'),
            dict(complaint_id='901004', excerpt='Only the expired card came before the renewal.')]
    question = 'Show subscription charges after cancellation.'
    draft = 'SOURCE_EXCERPTS\n' + json.dumps([dict(id='901003', quote='charges continued after cancellation')])
    answer = render_source_excerpts(draft, rows, question)
    assert 'do not clearly establish' in answer and '#901003' not in answer


def test_one_citation_for_verified_billing_anchor_across_two_sentences():
    first = 'Written cancellation was sent before all disputed charges.'
    second = 'Despite cancellation, charges continued for three months.'
    rows = [dict(complaint_id='901001', excerpt=first + ' ' + second),
            dict(complaint_id='901002', excerpt='I saw an unexpected renewal. I canceled all subscriptions.')]
    draft = 'SOURCE_EXCERPTS\n' + json.dumps([
        dict(id='901001', anchor='disputed charges. Despite cancellation, charges continued'),
        dict(id='901002', anchor='renewal. I canceled all')])
    answer = render_source_excerpts(draft, rows, BILLING_QUESTION)
    assert f'“{first} {second}” (#901001)' in answer and '#901002' not in answer
    assert PARTIAL_EVIDENCE in answer
    with pytest.raises(ValueError, match=EXCERPT_ERROR):
        render_source_excerpts(draft, rows, 'Describe the reported problems.')


@pytest.mark.parametrize('anchor', ['canceled my subscription', 'my subscription. Then the same merchant'])
def test_joint_evidence_requires_an_explicit_later_charge_for_that_subscription(anchor):
    source = 'I canceled my subscription. Then the same merchant billed me again for that subscription.'
    draft = 'SOURCE_EXCERPTS\n' + json.dumps([dict(id='901001', anchor=anchor)])
    answer = render_source_excerpts(draft, [dict(complaint_id='901001', excerpt=source)], BILLING_QUESTION)
    assert f'“{source}” (#901001)' in answer


@pytest.mark.parametrize('excerpts,anchor', [
    (['I canceled my subscription. Then the same merchant billed me for a different subscription.'], 'subscription. Then'),
    (['I might have canceled my subscription. Then the same merchant billed me for that subscription.'], 'subscription. Then'),
    (['I canceled my subscription. My card arrived. Then the same merchant billed me for that subscription.'], 'subscription. Then'),
    (['I canceled my subscription.', 'Then the same merchant billed me for that subscription.'], 'subscription. Then'),
    (['I canceled my subscription. Then the merchant called. I canceled the subscription. Then I called.'], 'subscription. Then'),
])
def test_ambiguous_unrelated_or_disconnected_billing_passages_stay_withheld(excerpts, anchor):
    rows = [dict(complaint_id='901001', excerpt=e) for e in excerpts]
    draft = 'SOURCE_EXCERPTS\n' + json.dumps([dict(id='901001', anchor=anchor)])
    answer, _ = ComplaintToolAgent.__new__(ComplaintToolAgent)._validate_answer(
        draft, [dict(tool_name='retrieve_complaint_narratives', result=dict(rows=rows))], BILLING_QUESTION)
    assert '#901001' not in answer


def test_chase_combined_answer_extracts_source_sentences_and_keeps_verified_sql():
    from test_application_safeguards import routing_sql_result
    scope = routing_scope()
    sql = routing_sql_result(scope, 'query_complaints')
    sql.update(verified_total=488, rows=[dict(complaint_count=488)])
    rag = routing_rag_result(scope)
    rag['rows'] = [
        dict(complaint_id='15374663', citable=True, excerpt='The bank’s login code failed when I tried to pay.'),
        dict(complaint_id='15293102', citable=True, excerpt='My statement was missing while plan fees continued.')]
    question = 'How many credit-card complaints did Chase receive in August 2025? Give two cited examples.'
    picks = [dict(id='15374663', anchor="bank's login code"), dict(id='15293102', anchor='plan fees continued')]
    draft = 'The model guessed 999.\nSOURCE_EXCERPTS\n```json\n' + json.dumps(picks) + '\n```'
    result, requests, _ = scripted_routing_turn(question, [
        ('query_complaints', {'question': question}),
        ('retrieve_complaint_narratives', dict(scope, question=question))],
        {'query_complaints': sql, 'retrieve_complaint_narratives': rag}, draft)
    answer = result['final_answer']
    assert '**488**' in answer and '999' not in answer and not result['validation_errors']
    for row in rag['rows']:
        assert f"“{row['excerpt']}” (#{row['complaint_id']})" in answer
    assert result['citation_repair'] is None and len(requests) == 3

    wrong = 'SOURCE_EXCERPTS\n' + json.dumps([dict(id='15374663', anchor='plan fees continued')])
    withheld, errors = ComplaintToolAgent.__new__(ComplaintToolAgent)._validate_answer(wrong, result['tool_calls'], question)
    assert errors == [EXCERPT_ERROR] and '**488**' in withheld and 'Analysis Details' in withheld
    assert '#15374663' not in withheld and 'plan fees continued' not in withheld


def test_prose_quote_must_belong_to_its_own_source_and_other_findings_survive():
    from llm import attributed_prose
    draft = ('- The consumer said “I returned the card,” according to #810101.\n'
             '- The consumer said “I returned the card” according to #810102.')
    answer = attributed_prose(draft, ROWS)
    assert '“I returned the card”,' in answer and '#810101' in answer
    assert '#810102' not in answer and PARTIAL_EVIDENCE in answer


def test_verified_prose_quote_preserves_scope_and_limitations():
    from llm import attributed_prose
    draft = ('Two records were retrieved.\n\n- One consumer wrote “I returned the card.” #810101'
             '\n\nThese examples cannot establish how often this happened.')
    assert attributed_prose(draft, ROWS) == draft

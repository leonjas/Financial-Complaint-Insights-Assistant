from types import SimpleNamespace

import pytest

from rag import ComplaintRAG


class FakeLLM:
    embedding_model = 'test-embedding'
    def __init__(self): self.last_evidence = None
    def embed_texts(self, texts): return [[0.1,0.2] for _ in texts]
    def answer_with_evidence(self, question, evidence_items):
        self.last_evidence = evidence_items
        return {'answer': 'Supported by Complaint ID 2222222.', 'usage': {'total_tokens': 15}}


def make_rag(tmp_path, monkeypatch, result):
    monkeypatch.setenv('CHROMA_DB_PATH', str(tmp_path/'chroma'))
    collection = SimpleNamespace(query=lambda **kwargs: result)
    client = SimpleNamespace(get_or_create_collection=lambda **kwargs: collection)
    llm = FakeLLM()
    rag = ComplaintRAG(llm_client=llm, chroma_client=client,
                       db_url='postgresql://unused/test', progress=False)
    monkeypatch.setattr(rag, 'ensure_index_ready', lambda: None)
    return rag, llm


def test_missing_metadata_and_id_are_uncitable(tmp_path, monkeypatch):
    result={'ids':[['bad_id','2222222']], 'distances':[[0.8,0.1]],
            'documents':[['bad document','valid document']],
            'metadatas':[[None,{'complaint_id':'2222222'}]]}
    rag,_=make_rag(tmp_path,monkeypatch,result)
    rows,warnings=rag.search('question')
    assert not rows[0].citable and rows[1].citable
    assert {w['type'] for w in warnings} == {'metadata_none','uncitable_result'}


def test_no_citable_evidence_skips_answer_model(tmp_path, monkeypatch):
    result={'ids':[['bad_id']], 'distances':[[0.8]], 'documents':[['bad document']], 'metadatas':[[None]]}
    rag,llm=make_rag(tmp_path,monkeypatch,result)
    answer=rag.answer_question('question')
    assert llm.last_evidence is None
    assert 'insufficient for citable evidence' in answer['answer']


def test_direct_rag_passes_only_valid_evidence(tmp_path, monkeypatch):
    result={'ids':[['bad_id','2222222']], 'distances':[[0.8,0.1]],
            'documents':[['bad document','valid document']],
            'metadatas':[[None,{'complaint_id':'2222222'}]]}
    rag,llm=make_rag(tmp_path,monkeypatch,result)
    rag.answer_question('question')
    assert [row['complaint_id'] for row in llm.last_evidence] == ['2222222']

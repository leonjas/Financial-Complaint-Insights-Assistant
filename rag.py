import argparse
import hashlib
import json
import logging
import math
import os
import re
from datetime import date
from psycopg import sql
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set, Tuple

import chromadb
import pandas as pd

from llm import attributed_prose, cited_complaint_ids, LLMClient, evidence_token_count, render_source_excerpts, EXCERPT_ERROR
from dataset import database_url, dataset_version, project_path, load_narratives, connect_readonly, verified_company_label
from reranking import CohereReranker, RerankUnavailable

logger = logging.getLogger(__name__)



@dataclass
class RetrievalItem:
    complaint_id: str
    score: float
    distance: float
    product: str
    company: str
    issue: str
    sub_issue: str
    date_received: str
    narrative: str
    excerpt: str
    citable: bool
    citable_reason: str
    excerpt_start: int = 0
    excerpt_end: int = 0
    evidence_status: str = 'not_included'


RERANK_CANDIDATE_K = 10
MAX_EVIDENCE_ITEMS = 5


class ComplaintRAG:
    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        chroma_client: Any = None,
        db_url: Optional[str] = None,
        progress: bool = True,
    ) -> None:
        self.db_url = database_url(db_url)
        self.chroma_dir = project_path(os.getenv("CHROMA_DB_PATH", "data/processed/chroma_db"))
        self.collection_name = os.getenv("CHROMA_COLLECTION", "credit_card_complaints")
        self.embed_batch_size = int(os.getenv("EMBED_BATCH_SIZE", "100"))
        self.top_k = int(os.getenv("RAG_TOP_K", "5"))
        self.progress = progress
        if self.embed_batch_size < 1 or not 1 <= self.top_k <= MAX_EVIDENCE_ITEMS:
            raise ValueError("EMBED_BATCH_SIZE must be positive; RAG_TOP_K must be between 1 and 5.")
        self._ready_signature = None

        self.llm = llm_client or LLMClient()
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_client = chroma_client or chromadb.PersistentClient(path=str(self.chroma_dir))

    def _log(self, message: str) -> None:
        if self.progress:
            print(message, flush=True)

    def _is_valid_complaint_id(self, value: Any) -> bool:
        cid = str(value or "").strip()
        return bool(re.fullmatch(r"[0-9]{6,}", cid))

    @property
    def evidence_token_budget(self):
        budget = int(os.getenv('RAG_EVIDENCE_TOKEN_BUDGET', '6000'))
        if budget < 1:
            raise ValueError('RAG_EVIDENCE_TOKEN_BUDGET must be positive.')
        return budget

    def _is_frequency_question(self, question: str) -> bool:
        q = (question or "").lower()
        patterns = [
            r"\bmost common\b",
            r"\bmost frequent\b",
            r"\btop\s+\d+\b",
            r"\bfrequency\b",
            r"\bprevalence\b",
            r"\bhow many\b",
            r"\bwhat percentage\b",
            r"\btrend\b",
        ]
        return any(re.search(p, q) for p in patterns)

    def _get_all_ids(self, collection: Any, page_size: int = 1000) -> Set[str]:
        all_ids: Set[str] = set()
        offset = 0
        while True:
            page = collection.get(limit=page_size, offset=offset, include=[])
            ids = page.get("ids", []) or []
            if not ids:
                break
            all_ids.update(str(i) for i in ids)
            if len(ids) < page_size:
                break
            offset += page_size
        return all_ids

    def _prepare_index_dataframe(self) -> pd.DataFrame:
        df = load_narratives(self.db_url).fillna("")
        df["complaint_id"] = df["Complaint ID"].astype(str).str.strip()
        if not df["complaint_id"].map(self._is_valid_complaint_id).all():
            raise ValueError("Eligible narratives contain invalid complaint IDs.")
        if df["complaint_id"].duplicated().any():
            raise ValueError("Eligible narratives contain duplicate complaint IDs.")
        return df

    @property
    def embedding_model(self) -> str:
        return getattr(self.llm, "embedding_model", os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"))

    def _row_metadata(self, row) -> Dict[str, Any]:
        metadata = {
            "complaint_id": str(row["complaint_id"]),
            "product": str(row.get("Product", "")),
            "sub_product": str(row.get("Sub-product", "")),
            "company": str(row.get("Company", "")),
            "issue": str(row.get("Issue", "")),
            "sub_issue": str(row.get("Sub-issue", "")),
            "date_received": str(row.get("Date received", ""))[:10],
            "embedding_model": self.embedding_model,
        }
        payload = [str(row["Consumer complaint narrative"]), metadata]
        metadata["content_hash"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        # Derived date metadata is excluded from the existing content hash.
        metadata["date_received_day"] = date.fromisoformat(metadata["date_received"]).toordinal()
        return metadata

    def _fingerprint(self, df: pd.DataFrame) -> str:
        hashes = [self._row_metadata(row)["content_hash"] for _, row in df.iterrows()]
        return hashlib.sha256("\n".join(hashes).encode()).hexdigest()

    def ensure_index_ready(self) -> None:
        signature = (dataset_version(self.db_url), self.embedding_model)
        collection = self.chroma_client.get_collection(name=self.collection_name)
        metadata = collection.metadata or {}
        if not metadata.get("ready") or metadata.get("embedding_model") != self.embedding_model or metadata.get("filter_schema") != 1:
            raise RuntimeError("Narrative index is missing, incomplete, or uses a different embedding model. Run python rag.py --index-only.")
        signature += (metadata.get("source_fingerprint"), collection.count())
        if self._ready_signature != signature:
            df = self._prepare_index_dataframe()
            if collection.count() != len(df) or metadata.get("source_fingerprint") != self._fingerprint(df):
                raise RuntimeError("Narrative index does not match PostgreSQL. Run python rag.py --index-only.")
            self._ready_signature = signature

    def _parse_query_result(self, result: Dict[str, Any]) -> Tuple[List[RetrievalItem], List[Dict[str, Any]]]:
        items: List[RetrievalItem] = []
        warnings: List[Dict[str, Any]] = []

        distances = result.get("distances", [[]])[0] if result.get("distances") else []
        docs = result.get("documents", [[]])[0] if result.get("documents") else []
        metadatas = result.get("metadatas", [[]])[0] if result.get("metadatas") else []
        ids = result.get("ids", [[]])[0] if result.get("ids") else []

        n = min(len(distances), len(docs), len(metadatas), len(ids))
        for i in range(n):
            meta = metadatas[i] or {}
            collection_id = str(ids[i] or "")
            meta_complaint_id = str(meta.get("complaint_id", "")).strip()
            complaint_id = meta_complaint_id if meta_complaint_id else collection_id

            if not metadatas[i]:
                warnings.append(
                    {
                        "type": "metadata_none",
                        "collection_id": collection_id,
                        "message": "Retrieved record has no metadata; cannot trust as citable evidence without valid Complaint ID.",
                    }
                )

            is_citable = (self._is_valid_complaint_id(complaint_id)
                          and bool(meta_complaint_id) and meta_complaint_id == collection_id
                          and isinstance(docs[i], str) and bool(docs[i].strip()))
            citable_reason = "ok" if is_citable else "missing_or_inconsistent_source"

            if not is_citable:
                warnings.append(
                    {
                        "type": "uncitable_result",
                        "collection_id": collection_id,
                        "complaint_id": complaint_id,
                        "message": "Retrieved record skipped from citations because Complaint ID is missing or invalid.",
                    }
                )

            dist = float(distances[i])
            score = 1.0 / (1.0 + dist)
            items.append(
                RetrievalItem(
                    complaint_id=complaint_id,
                    score=score,
                    distance=dist,
                    product=str(meta.get("product", "")),
                    company=str(meta.get("company", "")),
                    issue=str(meta.get("issue", "")),
                    sub_issue=str(meta.get("sub_issue", "")),
                    date_received=str(meta.get("date_received", "")),
                    narrative=str(docs[i]),
                    excerpt="",
                    citable=is_citable,
                    citable_reason=citable_reason,
                )
            )

        return items, warnings

    def _build_evidence_items(self, retrieved: List[RetrievalItem], token_budget=None) -> List[Dict[str, Any]]:
        """Pack complete sources in retrieval order; use a prefix only if none fit.

        Budget the serialized evidence, including IDs, metadata and truncation
        labels. Never score words, extract matching sentences, or rerank sources.
        """
        budget = self.evidence_token_budget if token_budget is None else token_budget
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
            raise ValueError('Evidence token budget must be a nonnegative integer.')
        candidates = [r for r in retrieved if r.citable and r.narrative.strip()]
        for source in retrieved:
            source.excerpt = ''
            source.excerpt_start = source.excerpt_end = 0
            source.evidence_status = 'not_included'

        def row(source, text, truncated=False):
            result = {
                'complaint_id': source.complaint_id,
                'date_received': source.date_received,
                'company': source.company,
                'product': source.product,
                'issue': source.issue,
                'sub_issue': source.sub_issue,
                'similarity_score': round(source.score, 4),
                'distance': round(source.distance, 4),
                'citable': True,
                'excerpt': text,
                'evidence_format': 'numbered_sentences',
                'excerpt_start': 0,
                'excerpt_end': len(text),
                'original_char_count': len(source.narrative),
                'evidence_status': 'truncated_prefix' if truncated else 'complete_narrative',
            }
            if truncated:
                result['truncation_note'] = 'TRUNCATED: only the beginning of this narrative is included because no complete retrieved narrative fits the evidence token budget. The remainder was omitted.'
            return result

        evidence = []
        for source in candidates:
            candidate = row(source, source.narrative)
            if evidence_token_count(evidence + [candidate]) <= budget:
                evidence.append(candidate)

        if not evidence and budget:
            for source in candidates:
                # A plain prefix is the sole last-resort truncation policy.
                # Check each proposed prefix including its metadata and label.
                low, high, best = 1, len(source.narrative) - 1, None
                while low <= high:
                    end = (low + high) // 2
                    candidate = row(source, source.narrative[:end], truncated=True)
                    if evidence_token_count([candidate]) <= budget:
                        best = candidate
                        low = end + 1
                    else:
                        high = end - 1
                if best and best['excerpt'].strip():
                    evidence = [best]
                    break

        selected = {r['complaint_id']: r for r in evidence}
        for source in candidates:
            if source.complaint_id in selected:
                prepared = selected[source.complaint_id]
                source.excerpt = prepared['excerpt']
                source.excerpt_end = prepared['excerpt_end']
                source.evidence_status = prepared['evidence_status']
        return evidence

    def build_or_refresh_index(self, dry_run: bool = False) -> Dict[str, Any]:
        source_revision = dataset_version(self.db_url)
        df = self._prepare_index_dataframe()
        if dataset_version(self.db_url) != source_revision:
            raise RuntimeError("Dataset changed while loading narratives. Retry indexing.")
        if df.empty:
            raise ValueError("No eligible narratives to index; existing index was preserved.")
        self._log(f"Loading all {len(df):,} eligible narratives from PostgreSQL...")
        collection = self.chroma_client.get_or_create_collection(name=self.collection_name)
        current_model = (collection.metadata or {}).get("embedding_model")
        if collection.count() and current_model != self.embedding_model:
            raise ValueError("Existing collection has an unknown/different embedding model. Use a new CHROMA_COLLECTION or migrate the old index first.")
        existing = {}
        existing_metadata = {}
        offset = 0
        while True:
            page = collection.get(limit=1000, offset=offset, include=["metadatas"])
            if not page["ids"]:
                break
            for cid, meta in zip(page["ids"], page["metadatas"]):
                existing[str(cid)] = (meta or {}).get("content_hash")
                existing_metadata[str(cid)] = meta or {}
            offset += len(page["ids"])
        records = [(row, self._row_metadata(row)) for _, row in df.iterrows()]
        pending = [(row, meta) for row, meta in records
                   if existing.get(meta["complaint_id"]) != meta["content_hash"]]
        metadata_updates = [meta for _, meta in records
                            if existing.get(meta["complaint_id"]) == meta["content_hash"]
                            and existing_metadata[meta["complaint_id"]] != meta]
        desired_ids = {meta["complaint_id"] for _, meta in records}
        stale_ids = sorted(set(existing) - desired_ids)
        fingerprint = self._fingerprint(df)
        if dry_run:
            return {'dry_run': True, 'collection': self.collection_name, 'eligible_records': len(df),
                    'unchanged_records': len(df) - len(pending),
                    'new_records': sum(meta['complaint_id'] not in existing for _, meta in pending),
                    'changed_records': sum(meta['complaint_id'] in existing for _, meta in pending),
                    'metadata_updates': len(metadata_updates), 'stale_records': len(stale_ids),
                    'embedding_tokens_estimated': sum(_approx_token_count(str(row['Consumer complaint narrative'])) for row, _ in pending),
                    'note': 'Character-based token estimate, not API usage. No embeddings generated or index records modified.'}
        # A failed/interrupted refresh must never be served as a complete corpus.
        collection.modify(metadata={"ready": False, "embedding_model": self.embedding_model})
        self._ready_signature = None
        estimated_tokens = 0
        for start in range(0, len(pending), self.embed_batch_size):
            batch = pending[start:start + self.embed_batch_size]
            docs = [str(row["Consumer complaint narrative"]) for row, _ in batch]
            self._log(f"Embedding {start + 1:,}-{start + len(batch):,} of {len(pending):,} new/changed narratives...")
            vectors = self.llm.embed_texts(docs)
            if len(vectors) != len(docs):
                raise RuntimeError("Embedding response count does not match input count.")
            collection.upsert(ids=[meta["complaint_id"] for _, meta in batch],
                              documents=docs, embeddings=vectors,
                              metadatas=[meta for _, meta in batch])
            estimated_tokens += sum(_approx_token_count(doc) for doc in docs)
        for start in range(0, len(metadata_updates), 1000):
            batch = metadata_updates[start:start + 1000]
            # Metadata-only updates preserve vectors and make no embedding requests.
            collection.update(ids=[meta["complaint_id"] for meta in batch], metadatas=batch)
        for start in range(0, len(stale_ids), 1000):
            collection.delete(ids=stale_ids[start:start + 1000])
        if self._get_all_ids(collection) != desired_ids:
            raise RuntimeError("Index membership verification failed.")
        if dataset_version(self.db_url) != source_revision:
            raise RuntimeError("Dataset changed during indexing. Retry indexing before serving answers.")
        collection.modify(metadata={"ready": True, "embedding_model": self.embedding_model,
                                    "source_fingerprint": fingerprint, "filter_schema": 1})
        return {"collection": self.collection_name, "records_total": len(df),
                "existing_indexed": len(existing),
                "newly_indexed": sum(meta["complaint_id"] not in existing for _, meta in pending),
                "updated_records": sum(meta["complaint_id"] in existing for _, meta in pending),
                "metadata_updated": len(metadata_updates),
                "removed_records": len(stale_ids), "records_indexed": collection.count(),
                "embedding_tokens_estimated": estimated_tokens,
                "selection": "all eligible narratives; no sampling", "chroma_path": str(self.chroma_dir)}

    def resolve_filters(self, company="", product="", start_date="", end_date="", issue="", sub_issue=""):
        """Validate dates and canonicalize exact labels; never silently broaden a request."""
        filters = {}
        for key, value in (("start_date", start_date), ("end_date", end_date)):
            if not isinstance(value, str):
                raise ValueError(f"{key} must be a YYYY-MM-DD string or omitted.")
            if value:
                if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
                    raise ValueError(f"{key} must use YYYY-MM-DD.")
                date.fromisoformat(value)
            filters[key] = value
        if start_date and end_date and start_date > end_date:
            raise ValueError("start_date must be <= end_date.")
        fields = {'product': 'Product', 'company': 'Company', 'issue': 'Issue', 'sub_issue': 'Sub-issue'}
        requested = dict(company=company, product=product, issue=issue, sub_issue=sub_issue)
        for key, column in fields.items():
            value = requested[key]
            if not isinstance(value, str):
                raise ValueError(f"{key} must be a string or omitted.")
            value = value.strip()
            filters[key] = ''
            if not value:
                continue
            conditions, params = [], []
            # Validate category hierarchy independently of dates/narrative availability.
            parents = ('product', 'issue') if key == 'sub_issue' else ('product',) if key == 'issue' else ()
            for parent in parents:
                if filters.get(parent):
                    conditions.append(sql.SQL('{} = %s').format(sql.Identifier(fields[parent])))
                    params.append(filters[parent])
            conditions.append(sql.SQL('lower({}) = lower(%s)').format(sql.Identifier(column)))
            with connect_readonly(self.db_url) as conn:
                rows = conn.execute(sql.SQL('SELECT DISTINCT {} FROM complaints WHERE ').format(sql.Identifier(column))
                                    + sql.SQL(' AND ').join(conditions), params + [value]).fetchall()
                if len(rows) != 1:
                    candidates = conn.execute(sql.SQL('SELECT DISTINCT {} FROM complaints WHERE strpos(lower({}), lower(%s)) > 0 ORDER BY 1 LIMIT 10').format(sql.Identifier(column), sql.Identifier(column)), (value,)).fetchall()
                    labels = [r[0] for r in candidates]
                    if key == 'company':
                        label = verified_company_label(value, labels)
                        if label != value:
                            filters[key] = label
                            continue
                    raise ValueError(f"Unknown or ambiguous exact {key}: {value!r}. Candidate stored labels: {labels}. Resolve the label; do not treat this as zero complaints.")
            filters[key] = rows[0][0]
        return filters

    @staticmethod
    def metadata_where(filters):
        clauses = [{key: filters[key]} for key in ('company', 'product', 'issue', 'sub_issue') if filters.get(key)]
        for key, operator in (('start_date', '$gte'), ('end_date', '$lte')):
            if filters.get(key):
                clauses.append({'date_received_day': {operator: date.fromisoformat(filters[key]).toordinal()}})
        return {'$and': clauses} if len(clauses) > 1 else clauses[0] if clauses else None

    @staticmethod
    def matches_filters(item, filters):
        if any(getattr(item, key) != filters[key] for key in ('company','product','issue','sub_issue') if filters.get(key)):
            return False
        if filters.get('start_date') or filters.get('end_date'):
            try:
                received = date.fromisoformat(item.date_received)
            except (ValueError, TypeError):
                return False
            if filters.get('start_date') and received < date.fromisoformat(filters['start_date']):
                return False
            if filters.get('end_date') and received > date.fromisoformat(filters['end_date']):
                return False
        return True

    def search(self, question: str, top_k: Optional[int] = None, issue: str = "", sub_issue: str = "",
               company: str = "", product: str = "", start_date: str = "", end_date: str = ""
               ) -> Tuple[List[RetrievalItem], List[Dict[str, Any]]]:
        filters = self.resolve_filters(company, product, start_date, end_date, issue, sub_issue)
        return self._search_filtered(question, top_k, filters)

    def evidence_limit(self, top_k=None):
        """The requested delivery size cannot increase the production evidence cap."""
        requested = getattr(self, 'top_k', MAX_EVIDENCE_ITEMS) if top_k is None else top_k
        if type(requested) is not int or not 1 <= requested <= 100:
            raise ValueError("top_k must be an integer between 1 and 100; at most 5 sources are delivered.")
        return min(requested, MAX_EVIDENCE_ITEMS)

    def _search_filtered(self, question, top_k, filters):
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a nonempty string.")
        k = self.evidence_limit(top_k)
        limit_warnings = []
        if top_k is not None and top_k > k:
            limit_warnings.append({'type': 'evidence_limit', 'requested_top_k': top_k,
                'effective_top_k': k,
                'message': 'At most five narratives are delivered per retrieval call; candidate search depth is separate.'})
        reranker = CohereReranker()
        candidate_k = RERANK_CANDIDATE_K if reranker.available else k
        self.ensure_index_ready()
        collection = self.chroma_client.get_or_create_collection(name=self.collection_name)
        where = self.metadata_where(filters)
        # An empty filtered corpus must not fall back to a global query or incur an API call.
        if where and not collection.get(where=where, limit=1, include=[])['ids']:
            return [], limit_warnings + [{'type':'no_matching_narratives', 'filters':filters,
                         'message':'No eligible narratives match these filters. This is not a count of all complaints or proof a narrative concept is absent.'}]
        vector = self.llm.embed_texts([question])[0]
        kwargs = dict(query_embeddings=[vector], n_results=candidate_k, include=['distances','documents','metadatas'])
        if where:
            kwargs['where'] = where
        items, warnings = self._parse_query_result(collection.query(**kwargs))
        warnings = limit_warnings + warnings
        for item in items:
            if not self.matches_filters(item, filters):
                item.citable = False
                item.citable_reason = 'metadata_filter_mismatch'
                warnings.append({'type':'metadata_filter_mismatch', 'complaint_id':item.complaint_id,
                                 'expected_filters':filters})
        if not reranker.enabled:
            return items[:k], warnings
        if not reranker.available:
            reason = 'missing_api_key'
        else:
            # Never transmit invalid or out-of-scope sources to the reranker.
            candidates = [item for item in items if item.citable and item.narrative.strip()]
            if not candidates:
                return items[:k], warnings
            try:
                selected, detail = reranker.rank(question, candidates, k)
                semantic_ranks = {item.complaint_id: n for n, item in enumerate(items, 1)}
                for row in detail['ranking']:
                    row['semantic_rank'] = semantic_ranks[row['complaint_id']]
                warnings.append(detail)
                return selected, warnings
            except RerankUnavailable as exc:
                reason = str(exc)
        logger.warning('Cohere reranking unavailable (%s); using Semantic Search. Relevance threshold not applied.', reason)
        warnings.append({'type': 'rerank_fallback', 'status': 'semantic_fallback',
            'reason': reason, 'threshold_applied': False,
            'message': 'Cohere reranking was unavailable. Using the original Semantic Search order; no relevance threshold was applied.'})
        return items[:k], warnings

    def answer_question(self, question: str, top_k: Optional[int] = None, **filters) -> Dict[str, Any]:
        retrieved, retrieval_warnings = self.search(question, top_k=top_k, **filters)
        evidence = self._build_evidence_items(retrieved)
        evidence_details = {'evidence': evidence, 'evidence_tokens': evidence_token_count(evidence),
                            'evidence_token_budget': self.evidence_token_budget}
        if any(r.citable and r.evidence_status == 'not_included' for r in retrieved):
            retrieval_warnings.append({'type': 'evidence_budget',
                'message': 'Some retrieved narratives were omitted from the LLM evidence to stay within the token budget.'})

        if not evidence:
            answer = (
                "Available retrieved records are insufficient for citable evidence because no matching, valid sources "
                "were available in the requested scope and evidence budget. Please refine the question or re-run retrieval."
            )
            return {
                "question": question,
                "top_k": self.evidence_limit(top_k),
                "retrieved": [r.__dict__ for r in retrieved],
                "retrieval_warnings": retrieval_warnings,
                **evidence_details,
                "answer": answer,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }

        if self._is_frequency_question(question):
            answer = (
                "1) Answer\n"
                "I can provide examples from the retrieved complaints, but I cannot determine which problems are most common "
                "from semantic top-k retrieval alone. Population-level frequency analysis requires structured aggregation "
                "across a defined dataset (e.g., Issue/Sub-issue counts via SQL).\n\n"
                "Examples from retrieved complaints:\n"
                + "\n".join([f"- Complaint ID: {e['complaint_id']} | Issue: {e['issue']} | Sub-issue: {e['sub_issue']}" for e in evidence[:5]])
            )
            return {
                "question": question,
                "top_k": self.evidence_limit(top_k),
                "retrieved": [r.__dict__ for r in retrieved],
                "retrieval_warnings": retrieval_warnings,
                **evidence_details,
                "answer": answer,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }

        llm_result = self.llm.answer_with_evidence(question=question, evidence_items=evidence)
        draft = llm_result['answer']
        try:
            excerpts = render_source_excerpts(draft, evidence, question)
        except ValueError:
            excerpts = EXCERPT_ERROR
            llm_result['validation_error'] = 'unsupported_excerpt'
        if excerpts is not None:
            llm_result['answer'] = excerpts
        else:
            def resolve_positions(match):
                positions = [int(n) for n in re.findall(r'\d+', match.group())]
                if any(n < 1 or n > len(evidence) for n in positions):
                    raise ValueError('Invalid source position')
                return ', '.join('#' + str(evidence[n-1]['complaint_id']) for n in positions)

            try:
                resolved = re.sub(r'\[\d{1,5}(?:\s*,\s*\d{1,5})*\]', resolve_positions, draft)
                ids = cited_complaint_ids(resolved)
                if not ids or ids - {str(e['complaint_id']) for e in evidence}:
                    raise ValueError('Invalid complaint citation')
                checked = attributed_prose(resolved, evidence, question)
                llm_result['answer'] = draft if checked == resolved else checked
            except ValueError:
                llm_result['answer'] = 'The generated answer could not be verified against the retrieved citations. Please retry or inspect the retrieved evidence.'
                llm_result['validation_error'] = 'unsupported_or_missing_citation'

        return {
            "question": question,
            "top_k": self.evidence_limit(top_k),
            "retrieved": [r.__dict__ for r in retrieved],
            "retrieval_warnings": retrieval_warnings,
            **evidence_details,
            "answer": llm_result["answer"],
            "usage": llm_result["usage"],
            "validation_error": llm_result.get("validation_error"),
        }


def _approx_token_count(text: str) -> int:
    # Simple approximation for reporting purposes.
    return max(1, math.ceil(len(text) / 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-only", action="store_true", help="Synchronize all eligible PostgreSQL narratives without generating answers.")
    parser.add_argument("--dry-run", action="store_true", help="Plan index changes without embedding API calls or modifying index records.")
    args = parser.parse_args()
    if not args.index_only and not args.dry_run:
        parser.print_help()
        raise SystemExit(0)
    result = ComplaintRAG().build_or_refresh_index(dry_run=args.dry_run)
    print(json.dumps(result, indent=2))

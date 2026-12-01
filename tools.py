from dataset import database_url, connect_readonly, dataset_scope, verified_company_label
import difflib
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple


VALID_FREQUENCIES = {"day", "week", "month"}
_ALL_PRODUCTS = object()

ANALYTICS_FIELDS = {
    "product": '"Product"', "sub_product": '"Sub-product"',
    "company": '"Company"', "issue": '"Issue"', "sub_issue": '"Sub-issue"',
    "company_response": '"Company response to consumer"',
}
ANALYTICS_DIMENSIONS = {
    **ANALYTICS_FIELDS,
    "day": "to_char(\"Date received\", 'YYYY-MM-DD')",
    "week": "to_char(date_trunc('week', \"Date received\"), 'YYYY-MM-DD')",
    "month": "to_char(\"Date received\", 'YYYY-MM')",
}



def _issue_keyword_patterns(issue_keyword: Optional[str]) -> List[str]:
    """One literal substring; never expand a phrase into unrelated OR terms."""
    raw = (issue_keyword or "").lower().strip()
    return [raw] if raw else []


def _parse_date(value: str) -> datetime:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise ValueError("Dates must be in YYYY-MM-DD format.")
    return datetime.strptime(value, "%Y-%m-%d")


class ComplaintSQLTools:
    def __init__(self, db_url: Optional[str] = None) -> None:
        self.db_url = database_url(db_url)

    def _conn(self):
        return connect_readonly(self.db_url)

    def _date_range(self, start_date: str, end_date: str, product=_ALL_PRODUCTS) -> Tuple[Optional[str], Optional[str], Optional[Dict[str, Any]]]:
        """Validate against the current prepared data on each call, not a cached period."""
        try:
            start, end = _parse_date(start_date), _parse_date(end_date)
        except (ValueError, TypeError):
            return None, None, {"error": "Dates must be in YYYY-MM-DD format."}
        if start > end:
            return None, None, {"error": "start_date must be <= end_date."}
        scope = dataset_scope(self.db_url)
        if not scope['total_records']:
            return None, None, {"error": "The prepared dataset is empty.", "available_coverage": None}
        if product is not _ALL_PRODUCTS:
            known = {value.lower(): value for value in scope["products"]}
            if not isinstance(product, str) or product.strip().lower() not in known:
                return None, None, {"status": "clarification", "error": "Unknown or out-of-scope product; no count was computed.",
                                    "available_products": scope["products"]}
        first, last = scope["start_date"], scope["end_date"]
        if not first or not last:
            return None, None, {"error": "The prepared dataset is empty.", "available_coverage": None}
        coverage = f"{first} to {last}"
        if start < _parse_date(first) or end > _parse_date(last):
            return None, None, {"error": f"Requested date range is outside available data coverage ({coverage}).",
                                "available_coverage": coverage}
        return start_date, end_date, None

    def _valid_issues(self, product: str) -> List[str]:
        product_norm = (product or "").strip().lower()
        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                SELECT DISTINCT "Issue"
                FROM complaints
                WHERE lower("Product") = %s
                  AND "Issue" IS NOT NULL
                """,
                (product_norm,),
            )
            return sorted([r[0] for r in cur.fetchall() if r[0]])

    def get_complaint_count(self, product: str, start_date: str, end_date: str) -> Dict[str, Any]:
        return self.get_complaint_count_filtered(
            product=product,
            start_date=start_date,
            end_date=end_date,
            issue_keyword=None,
        )

    def get_complaint_count_filtered(
        self,
        product: str,
        start_date: str,
        end_date: str,
        issue_keyword: Optional[str] = None,
    ) -> Dict[str, Any]:
        s, e, error = self._date_range(start_date, end_date, product)
        if error:
            return error

        product_norm = (product or "").strip().lower()

        sql = """
            SELECT COUNT(*)
            FROM complaints
            WHERE lower("Product") = %s
              AND "Date received" BETWEEN %s::date AND %s::date
        """
        params: List[Any] = [product_norm, s, e]

        keyword_patterns = _issue_keyword_patterns(issue_keyword)
        if keyword_patterns:
            sql += ' AND (strpos(lower("Issue"), %s) > 0 OR strpos(lower("Sub-issue"), %s) > 0)'
            params.extend([keyword_patterns[0], keyword_patterns[0]])

        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(sql, tuple(params))
            count = cur.fetchone()[0]

        if keyword_patterns and count == 0 and not self._keyword_exists(product_norm, keyword_patterns[0]):
            return self._unmatched_category_result(product, start_date, end_date, issue_keyword)

        return {
            "product": product,
            "requested_start_date": start_date,
            "requested_end_date": end_date,
            "effective_start_date": s,
            "effective_end_date": e,
            "issue_keyword": issue_keyword,
            "issue_keyword_patterns": keyword_patterns,
            "keyword_match_note": "Case-insensitive literal substring of Issue/Sub-issue; no synonym or plural expansion. This is not a semantic business-category definition.",
            "count": int(count),
            "denominator_note": "SQL population includes all selected complaint records, including those without narratives.",
        }

    def get_issue_distribution(
        self,
        product: str,
        start_date: str,
        end_date: str,
        limit: int = 10,
        issue_keyword: Optional[str] = None,
    ) -> Dict[str, Any]:
        s, e, error = self._date_range(start_date, end_date, product)
        if error:
            return error

        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 50:
            return {"error": "limit must be between 1 and 50."}

        product_norm = (product or "").strip().lower()

        sql = """
            SELECT "Issue", "Sub-issue", COUNT(*) AS complaint_count
            FROM complaints
            WHERE lower("Product") = %s
              AND "Date received" BETWEEN %s::date AND %s::date
        """
        params: List[Any] = [product_norm, s, e]

        keyword_patterns = _issue_keyword_patterns(issue_keyword)
        if keyword_patterns:
            sql += ' AND (strpos(lower("Issue"), %s) > 0 OR strpos(lower("Sub-issue"), %s) > 0)'
            params.extend([keyword_patterns[0], keyword_patterns[0]])

        sql += ' GROUP BY "Issue", "Sub-issue" ORDER BY complaint_count DESC, "Issue", "Sub-issue" LIMIT %s'
        params.append(limit + 1)

        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(sql, tuple(params))
            rows = cur.fetchall()

            cur.execute(
                """
                SELECT COUNT(*)
                FROM complaints
                WHERE lower("Product") = %s
                  AND "Date received" BETWEEN %s::date AND %s::date
                """,
                (product_norm, s, e),
            )
            total = cur.fetchone()[0]

        if keyword_patterns and not rows and not self._keyword_exists(product_norm, keyword_patterns[0]):
            return self._unmatched_category_result(product, start_date, end_date, issue_keyword)

        return {
            "product": product,
            "requested_start_date": start_date,
            "requested_end_date": end_date,
            "effective_start_date": s,
            "effective_end_date": e,
            "issue_keyword": issue_keyword,
            "issue_keyword_patterns": keyword_patterns,
            "keyword_match_note": "Case-insensitive literal substring of Issue/Sub-issue; no synonym or plural expansion. This is not a semantic business-category definition.",
            "rows": [
                {"issue": r[0], "sub_issue": r[1], "complaint_count": int(r[2])}
                for r in rows[:limit]
            ],
            "population_total": int(total),
            "truncated": len(rows) > limit,
            "denominator_note": "Counts are computed from SQL population (all selected complaint records).",
        }

    def get_complaint_trend(
        self,
        product: str,
        start_date: str,
        end_date: str,
        frequency: str = "week",
    ) -> Dict[str, Any]:
        s, e, error = self._date_range(start_date, end_date, product)
        if error:
            return error

        if not isinstance(frequency, str):
            return {"error": "frequency must be one of: day, week, month."}
        frequency = frequency.lower().strip()
        if frequency not in VALID_FREQUENCIES:
            return {"error": "frequency must be one of: day, week, month."}

        product_norm = (product or "").strip().lower()

        bucket_format = 'YYYY-MM' if frequency == 'month' else 'YYYY-MM-DD'

        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                WITH buckets AS (
                    SELECT generate_series(date_trunc(%s, %s::date),
                        date_trunc(%s, %s::date), %s::interval) AS bucket
                ), counts AS (
                    SELECT date_trunc(%s, "Date received") AS bucket, COUNT(*) AS complaint_count
                    FROM complaints
                    WHERE lower("Product") = %s
                      AND "Date received" BETWEEN %s::date AND %s::date
                    GROUP BY bucket
                )
                SELECT to_char(b.bucket, %s), COALESCE(c.complaint_count, 0)
                FROM buckets b LEFT JOIN counts c USING (bucket)
                ORDER BY b.bucket
                """,
                (frequency, s, frequency, e, '1 ' + frequency, frequency,
                 product_norm, s, e, bucket_format),
            )
            rows = cur.fetchall()

        trend = []
        previous = None
        for bucket, count in rows:
            count = int(count)
            trend.append({"bucket": bucket, "complaint_count": count,
                          "count_change": None if previous is None else count - previous,
                          "percentage_change": None if previous in (None, 0) else
                              round((count - previous) * 100.0 / previous, 2)})
            previous = count

        return {
            "product": product,
            "requested_start_date": start_date,
            "requested_end_date": end_date,
            "effective_start_date": s,
            "effective_end_date": e,
            "frequency": frequency,
            # These buckets partition the complete filtered population; no LIMIT is applied.
            "total_count": sum(int(row[1]) for row in rows),
            "rows": trend,
            "definition_note": "Changes compare adjacent calendar buckets within the requested range. "
                "Percentage change (%) = (current count - previous count) / previous count * 100, rounded to 2 decimals. "
                "NULL means no preceding bucket or a zero denominator. Boundary buckets may cover partial periods.",
            "denominator_note": "Trend is computed from SQL population (all selected complaint records).",
        }

    def get_complaint_count_by_issue(
        self,
        product: str,
        start_date: str,
        end_date: str,
        issue: str,
        sub_issue: Optional[str] = None,
    ) -> Dict[str, Any]:
        s, e, error = self._date_range(start_date, end_date, product)
        if error:
            return error

        if not isinstance(issue, str) or not issue.strip():
            return {"error": "issue must be a non-empty string."}

        product_norm = (product or "").strip().lower()
        issue_clean = issue.strip()
        issue_norm = issue_clean.lower()

        valid_issues = self._valid_issues(product)
        valid_issue_map = {v.lower(): v for v in valid_issues}
        if issue_norm not in valid_issue_map:
            suggestions = difflib.get_close_matches(issue_clean, valid_issues, n=5, cutoff=0.3)
            return {
                "error": "Invalid exact issue value for this dataset scope.",
                "provided_issue": issue,
                "valid_issues_sample": valid_issues[:20],
                "suggestions": suggestions,
                "next_step": "Use list_issue_subissue_values or one of the suggested exact Issue values.",
            }

        sql = """
            SELECT COUNT(*)
            FROM complaints
            WHERE lower("Product") = %s
              AND "Date received" BETWEEN %s::date AND %s::date
              AND lower("Issue") = %s
        """
        params: List[Any] = [product_norm, s, e, issue_norm]

        canonical_sub_issue = None
        if sub_issue is not None and not isinstance(sub_issue, str):
            return {"error": "sub_issue must be a string or omitted."}
        if sub_issue is not None and sub_issue.strip() != "":
            with self._conn() as conn:
                rows = conn.execute(
                    'SELECT DISTINCT "Sub-issue" FROM complaints '
                    'WHERE lower("Product") = %s AND lower("Issue") = %s '
                    'AND "Sub-issue" IS NOT NULL', (product_norm, issue_norm)).fetchall()
            valid_subissues = sorted(row[0] for row in rows if row[0])
            subissue_map = {value.lower(): value for value in valid_subissues}
            subissue_norm = sub_issue.strip().lower()
            if subissue_norm not in subissue_map:
                return {"error": "Invalid exact Sub-issue for the selected Issue and product.",
                        "provided_sub_issue": sub_issue, "issue_filter_exact": valid_issue_map[issue_norm],
                        "valid_sub_issues": valid_subissues,
                        "suggestions": difflib.get_close_matches(sub_issue.strip(), valid_subissues, n=5, cutoff=0.3),
                        "next_step": "Choose a valid Sub-issue for this Issue; do not treat this error as a zero count."}
            canonical_sub_issue = subissue_map[subissue_norm]
            sql += ' AND lower("Sub-issue") = %s'
            params.append(subissue_norm)

        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(sql, tuple(params))
            count = cur.fetchone()[0]

        return {
            "product": product,
            "requested_start_date": start_date,
            "requested_end_date": end_date,
            "effective_start_date": s,
            "effective_end_date": e,
            "issue_filter_exact": valid_issue_map[issue_norm],
            "sub_issue_filter_exact": canonical_sub_issue,
            "count": int(count),
            "definition_note": "Count uses exact CFPB category matching on Issue (and Sub-issue if provided).",
            "denominator_note": "SQL population includes all selected complaint records, including those without narratives.",
        }

    def list_issue_subissue_values(self, product: str, start_date: str, end_date: str, limit: int = 200) -> Dict[str, Any]:
        s, e, error = self._date_range(start_date, end_date, product)
        if error:
            return error

        if type(limit) is not int or not 1 <= limit <= 1000:
            return {"error": "limit must be between 1 and 1000."}

        product_norm = (product or "").strip().lower()

        with self._conn() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                SELECT "Issue", "Sub-issue", COUNT(*) AS complaint_count
                FROM complaints
                WHERE lower("Product") = %s
                  AND "Date received" BETWEEN %s::date AND %s::date
                GROUP BY "Issue", "Sub-issue"
                ORDER BY complaint_count DESC, "Issue" ASC NULLS LAST, "Sub-issue" ASC NULLS LAST
                LIMIT %s
                """,
                (product_norm, s, e, limit + 1),
            )
            rows = cur.fetchall()

        return {
            "product": product,
            "requested_start_date": start_date,
            "requested_end_date": end_date,
            "effective_start_date": s,
            "effective_end_date": e,
            "truncated": len(rows) > limit,
            "limit": limit,
            "rows": [
                {"issue": r[0], "sub_issue": r[1], "complaint_count": int(r[2])}
                for r in rows[:limit]
            ],
        }


    def _keyword_exists(self, product, keyword):
        with self._conn() as conn:
            return conn.execute(
                'SELECT EXISTS(SELECT 1 FROM complaints WHERE lower("Product")=%s '
                'AND (strpos(lower("Issue"),%s)>0 OR strpos(lower("Sub-issue"),%s)>0))',
                (product, keyword, keyword)).fetchone()[0]

    def _unmatched_category_result(self, product, start_date, end_date, keyword):
        return {
            "status": "category_definition_needed",
            "error": "No Issue/Sub-issue labels match this phrase. A count of complaints describing the concept has not been established.",
            "issue_keyword": keyword,
            "category_label_matches": 0,
            "concept_count_established": False,
            "category_options": self.list_issue_subissue_values(product, start_date, end_date, limit=1000).get("rows", []),
            "next_step": "For a qualitative concept, call retrieve_complaint_narratives for examples. For a count, identify and disclose suitable exact categories, or ask the user to clarify the definition. Never infer a population count or absence from label matching or top-k retrieval.",
        }

    def analyze_complaints(self, start_date: str, end_date: str,
                           group_by: Optional[List[str]] = None,
                           filters: Optional[Dict[str, List[str]]] = None,
                           order_by: str = "count_desc", limit: int = 20) -> Dict[str, Any]:
        """Compile a structured analytics request using allowlisted SQL expressions."""
        group_by = [] if group_by is None else group_by
        filters = {} if filters is None else filters
        if (not isinstance(group_by, list) or len(group_by) > 3 or
                any(not isinstance(k, str) or k not in ANALYTICS_DIMENSIONS for k in group_by) or
                len(set(group_by)) != len(group_by)):
            return {"error": "group_by must contain up to three distinct supported dimensions.",
                    "supported_dimensions": list(ANALYTICS_DIMENSIONS)}
        if not isinstance(filters, dict) or any(k not in ANALYTICS_FIELDS for k in filters):
            return {"error": "Unsupported filters.", "supported_filters": list(ANALYTICS_FIELDS)}
        if order_by not in ("count_desc", "count_asc", "group_asc"):
            return {"error": "order_by must be count_desc, count_asc or group_asc."}
        if type(limit) is not int or not 1 <= limit <= 100:
            return {"error": "limit must be an integer between 1 and 100."}
        normalized = {}
        for field, values in filters.items():
            if (not isinstance(values, list) or not 1 <= len(values) <= 50 or
                    any(not isinstance(v, str) or not v.strip() for v in values)):
                return {"error": "Each filter needs 1–50 nonempty exact values."}
            normalized[field] = sorted(set(v.strip().lower() for v in values))
        start, end, error = self._date_range(start_date, end_date)
        if error:
            return error
        clauses = ['"Date received" BETWEEN %s::date AND %s::date']
        params: List[Any] = [start, end]
        with self._conn() as conn:
            for field, values in normalized.items():
                column = ANALYTICS_FIELDS[field]
                # Discover misspellings without presenting them as genuine zero results.
                available = [r[0] for r in conn.execute(
                    f'SELECT DISTINCT {column} FROM complaints WHERE {column} IS NOT NULL ORDER BY {column}')]
                known = {v.lower() for v in available}
                if field == 'company':
                    resolved = [verified_company_label(v, available) for v in filters[field]]
                    if resolved != filters[field]:
                        filters = {**filters, field: resolved}
                        values = sorted({v.strip().lower() for v in resolved})
                invalid = [v for v in values if v not in known]
                if invalid:
                    return {"error": "Unknown exact filter values; no count was computed.", "field": field,
                            "invalid_values": invalid,
                            "suggestions": {v: difflib.get_close_matches(v, sorted(known), n=5, cutoff=0.3) for v in invalid},
                            "next_step": f"Discover values by grouping analyze_complaints by {field}; clarify ambiguous concepts instead of inventing filters."}
                clauses.append(f'lower({column}) = ANY(%s)')
                params.append(values)
            where = ' AND '.join(clauses)
            matched, narratives = conn.execute(
                f'SELECT COUNT(*), COALESCE(SUM(has_meaningful_narrative),0) FROM complaints WHERE {where}', params).fetchone()
            dimensions = [ANALYTICS_DIMENSIONS[k] for k in group_by]
            select = [f'{expr} AS "{key}"' for key, expr in zip(group_by, dimensions)]
            select += ['COUNT(*) AS complaint_count', 'COALESCE(SUM(has_meaningful_narrative),0) AS narrative_count']
            query = 'SELECT ' + ', '.join(select) + ' FROM complaints WHERE ' + where
            if dimensions:
                query += ' GROUP BY ' + ', '.join(str(i+1) for i in range(len(dimensions)))
                tie_order = ', '.join(f'"{key}" ASC NULLS LAST' for key in group_by)
                ordering = tie_order if order_by == 'group_asc' else 'complaint_count ' + ('DESC' if order_by == 'count_desc' else 'ASC') + ', ' + tie_order
                query += ' ORDER BY ' + ordering
            query += ' LIMIT %s'
            cur = conn.execute(query, params + [limit+1])
            names = [col.name for col in cur.description]
            rows = [dict(zip(names, row)) for row in cur.fetchall()]
        truncated = len(rows) > limit
        rows = rows[:limit]
        for row in rows:
            row['percent_of_matched_complaints'] = round(100 * row['complaint_count'] / matched, 2) if matched else None
        return {
            "status": "ok", "group_by": group_by, "filters_exact": filters,
            "requested_start_date": start_date, "requested_end_date": end_date,
            "effective_start_date": start, "effective_end_date": end,
            "matched_total": int(matched), "matched_narrative_total": int(narratives),
            "rows": rows, "truncated": truncated, "limit": limit, "order_by": order_by,
            "definition_note": "Exact stored-field counts. Multiple values within a filter use OR; different filters use AND. Percentages use all matching complaints before the row limit. Null groups mean missing field values. Narrative count means eligible text exists, not that it describes a particular concept.",
        }

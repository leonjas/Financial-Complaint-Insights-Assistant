"""Versioned shared cases; validate references against the application's real tools."""
import copy
from datetime import date
from functools import lru_cache
import inspect
import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = Path(__file__).parent / 'dataset.json'


@lru_cache(maxsize=1)
def tool_contracts():
    from tool_calling import ComplaintToolAgent
    from tools import ComplaintSQLTools
    from text_to_sql import TextToSQL
    # Inspect definitions without constructing clients or connecting to data.
    specs = ComplaintToolAgent.__new__(ComplaintToolAgent)._tool_specs()
    contracts = {}
    for item in specs:
        spec = item['function']
        name = spec['name']
        function = (TextToSQL.ask if name == 'query_complaints' else
                    ComplaintToolAgent.retrieve_complaint_narratives if name == 'retrieve_complaint_narratives'
                    else getattr(ComplaintSQLTools, name))
        defaults = {key: parameter.default for key, parameter in inspect.signature(function).parameters.items()
                    if key != 'self' and parameter.default is not inspect.Parameter.empty}
        contracts[name] = {'schema': spec['parameters'], 'defaults': defaults}
    return contracts


def argument_errors(name, arguments):
    contract = tool_contracts().get(name)
    if contract is None:
        return ['Unknown application tool: ' + name]
    errors = [error.message for error in Draft202012Validator(contract['schema']).iter_errors(arguments)]
    if isinstance(arguments, dict) and isinstance(arguments.get('question'), str):
        if not arguments['question'].strip() or len(arguments['question']) > 4000:
            errors.append('Tool question must contain 1–4,000 characters.')
    return errors


class StrictModel(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)


class ExpectedCall(StrictModel):
    name: str
    arguments: Dict[str, Any]

    @model_validator(mode='after')
    def check_tool(self):
        errors = argument_errors(self.name, self.arguments)
        if errors:
            raise ValueError('; '.join(errors))
        for key in ('start_date', 'end_date'):
            value = self.arguments.get(key)
            if value and date.fromisoformat(value).isoformat() != value:
                raise ValueError('Dates must use YYYY-MM-DD.')
        start, end = self.arguments.get('start_date'), self.arguments.get('end_date')
        if start and end and start > end:
            raise ValueError('Expected date range is reversed.')
        return self


class Alternative(StrictModel):
    reason: str = Field(min_length=1)
    calls: List[ExpectedCall]


class Case(StrictModel):
    id: str = Field(pattern=r'^[a-z][a-z0-9_]+$')
    question: str = Field(min_length=1, max_length=4000)
    category: Literal['sql_only', 'rag_only', 'combined', 'clarification_unsupported']
    expected_tool_calls: List[ExpectedCall]
    accepted_alternatives: List[Alternative] = Field(default_factory=list)
    order: Literal['strict', 'flexible'] = 'flexible'
    reference_rationale: str = Field(min_length=1)
    review_status: Literal['ready', 'manual_review'] = 'ready'
    review_notes: str = ''
    expected_sql_result: Optional[Dict[str, Any]] = None
    reference_context_ids: Optional[List[str]] = None
    reference_answer: Optional[str] = None
    future_reference_notes: str = ''

    @model_validator(mode='after')
    def check_reference(self):
        if not self.question.strip():
            raise ValueError('Question cannot be blank.')
        if self.review_status == 'manual_review' and not self.review_notes.strip():
            raise ValueError('Manual-review cases must explain the unresolved reference policy.')
        for calls in [self.expected_tool_calls] + [a.calls for a in self.accepted_alternatives]:
            names = {call.name for call in calls}
            rag = 'retrieve_complaint_narratives' in names
            sql = bool(names - {'retrieve_complaint_narratives'})
            if self.category == 'sql_only' and (not sql or rag):
                raise ValueError('SQL-only cases require SQL tools only.')
            if self.category == 'rag_only' and (not rag or sql):
                raise ValueError('RAG-only cases require narrative retrieval only.')
            if self.category == 'combined' and not (rag and sql):
                raise ValueError('Combined cases require both SQL and RAG calls.')
        return self


class Scope(StrictModel):
    revision: str
    product: str
    start_date: str
    end_date: str
    complaint_count: int = Field(gt=0)
    narrative_count: int = Field(gt=0)

    @model_validator(mode='after')
    def check_scope(self):
        start, end = date.fromisoformat(self.start_date), date.fromisoformat(self.end_date)
        if start > end or self.narrative_count > self.complaint_count:
            raise ValueError('Invalid reference scope or record counts.')
        return self


class Dataset(StrictModel):
    schema_version: Literal[1]
    dataset_id: str
    scope: Scope
    reference_method: str
    verified_categories: Dict[str, List[str]]
    cases: List[Case] = Field(min_length=1)

    @model_validator(mode='after')
    def check_cases(self):
        ids = [case.id for case in self.cases]
        if len(set(ids)) != len(ids):
            raise ValueError('Case IDs must be unique.')
        for case in self.cases:
            for calls in [case.expected_tool_calls] + [a.calls for a in case.accepted_alternatives]:
                for call in calls:
                    args = call.arguments
                    for key, known in self.verified_categories.items():
                        values = ([args[key]] if args.get(key) else []) + (args.get('filters') or {}).get(key, [])
                        if any(value not in known for value in values):
                            raise ValueError(f'{case.id}: unverified reference category {key}.')
                    if args.get('start_date', self.scope.start_date) < self.scope.start_date or args.get('end_date', self.scope.end_date) > self.scope.end_date:
                        raise ValueError(f'{case.id}: reference tool filters exceed prepared scope.')
        return self


def load_dataset(path=DEFAULT_DATASET):
    return Dataset.model_validate(json.loads(Path(path).read_text()))


def canonical_call(call):
    """Only normalize differences the tools themselves treat as equivalent."""
    name, supplied = call['name'], call['arguments']
    args = copy.deepcopy(tool_contracts().get(name, {}).get('defaults', {}))
    args.update(copy.deepcopy(supplied))
    if name == 'analyze_complaints':
        args['group_by'] = args.get('group_by') or []
        args['filters'] = args.get('filters') or {}
        args['filters'] = {key: sorted(set(value.strip().lower() for value in values))
                           for key, values in sorted(args['filters'].items())}
    for key in ('company', 'product', 'issue', 'sub_issue', 'issue_keyword'):
        if isinstance(args.get(key), str):
            args[key] = args[key].strip().lower()
    # Optional absent sub-issue/keyword values have the same tool behavior as empty strings.
    for key in ('sub_issue', 'issue_keyword'):
        if key in args and args[key] is None:
            args[key] = ''
    if isinstance(args.get('question'), str):
        args['question'] = ' '.join(args['question'].split()).casefold()
    def sorted_dicts(value):
        if isinstance(value, dict):
            return {key: sorted_dicts(val) for key, val in sorted(value.items())}
        if isinstance(value, list):
            return [sorted_dicts(val) for val in value]
        return value
    return {'name': name, 'arguments': sorted_dicts(args)}

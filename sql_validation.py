"""Conservative AST validation and bounded execution for generated PostgreSQL SELECTs."""
import os
from datetime import date, datetime, timedelta
import calendar
import re
from decimal import Decimal
import psycopg
from psycopg.conninfo import make_conninfo
import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope
from sqlglot.optimizer.qualify import qualify
from sqlglot.lineage import lineage
from semantic import load_model


class SQLValidationError(ValueError):
    pass


def _column(expression):
    if isinstance(expression, (exp.Lower, exp.Cast)):
        return _column(expression.this)
    return expression.name.lower() if isinstance(expression, exp.Column) else None


def _literal(expression):
    if isinstance(expression, exp.Cast):
        return _literal(expression.this)
    return str(expression.this) if isinstance(expression, exp.Literal) else None


def validate_requested_coverage(question, coverage):
    """Reject explicit out-of-coverage calendar requests before a model can rewrite them."""
    first, last = date.fromisoformat(coverage['scope_start']), date.fromisoformat(coverage['scope_end'])
    dates = list(re.finditer(r'\b\d{4}-\d{2}-\d{2}\b', question))
    for match in dates:
        try:
            requested = date.fromisoformat(match.group())
        except ValueError as exc:
            raise SQLValidationError('Requested date is not a valid calendar date.') from exc
        # Interpret explicit boundaries, without allowing an out-of-range date
        # merely because the same question contains the word "before" elsewhere.
        prefix = question[:match.start()].lower().rstrip()
        boundary = re.search(r'(on or before|on or after|not before|not after|'
                             r'before|after|earlier than|later than|<=|>=|<|>)\s*$', prefix)
        kind = boundary.group(1) if boundary else ''
        suffix = question[match.end():]
        inclusive = re.match(r'\s*\(?inclusive\b', suffix, re.I)
        low, high = first, last
        if not inclusive:
            if kind in ('before', 'earlier than', '<'):
                high += timedelta(days=1)
            elif kind in ('after', 'later than', '>'):
                low -= timedelta(days=1)
        if not low <= requested <= high:
            raise SQLValidationError(f'Requested date is outside configured coverage ({first} to {last}).')
    months = 'January|February|March|April|May|June|July|August|September|October|November|December'
    # ISO dates were checked with their boundary semantics above.
    calendar_text = re.sub(r'\b\d{4}-\d{2}-\d{2}\b', 'DATE', question)
    years = re.findall(r'\b(?:in|during|for|year|from|through|to|since|' + months + r')\s+((?:19|20)\d{2})\b', calendar_text, re.I)
    for value in years:
        if not first.year <= int(value) <= last.year:
            raise SQLValidationError(f'Requested year is outside configured coverage ({first} to {last}).')


def validate_coverage(tree, coverage):
    """Check explicit date predicates, not whether arbitrary SQL answers the question."""
    first, last = date.fromisoformat(coverage['scope_start']), date.fromisoformat(coverage['scope_end'])
    for node in tree.walk():
        bounds = []
        if isinstance(node, exp.Between) and _column(node.this) in {'received_date', 'month'}:
            bounds = [(node.args['low'], first, last), (node.args['high'], first, last)]
        elif isinstance(node, (exp.EQ, exp.GT, exp.GTE, exp.LT, exp.LTE)):
            left, right, kind = node.this, node.expression, type(node)
            if _column(right) in {'received_date', 'month'}:
                left, right = right, left
                kind = {exp.GT:exp.LT, exp.GTE:exp.LTE, exp.LT:exp.GT, exp.LTE:exp.GTE}.get(kind, kind)
            if _column(left) in {'received_date', 'month'}:
                bounds = [(right, first - timedelta(days=1) if kind is exp.GT else first,
                           last + timedelta(days=1) if kind is exp.LT else last)]
            elif isinstance(left, exp.Extract) and str(left.this).upper() == 'YEAR':
                if _column(left.expression) == 'received_date' and kind is exp.EQ:
                    value = _literal(right)
                    if value and value.isdigit() and not first.year <= int(value) <= last.year:
                        raise SQLValidationError('Requested year is outside configured dataset coverage.')
        for expression, low, high in bounds:
            value = _literal(expression)
            if value and re.fullmatch(r'\d{4}-\d{2}-\d{2}', value):
                if not low <= date.fromisoformat(value) <= high:
                    raise SQLValidationError(f'Date predicate exceeds configured coverage {first} to {last}; do not report a population count outside coverage.')


def validate_growth_projection(tree, metrics):
    if 'monthly_growth_pct' not in metrics and not {'growth_pct', 'monthly_growth_pct'} & {n.lower() for n in tree.named_selects}:
        return
    # Follow output aliases/CTEs, allowing only direct values and rounding/casting.
    # A growth_pct reference in WHERE cannot legitimize a constant output.
    def supported(node):
        expression = node.expression
        if isinstance(expression, exp.Table):
            return (expression.db == 'analytics' and expression.name == 'monthly_metrics'
                    and node.name.split('.')[-1].strip('"') == 'growth_pct')
        expression = expression.this if isinstance(expression, exp.Alias) else expression
        while isinstance(expression, (exp.Cast, exp.Round, exp.Paren)):
            expression = expression.this
        return isinstance(expression, exp.Column) and len(node.downstream) == 1 and supported(node.downstream[0])
    valid_outputs = set()
    standard_names = {'growth_pct', 'monthly_growth_pct'}
    claimed_outputs = [name for name in tree.named_selects if name.lower() in standard_names]
    for name in tree.named_selects:
        try:
            # Duplicate names make lineage and result-column mapping ambiguous.
            if tree.named_selects.count(name) == 1 and supported(lineage(name, tree, dialect='postgres')):
                valid_outputs.add(name)
        except (ValueError, sqlglot.errors.SqlglotError):
            continue
    if (all(name in valid_outputs for name in claimed_outputs)
            and ('monthly_growth_pct' not in metrics or valid_outputs)):
        return
    raise SQLValidationError('Standardized monthly growth must project analytics.monthly_metrics.growth_pct (directly or rounded/cast), including through aliases/CTEs.')


def validate_category_predicates(tree, executor):
    """Validate literal category predicates against the whole corpus, not a date slice.

    Complex expressions remain the responsibility of SQL generation/evaluation.
    Probes use the same restricted executor and retain actual SQL case semantics.
    """
    fields = {'product', 'sub_product', 'company', 'issue', 'sub_issue', 'company_response'}
    for where in tree.find_all(exp.Where):
        owner = where.parent
        source = owner.args.get('from') if isinstance(owner, exp.Select) else None
        table = source.this if source else None
        if (not isinstance(table, exp.Table) or table.db != 'analytics'
                or table.name not in {'complaint_facts', 'monthly_metrics'} or owner.args.get('joins')):
            continue
        for node in where.walk():
            if node.find_ancestor(exp.Where) is not where:
                continue
            if not isinstance(node, (exp.EQ, exp.NEQ, exp.In)):
                continue
            # NOT IN / NOT (=) / != exclude values; their absence is valid.
            # Double negation is inclusion and must still validate the label.
            negative = isinstance(node, exp.NEQ)
            parent = node.parent
            while parent is not where:
                if isinstance(parent, exp.Not):
                    negative = not negative
                parent = parent.parent
            if negative:
                continue
            column = node.this
            values = node.expressions if isinstance(node, exp.In) else [node.expression]
            if isinstance(node, (exp.EQ, exp.NEQ)) and _column(column) not in fields:
                column, values = node.expression, [node.this]
            if _column(column) not in fields:
                continue
            if not values or any(_literal(v) is None for v in values):
                continue
            # Validate each IN member, rather than accepting a mixture of known and invented labels.
            if len(values) > 50:
                raise SQLValidationError('Use at most 50 explicit categorical values per predicate.')
            for value in values:
                predicate = exp.EQ(this=column.copy(), expression=value.copy())
                for reference in predicate.find_all(exp.Column):
                    reference.set('table', None)
                    reference.set('db', None)
                    reference.set('catalog', None)
                result = executor.execute('SELECT DISTINCT ' + _column(column)
                    + ' FROM analytics.complaint_facts WHERE ' + predicate.sql(dialect='postgres'))
                if not result['rows']:
                    raise SQLValidationError('Unknown or mismatched exact category value; resolve the stored label and comparison case instead of reporting zero.')


def population_scope(tree, coverage, products, executor=None, diagnostics=None):
    """Prove scope for simple population queries. Return None for complex SQL.

    This is evidence compatibility metadata, not an additional restriction on SQL.
    Queries whose population cannot be resolved can still run as SQL-only analyses.
    """
    def unresolved(reason):
        if diagnostics is not None:
            diagnostics.append(reason)
        return None

    tables = list(tree.find_all(exp.Table))
    if (not isinstance(tree, exp.Select) or len(tables) != 1 or (tree.args.get('with') or tree.args.get('with_'))
            or tree.args.get('joins') or list(tree.find_all(exp.Subquery))
            or any(isinstance(n, (exp.Filter, exp.Case, exp.If)) for n in tree.walk())
            or tables[0].name not in {'complaint_facts', 'monthly_metrics'}):
        return unresolved('unsupported_query_shape: scope proof requires one direct table, no CTE/subquery/join or conditional aggregate.')
    if tree.args.get('having') or tree.args.get('limit') or tree.args.get('offset') or list(tree.find_all(exp.Window)):
        return unresolved('unsupported_query_shape: HAVING, row restrictions and windows are not certified for combined evidence.')
    scope = {'start_date':coverage['scope_start'], 'end_date':coverage['scope_end'],
             'product': sorted(p.lower() for p in products)}
    where = tree.args.get('where')
    predicates = list(where.this.flatten()) if where and isinstance(where.this, exp.And) else [where.this] if where else []
    for predicate in predicates:
        # Scope labels represent original stored values. Stripping a cast can
        # change the population (e.g. CHAR(1) turns both Bank and B into B).
        # Only DATE casts of plain ISO date literals are needed for this proof.
        # Other transformations remain executable SQL, with unproved scope.
        for cast in predicate.find_all(exp.Cast):
            if not (isinstance(cast.this, exp.Literal) and cast.this.is_string
                    and re.fullmatch(r'\d{4}-\d{2}-\d{2}', cast.this.this)
                    and cast.args['to'].this == exp.DataType.Type.DATE):
                return unresolved('unsupported_scope_transformation: cast equivalence is not established for exact population filters.')
        field = _column(predicate.this) if hasattr(predicate, 'this') else None
        if field in {'company','product','issue','sub_issue','sub_product','company_response'}:
            if isinstance(predicate, exp.EQ):
                values = [_literal(predicate.expression)]
            elif isinstance(predicate, exp.ILike):
                literal = predicate.expression
                if (not isinstance(predicate.this, exp.Column) or not isinstance(literal, exp.Literal)
                        or not literal.is_string or not literal.this.isascii()
                        or any(c in literal.this for c in ('%', '_', chr(92)))):
                    return unresolved('unsupported_ilike: only plain-column ASCII literals without wildcards or escapes are supported.')
                if executor is None:
                    return unresolved('unverified_ilike: database label resolution is required.')
                probe = predicate.copy()
                probe.this.set('table', None)
                probe.this.set('db', None)
                probe.this.set('catalog', None)
                try:
                    result = executor.execute('SELECT DISTINCT ' + field
                        + ' FROM analytics.complaint_facts WHERE ' + probe.sql(dialect='postgres')
                        + ' ORDER BY ' + field + ' LIMIT 51')
                except Exception:
                    return unresolved('unverified_ilike: database label resolution failed.')
                values = [row.get(field) for row in result.get('rows', [])]
                if (result.get('status', 'ok') != 'ok' or result.get('error') or result.get('truncated')
                        or not 1 <= len(values) <= 50
                        or any(not isinstance(v, str) or not v or not v.isascii() for v in values)
                        or (coverage.get('revision') is not None
                            and result.get('dataset_revision') != coverage['revision'])):
                    return unresolved('unverified_ilike: labels are empty, incomplete, unsupported or from another dataset revision.')
                # Verify canonical equality selects precisely the same stored label set.
                equality = exp.EQ(this=exp.Lower(this=exp.column(field)),
                                  expression=exp.Literal.string(literal.this.lower()))
                try:
                    canonical = executor.execute('SELECT DISTINCT ' + field
                        + ' FROM analytics.complaint_facts WHERE ' + equality.sql(dialect='postgres')
                        + ' ORDER BY ' + field + ' LIMIT 51')
                except Exception:
                    return unresolved('unverified_ilike: canonical comparison could not be checked.')
                if (canonical.get('error') or canonical.get('status', 'ok') != 'ok' or canonical.get('truncated')
                        or {row.get(field) for row in canonical.get('rows', [])} != set(values)
                        or any(v.lower() != literal.this.lower() for v in values)
                        or (coverage.get('revision') is not None
                            and canonical.get('dataset_revision') != coverage['revision'])):
                    return unresolved('unverified_ilike: database matching differs from canonical scope equality.')
            elif isinstance(predicate, exp.In) and not predicate.args.get('query'):
                values = [_literal(v) for v in predicate.expressions]
            else:
                return unresolved('unsupported_scope_predicate: cannot prove this filter.')
            if any(v is None for v in values):
                return unresolved('unsupported_scope_predicate: cannot prove this filter.')
            values = sorted(set(v.lower() for v in values))
            if field in scope:
                values = sorted(set(scope[field]) & set(values))
            scope[field] = values
        elif field in {'received_date','month'}:
            def day(value):
                literal = _literal(value)
                return date.fromisoformat(literal) if literal else None
            def month_end(value):
                return value.replace(day=calendar.monthrange(value.year, value.month)[1])
            try:
                if isinstance(predicate, exp.Between):
                    low, high = day(predicate.args['low']), day(predicate.args['high'])
                    if field == 'month': high = month_end(high)
                else:
                    value = day(predicate.expression)
                    low, high = None, None
                    if value is None: return unresolved('unsupported_date_predicate')
                    if isinstance(predicate, exp.EQ):
                        low, high = value, month_end(value) if field == 'month' else value
                    elif isinstance(predicate, exp.GTE): low = value
                    elif isinstance(predicate, exp.GT): low = (month_end(value) if field == 'month' else value) + timedelta(days=1)
                    elif isinstance(predicate, exp.LTE): high = month_end(value) if field == 'month' else value
                    elif isinstance(predicate, exp.LT): high = value - timedelta(days=1)
                    else: return unresolved('unsupported_date_predicate')
                if low: scope['start_date'] = max(scope['start_date'], low.isoformat())
                if high: scope['end_date'] = min(scope['end_date'], high.isoformat())
            except (ValueError, TypeError, AttributeError):
                return unresolved('unsupported_scope_predicate: cannot prove this filter.')
        else:
            return unresolved('unsupported_scope_predicate: cannot prove this filter.')
    return scope


SAFE_FUNCTIONS = {
    'COUNT','SUM','AVG','MIN','MAX','ROUND','ABS','CEIL','FLOOR','COALESCE','NULLIF',
    'CAST','LOWER','UPPER','LENGTH','TRIM','SUBSTRING','STR_POSITION',
    'TO_CHAR','TIMESTAMP_TRUNC','DATE_TRUNC','EXTRACT','LAG','LEAD','ROW_NUMBER',
    'RANK','DENSE_RANK','FIRST_VALUE','LAST_VALUE','CASE','IF','EXISTS','CURRENT_DATE',
}
SAFE_NODES = {
    'Select','Union','Intersect','Except','With','CTE','Subquery','Table','TableAlias',
    'From','Join','Where','Group','Having','Order','Ordered','Limit','Offset',
    'Alias','Column','Identifier','Literal','Star','Distinct','Paren',
    'And','Or','Not','EQ','NEQ','GT','GTE','LT','LTE','Is','In','Between',
    'Like','ILike','Escape','Add','Sub','Mul','Div','Mod','Neg','DPipe',
    'Null','Boolean','Tuple','Window','WindowSpec','Filter','DataType','DataTypeParam',
    'Interval','Var',
}
SAFE_TYPES = {'TEXT','VARCHAR','CHAR','DATE','TIMESTAMP','TIMESTAMPTZ','INT','BIGINT',
              'SMALLINT','DECIMAL','DOUBLE','FLOAT','BOOLEAN'}


def validate_sql(query: str) -> str:
    if not isinstance(query, str) or not query.strip() or len(query) > 20000:
        raise SQLValidationError('SQL must be nonempty and at most 20,000 characters.')
    try:
        parsed = sqlglot.parse(query, read='postgres')
    except sqlglot.errors.ParseError as exc:
        raise SQLValidationError('SQL could not be parsed as PostgreSQL.') from exc
    if len(parsed) != 1 or not isinstance(parsed[0], (exp.Select, exp.SetOperation)):
        raise SQLValidationError('Exactly one SELECT query is allowed.')
    tree = parsed[0]
    nodes = list(tree.walk())
    if len(nodes) > 800:
        raise SQLValidationError('Query structure exceeds the complexity limit.')
    for node in nodes:
        if isinstance(node, exp.With) and node.args.get('recursive'):
            raise SQLValidationError('Recursive CTEs are not allowed.')
        if type(node).__name__ in SAFE_NODES:
            pass
        elif isinstance(node, exp.Func):
            name = node.name.upper() if isinstance(node, exp.Anonymous) else node.sql_name()
            if name not in SAFE_FUNCTIONS:
                raise SQLValidationError(f'Function {name} is not authorized.')
        else:
            raise SQLValidationError(f'SQL construct {type(node).__name__} is not authorized.')
        if isinstance(node, exp.DataType) and node.this.value not in SAFE_TYPES:
            raise SQLValidationError(f'Cast type {node.this.value} is not authorized.')
    model = load_model()
    allowed = set(model['views'])
    base_tables = []
    for scope in traverse_scope(tree):
        for source in scope.sources.values():
            if isinstance(source, exp.Table):
                if (source.catalog or source.db != 'analytics' or source.name not in allowed or
                        not isinstance(source.this, exp.Identifier)):
                    raise SQLValidationError('Queries may reference only the authorized analytics views.')
                base_tables.append(source)
    if not base_tables:
        raise SQLValidationError('Query must reference an authorized analytics view.')
    # Validate column names, aliases and CTE scopes before PostgreSQL receives the query.
    schema = {'analytics': {name: {col:definition['type'].upper() for col,definition in spec['columns'].items()} for name,spec in model['views'].items()}}
    try:
        qualify(tree.copy(), dialect='postgres', schema=schema, infer_schema=False,
                validate_qualify_columns=True)
    except Exception as exc:
        raise SQLValidationError('Unknown or ambiguous column reference: ' + str(exc)[:300]) from exc
    return tree.sql(dialect='postgres')


def reader_url():
    if os.getenv('ANALYTICS_DATABASE_URL'):
        return os.environ['ANALYTICS_DATABASE_URL']
    password = os.getenv('POSTGRES_READER_PASSWORD')
    if not password:
        raise ValueError('Configure POSTGRES_READER_PASSWORD and run semantic.py before using text-to-SQL.')
    return make_conninfo(host=os.getenv('POSTGRES_HOST','127.0.0.1'), port=os.getenv('POSTGRES_PORT','5432'),
                         dbname=os.getenv('POSTGRES_DB','complaints'),
                         user=os.getenv('POSTGRES_READER_USER','complaints_reader'), password=password)


def json_value(value):
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return float(value)
    return value


class SQLExecutor:
    def __init__(self, db_url=None, row_limit=200, timeout_ms=8000):
        self.db_url = db_url
        self.row_limit = max(1, min(int(row_limit), 500))
        self.timeout_ms = max(1, min(int(timeout_ms), 15000))

    def connect(self):
        conn = psycopg.connect(self.db_url or reader_url(), connect_timeout=5,
            application_name='complaint_text_to_sql',
            options=f'-c search_path=pg_catalog,analytics -c statement_timeout={self.timeout_ms} -c lock_timeout=1000 -c idle_in_transaction_session_timeout=10000')
        conn.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
        conn.read_only = True
        return conn

    def execute(self, query):
        validated = validate_sql(query)
        limit = sqlglot.parse_one(validated, read='postgres').args.get('limit')
        literal = limit.expression if isinstance(limit, exp.Limit) else None
        query_limit = (int(literal.this) if isinstance(literal, exp.Literal)
                       and not literal.is_string and str(literal.this).isdigit() else None)
        with self.connect() as conn:
            role = conn.execute('SELECT rolsuper, rolcreatedb, rolcreaterole, rolbypassrls FROM pg_roles WHERE rolname=current_user').fetchone()
            if not role or any(role):
                raise SQLValidationError('Generated SQL requires a restricted non-administrator database role.')
            # Refuse accidental use of the ingestion account even if its transaction is read-only.
            if conn.execute("SELECT has_table_privilege(current_user,'public.complaints','SELECT,INSERT,UPDATE,DELETE,TRUNCATE')").fetchone()[0]:
                raise SQLValidationError('Generated SQL role must have no direct access to the complaints base table.')
            for name in load_model()['views']:
                if conn.execute('SELECT has_table_privilege(current_user,%s,\'INSERT,UPDATE,DELETE,TRUNCATE\')', (f'analytics.{name}',)).fetchone()[0]:
                    raise SQLValidationError('Generated SQL role must not have view write privileges.')
            # EXPLAIN does not execute the query. PostgreSQL additionally validates types and names.
            conn.execute('EXPLAIN (FORMAT JSON) ' + validated).fetchone()
            bounded = f'SELECT * FROM ({validated}) AS bounded_result LIMIT {self.row_limit+1}'
            cur = conn.execute(bounded)
            columns = [c.name for c in cur.description]
            if len(columns) != len(set(columns)):
                raise SQLValidationError('Result columns must have distinct aliases.')
            rows = cur.fetchall()
            revision = conn.execute("SELECT revision FROM analytics.dataset_info").fetchone()[0]
        return {'status':'ok','sql':validated,'columns':columns,'dataset_revision':revision,
                'rows':[{key:json_value(value) for key,value in zip(columns,row)} for row in rows[:self.row_limit]],
                'truncated':len(rows)>self.row_limit, 'row_limit':self.row_limit, 'query_limit':query_limit,
                'execution_mode':'restricted PostgreSQL role; read-only transaction'}

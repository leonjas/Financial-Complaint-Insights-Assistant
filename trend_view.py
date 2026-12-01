"""User-facing presentation of one verified complaint trend."""
from calendar import monthrange
from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import List, Optional


def percent_text(value):
    if value is None:
        return '—'
    return f'{value:.2f}%'.replace('-', '−')


@dataclass
class TrendView:
    summary: str
    period: str
    labels: List[str]
    rows: list
    total_note: str

    def table(self):
        if len(self.rows) == 2:
            return ''
        lines = [f'| {self.period} | Complaints | Change in complaints | Change (%) |', '|---|---:|---:|---:|']
        for label, row in zip(self.labels[:20], self.rows[:20]):
            delta = row.get('count_change')
            change = '—' if delta is None else f'{delta:,}'.replace('-', '−')
            lines.append(f"| {label} | {row['complaint_count']:,} | {change} | {percent_text(row['percentage_change'])} |")
        if len(self.rows) > 20:
            lines.append('\nFirst 20 periods shown. The chart and Analysis Details cover the full range.')
        return '\n'.join(lines)

    def answer(self):
        return '\n\n'.join(filter(None, [self.summary, self.table(), self.total_note]))


def complaint_trend_view(calls) -> Optional[TrendView]:
    if len(calls) != 1 or calls[0].get('tool_name') != 'get_complaint_trend':
        return None
    result = calls[0].get('result') or {}
    rows = result.get('rows')
    period = {'month': 'Month', 'week': 'Week of', 'day': 'Date'}.get(result.get('frequency'))
    if not period or not rows or result.get('error') or result.get('status', 'ok') != 'ok' or result.get('truncated'):
        return None
    if type(result.get('total_count')) is not int:
        return None
    labels = []
    try:
        for row in rows:
            if type(row.get('complaint_count')) is not int or 'percentage_change' not in row:
                return None
            pct = row['percentage_change']
            if pct is not None and (type(pct) not in (int, float) or not isfinite(pct)):
                return None
            bucket = date.fromisoformat(row['bucket'] + ('-01' if period == 'Month' else ''))
            label = bucket.strftime('%B %Y' if period == 'Month' else '%B %d, %Y')
            labels.append('Week of ' + label if period == 'Week of' else label)
    except (KeyError, TypeError, ValueError):
        return None

    subject = 'Credit-card complaints' if str(result.get('product', '')).strip().lower() == 'credit card' else 'Complaints'
    total_note = ''
    if len(rows) == 2:
        first, last = (row['complaint_count'] for row in rows)
        pct = rows[1]['percentage_change']
        delta = last - first
        interval = f'from {labels[0]} to {labels[1]}'
        if delta == 0:
            summary = f'{subject} held steady at **{first:,}** {interval}.'
            if pct is not None:
                summary += f' The change was **{pct:.2f}%**.'
        else:
            direction = 'increased' if delta > 0 else 'decreased'
            movement = 'rising' if delta > 0 else 'falling'
            by = '' if pct is None else f' by **{abs(pct):.2f}%**'
            difference = 'more' if delta > 0 else 'fewer'
            noun = 'complaint' if abs(delta) == 1 else 'complaints'
            summary = (f'{subject} {direction}{by} {interval}, {movement} from **{first:,}** to **{last:,}** '
                       f'({abs(delta):,} {difference} {noun}).')
        if pct is None:
            summary += ' Percentage change is undefined because the starting count was zero.' if first == 0 else ' Percentage change is unavailable.'
        unit = {'Month': 'months', 'Week of': 'weeks', 'Date': 'days'}[period]
        total_note = f"Total across both {unit}: **{result['total_count']:,}** complaints."
    elif len(rows) == 1:
        summary = f"{subject} totaled **{result['total_count']:,}** for the selected period."
    else:
        summary = (f"{subject} started at **{rows[0]['complaint_count']:,}** in the first period "
                   f"({labels[0]}) and ended at **{rows[-1]['complaint_count']:,}** in the last ({labels[-1]}).")
        total_note = f"Total across all periods: **{result['total_count']:,}** complaints."

    if result.get('effective_start_date') and result.get('effective_end_date'):
        start, end = (date.fromisoformat(result[k]) for k in ('effective_start_date', 'effective_end_date'))
        partial_month = period == 'Month' and (start.day != 1 or end.day != monthrange(end.year, end.month)[1])
        partial_week = period == 'Week of' and (start.weekday() != 0 or end.weekday() != 6)
        if partial_month or partial_week:
            summary += f" Counts cover {start:%B %d, %Y} through {end:%B %d, %Y}, including partial periods."
    return TrendView(summary, period, labels, rows, total_note)

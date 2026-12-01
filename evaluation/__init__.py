"""Shared evaluation references, utilities, and metric-specific workflows."""

from pathlib import Path

# Keep the original command paths for grouped studies and response-quality metrics.
__path__.append(str(Path(__file__).with_name('studies')))
__path__.append(str(Path(__file__).with_name('response_quality')))

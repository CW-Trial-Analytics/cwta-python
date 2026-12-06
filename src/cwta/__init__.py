"""Chauhan Weighted Trajectory Analysis.

Compare two arms of a clinical trial whose patients move between ordered states, such as
toxicity grades or tumor response, using every change in state rather than only the time
to a first event.
"""

from ._version import __version__
from .analysis import AnalysisResult, analyze, weighted_logrank_test
from .data import build_states
from .template import analyze_template

__all__ = [
    "AnalysisResult",
    "__version__",
    "analyze",
    "analyze_template",
    "build_states",
    "weighted_logrank_test",
]

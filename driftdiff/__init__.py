"""driftdiff: see what changed between two versions of a dataset."""

from driftdiff.compare import compare
from driftdiff.result import CompareResult

__all__ = ["compare", "CompareResult"]
__version__ = "0.1.0"

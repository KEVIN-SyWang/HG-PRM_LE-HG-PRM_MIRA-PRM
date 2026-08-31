"""Canonical  entry point for Experiment 3.

The implementation lives in ``exp3_matched_budget_impl``.  A deprecated
``exp3_sparse_initialization`` wrapper is retained only for command compatibility.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.exp3_matched_budget_impl import run


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["quick", "paper"], default="quick"
    )
    arguments = parser.parse_args()
    run(arguments.mode)

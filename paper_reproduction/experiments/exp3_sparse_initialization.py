"""Deprecated compatibility entry point for the old Experiment-3 name.

Use ``experiments.exp3_matched_budget`` in new scripts.
"""

from experiments.exp3_matched_budget_impl import run


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["quick", "paper"], default="quick")
    args = parser.parse_args()
    run(args.mode)

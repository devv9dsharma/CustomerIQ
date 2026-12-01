"""Generate synthetic CustomerIQ data, train, evaluate and export a local dashboard."""

import argparse
from pathlib import Path

from threadpoolctl import threadpool_limits

from .workflow import run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs"), help="directory for generated runs")
    parser.add_argument("--customers", type=int, default=5000, help="synthetic customer count (minimum 50)")
    parser.add_argument("--seed", type=int, default=42, help="unsigned 32-bit generator seed")
    parser.add_argument("--budget-percent", type=int, default=10, help="contact budget as an integer percent")
    args = parser.parse_args()
    if args.customers < 50 or not 0 <= args.seed < 2**32 or not 1 <= args.budget_percent <= 100:
        parser.error("require customers ≥ 50, an unsigned 32-bit seed and a budget percent from 1 to 100")
    with threadpool_limits(limits=1):
        try:
            path = run(args.output, args.customers, args.seed, args.budget_percent)
        except (OSError, ValueError, RuntimeError) as error:
            parser.exit(1, f"CustomerIQ: {error}\n")
    print(f"Dashboard: {path / 'index.html'}\nRun manifest: {path / 'manifest.json'}")


if __name__ == "__main__":
    main()

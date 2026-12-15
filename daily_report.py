"""Create a daily JSON report from the local radar SQLite history.

Example: python daily_report.py --date 2026-07-19
"""
from __future__ import annotations

import argparse
from pathlib import Path

from app.analytics import DataAnalytics


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a daily radar health report")
    parser.add_argument("--date", help="Report date in YYYY-MM-DD; defaults to today")
    parser.add_argument("--database", type=Path, default=Path(__file__).parent / "results" / "detections.sqlite3")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results" / "daily_report.json")
    args = parser.parse_args()
    output = DataAnalytics(args.database).write_daily_report(args.output, args.date)
    print(output)


if __name__ == "__main__":
    main()

"""Append operator-supplied summary only; never reads evidence/metric/data files."""
import argparse
from datetime import date, datetime, timedelta, timezone
from pathlib import Path


def cell(value):
    if not value.strip() or any(c in value for c in "\r\n\t") or len(value) > 2000:
        raise ValueError("provide a nonempty single-line summary, not file contents")
    if value.lstrip().startswith(("{", "[")):
        raise ValueError("JSON/array contents are not a decision summary")
    return value.strip().replace("|", "\\|")


def append_decision(path, decision, alternatives, evidence, day=None):
    day = day or datetime.now(timezone(timedelta(hours=5, minutes=30))).date().isoformat()
    date.fromisoformat(day)
    row = "| " + " | ".join([cell(decision), cell(alternatives), cell(evidence), day]) + " |\n"
    path = Path(path)
    if path.suffix != ".md":
        raise ValueError("decision log must be an existing Markdown table, never a metric/data file")
    current = path.read_text(encoding="utf-8")
    if "| Decision | Alternatives | Evidence | Date |" not in current:
        raise ValueError("decision log table header not found")
    with path.open("a", encoding="utf-8") as fh:
        fh.write(("" if current.endswith("\n") else "\n") + row)
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True)
    parser.add_argument("--decision", required=True)
    parser.add_argument("--alternatives", required=True)
    parser.add_argument("--evidence", required=True, help="single-line operator summary, never a file pathname to read")
    parser.add_argument("--date")
    args = parser.parse_args(argv)
    append_decision(args.log, args.decision, args.alternatives, args.evidence, args.date)


if __name__ == "__main__":
    main()

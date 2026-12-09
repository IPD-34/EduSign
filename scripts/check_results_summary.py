"""Reject unresolved result slots in a final summary."""
import argparse
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--final', required=True, type=Path)
    args = parser.parse_args(argv)
    if '[RESULT:' in args.final.read_text(encoding='utf-8'):
        parser.exit(1, 'Unresolved result slot\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

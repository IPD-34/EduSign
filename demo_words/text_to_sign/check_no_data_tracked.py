"""Report prohibited data paths present in Git's index without reading them."""

import subprocess
import sys
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[2]


def prohibited(path):
    normalized = path.casefold()
    parts = PurePosixPath(normalized).parts
    name = parts[-1]
    return (name.endswith((".mp4", ".npy", ".npz", ".pkl"))
            or normalized.startswith("demo_words/text_to_sign/data/")
            or name in {"review_log.csv", "round_trip_results.csv"}
            or (name.startswith("sign_index") and name.endswith(".csv"))
            or any(part.startswith("landmarks_for_krupa") for part in parts)
            or normalized == "handoff_data/c1_references.csv")


def main():
    print("Python:", sys.version)
    result = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, stdout=subprocess.PIPE)
    paths = [item.decode("utf-8", errors="surrogateescape") for item in result.stdout.split(b"\0") if item]
    offenders = sorted(path for path in paths if prohibited(path))
    if offenders:
        print("Tracked data offenders:")
        for path in offenders:
            print(path)
        return 1
    print("clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())

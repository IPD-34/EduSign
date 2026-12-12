"""Step 3: gloss list, built the way ST-GCN/asl_citizen_dataset_pose.py builds it."""
import csv
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


def main():
    with open(DATA / "csv" / "train.csv", "r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        assert header[2] == "Gloss", header
        glosses = sorted({row[2].strip() for row in reader})
    (DATA / "gloss_list.txt").write_text("\n".join(glosses) + "\n", encoding="utf-8")
    print("length:", len(glosses))
    print("first 10:", glosses[:10])


if __name__ == "__main__":
    main()

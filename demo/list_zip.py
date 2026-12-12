"""Step 2: list the remote ASL_Citizen.zip and download only the CSV files."""
import csv
import posixpath
from pathlib import Path

from remotezip import RemoteZip

URL = "https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CSV_DIR = DATA / "csv"


def main():
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    with RemoteZip(URL, support_suffix_range=False) as z:
        names = z.namelist()
        (DATA / "zip_names.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
        print("count:", len(names))
        print("first 10:", *names[:10], sep="\n  ")
        csvs = [n for n in names if n.lower().endswith(".csv")]
        print("CSV files:", *csvs, sep="\n  ")
        bases = [posixpath.basename(n) for n in csvs]
        assert len(set(bases)) == len(bases), "CSV base names collide"
        for n, b in zip(csvs, bases):
            (CSV_DIR / b).write_bytes(z.read(n))

    for p in sorted(CSV_DIR.glob("*.csv")):
        with open(p, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        print(f"{p.name}: columns={rows[0]} rows={len(rows) - 1}")
        print("  first row:", rows[1])


if __name__ == "__main__":
    main()

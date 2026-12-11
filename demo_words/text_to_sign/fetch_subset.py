"""Select and retrieve one ASL Citizen clip per requested word."""

import argparse
import ast
import csv
import importlib.metadata
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path, PurePosixPath

from remotezip import RemoteZip
from tqdm import tqdm


URL = "https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"
DATA = Path(__file__).resolve().parent / "data"
SOURCE = Path(__file__).resolve().parents[2] / "pick_subset.py"
REQUIRED = {"Participant ID", "Video file", "Gloss"}


def wanted_words():
    source = SOURCE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(SOURCE))
    sentences = None
    key_function = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "SENTENCES" for t in node.targets):
            sentences = ast.literal_eval(node.value)
        if isinstance(node, ast.FunctionDef) and node.name == "key":
            key_function = node
    expected = ast.parse('def key(text):\n    return re.sub(r"[^a-z]", "", text.lower())\n').body[0]
    if not isinstance(sentences, str) or key_function is None or ast.dump(key_function, include_attributes=False) != ast.dump(expected, include_attributes=False):
        raise ValueError("Could not verify SENTENCES and key() in pick_subset.py")
    return list(dict.fromkeys(sentences.split()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="stop after writing the subset and mapping entries")
    parser.add_argument("--clips-per-word", type=int, default=1)
    args = parser.parse_args()
    if args.clips_per_word < 1:
        parser.error("--clips-per-word must be at least 1")
    print("Python", sys.version, flush=True)
    for package in ("remotezip", "tqdm"):
        print(package, importlib.metadata.version(package), flush=True)

    videos = DATA / "videos"
    if videos.is_dir():
        for part in videos.glob("*.part"):
            part.unlink()

    with RemoteZip(URL, support_suffix_range=False) as archive:
        names = archive.namelist()
        print("entry count:", len(names))
        print("first 10 entries:", *names[:10], sep="\n")
        csv_names = [name for name in names if name.lower().endswith(".csv")]
        print("CSV entries:", *csv_names, sep="\n", flush=True)
        splits = {}
        for name in csv_names:
            stem = PurePosixPath(name).stem.casefold()
            if stem in ("train", "val", "test"):
                if stem in splits:
                    raise ValueError(f"Multiple CSV entries for split {stem}: {splits[stem]!r}, {name!r}")
                splits[stem] = name
        if set(splits) != {"train", "val", "test"}:
            raise ValueError(f"Expected exactly train, val and test CSV entries; found {splits}")

        metadata = DATA / "meta"
        metadata.mkdir(parents=True, exist_ok=True)
        rows = []
        for split in ("train", "val", "test"):
            path = metadata / PurePosixPath(splits[split]).name
            with archive.open(splits[split]) as source, path.open("wb") as output:
                shutil.copyfileobj(source, output)
            with path.open(newline="", encoding="utf-8-sig") as source:
                reader = csv.DictReader(source)
                print(split, "columns:", reader.fieldnames, flush=True)
                if reader.fieldnames is None or not REQUIRED.issubset(reader.fieldnames):
                    raise ValueError(f"{split} CSV missing required columns {sorted(REQUIRED)}; got {reader.fieldnames}")
                split_rows = list(reader)
            print(split, "row count:", len(split_rows))
            print(split, "first 10 rows (required columns):", [{k: row[k] for k in sorted(REQUIRED)} for row in split_rows[:10]], flush=True)
            rows.extend((split, row) for row in split_rows)

        words = wanted_words()
        by_key = defaultdict(lambda: defaultdict(list))
        for split, row in rows:
            by_key[re.sub(r"[^a-z]", "", row["Gloss"].lower())][row["Gloss"]].append((split, row))
        picked = []
        missing = []
        for word in words:
            options = sorted(by_key.get(word, {}), key=lambda gloss: (any(not char.isalnum() for char in gloss), gloss))
            if not options:
                missing.append(word)
                continue
            if len(options) > 1:
                print("variants for", word, options, "->", options[0])
            selected = sorted(by_key[word][options[0]], key=lambda item: (item[1]["Video file"], item[0]))[:args.clips_per_word]
            for rank, (split, row) in enumerate(selected, 1):
                picked.append({"word": word, "gloss": options[0], "Video file": row["Video file"],
                               "Participant ID": row["Participant ID"], "split": split, "clip_rank": rank})

        with (DATA / "subset.csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=["word", "gloss", "Video file", "Participant ID", "split", "clip_rank"])
            writer.writeheader()
            writer.writerows(picked)
        print("matched count:", len(picked))
        print("MISSING:", missing)
        by_name = defaultdict(list)
        for name in names:
            if not name.endswith("/"):
                by_name[PurePosixPath(name).name].append(name)
        mapping = {}
        not_found = []
        for row in picked:
            video = row["Video file"]
            if PurePosixPath(video).name != video or "\\" in video:
                raise ValueError(f"Video file is not a basename: {video!r}")
            matches = by_name.get(video, [])
            if not matches:
                not_found.append(video)
            elif len(matches) > 1:
                raise ValueError(f"Ambiguous archive entries for {video!r}: {matches}")
            else:
                mapping[video] = matches[0]
        print("archive entries not found:", not_found, flush=True)
        if not_found:
            raise ValueError(f"{len(not_found)} selected video entries were not found")
        if args.dry_run:
            print("dry run: no clips downloaded")
            return
        videos.mkdir(parents=True, exist_ok=True)
        total = 0
        already_present = 0
        downloaded = 0
        failed = []
        for video, entry in tqdm(mapping.items(), desc="Downloading clips", unit="clip"):
            path = videos / video
            expected_size = archive.getinfo(entry).file_size
            if path.is_file() and path.stat().st_size == expected_size:
                already_present += 1
                continue
            part = videos / (video + ".part")
            for attempt in range(3):
                try:
                    with archive.open(entry) as source, part.open("wb") as output:
                        shutil.copyfileobj(source, output)
                    actual_size = part.stat().st_size
                    if actual_size != expected_size:
                        raise ValueError(f"size mismatch: expected {expected_size}, got {actual_size}")
                    part.replace(path)
                    total += actual_size
                    downloaded += 1
                    break
                except Exception as error:
                    part.unlink(missing_ok=True)
                    if attempt == 2:
                        failed.append((video, str(error)))
                    else:
                        time.sleep(2)
        print("clips already present:", already_present, "newly downloaded:", downloaded,
              "total MB downloaded this run:", round(total / 1_000_000, 2))
        print("failed clips:", failed)


if __name__ == "__main__":
    main()

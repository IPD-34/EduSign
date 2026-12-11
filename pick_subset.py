import csv, re, shutil, sys
from collections import defaultdict
from pathlib import Path

# usage: python pick_subset.py <videos folder> <splits CSV folder> <landmarks folder>

SENTENCES = """
hello how are you
i am fine thank you
my name what
what your name
nice meet you
where you live
i live home
how old you
who your teacher
i am student
i go school
i go college
i go work
i like my friend
i love my family
mother father brother sister
grandmother grandfather baby child
man woman boy girl
husband wife son daughter
please help me
can you help
i want water
i need food
i want drink milk coffee tea
eat breakfast lunch dinner
apple banana bread rice
where bathroom
i not understand
again please slow
you know sign language
i learn english
we read book
please write paper
what time now
see you tomorrow
yesterday today tonight
morning afternoon night
week month year
monday tuesday wednesday thursday friday saturday sunday
i feel happy sad
he tired sick hurt
she angry scared excited
sorry i late
yes no maybe
good bad
big small hot cold
new old fast easy hard
why you here there
when we start finish
stop wait come go
sit stand walk run
sleep play watch look
give take buy pay money
call phone computer
car bus train
doctor hospital medicine
house room door
want need have like
think remember forget
one two three four five
red blue green black white
"""
CLIPS_PER_WORD = 3

def key(text):
    return re.sub(r"[^a-z]", "", text.lower())

def base(name):
    return name.split(".")[0]

if len(sys.argv) != 4:
    sys.exit("usage: python pick_subset.py <videos folder> <splits CSV folder> <landmarks folder>")

out = Path("subset")
if out.exists() or Path("subset.zip").exists():
    sys.exit("'subset' folder or subset.zip already exists. Rename or delete it, then rerun.")

print("python", sys.version.split()[0])
videos = {p.name: p for p in Path(sys.argv[1]).rglob("*.mp4")}

lm = defaultdict(list)
for p in Path(sys.argv[3]).rglob("*"):
    if p.is_file():
        lm[base(p.name)].append(p)
print("landmark files:", sum(len(v) for v in lm.values()))
print("sample landmark names:", [p.name for v in list(lm.values())[:10] for p in v][:10])

rows = []
need = {"Participant ID", "Video file", "Gloss"}
for f in sorted(Path(sys.argv[2]).glob("*.csv")):
    with open(f, newline="", encoding="utf-8-sig") as h:
        r = csv.DictReader(h)
        print(f.name, r.fieldnames)
        if not need <= set(r.fieldnames or []):
            sys.exit("Column names differ. Send me the line above.")
        rows += [dict(x, split=f.stem) for x in r]

by_gloss = defaultdict(list)
for x in rows:
    if x["Video file"] in videos:
        by_gloss[x["Gloss"]].append(x)

if not by_gloss:
    sys.exit(f"No matches. videos: {len(videos)}, CSV rows: {len(rows)}. Check both folders.")

found = defaultdict(list)
for g in by_gloss:
    found[key(g)].append(g)

words = list(dict.fromkeys(SENTENCES.split()))
chosen = {}
for w in words:
    if w in found:
        options = sorted(found[w])
        chosen[w] = max(options, key=lambda g: len(by_gloss[g]))
        if len(options) > 1:
            print("variants for", w, options, "-> using", chosen[w])

picked = []
for w, g in chosen.items():
    for x in sorted(by_gloss[g], key=lambda x: x["Video file"])[:CLIPS_PER_WORD]:
        picked.append(dict(x, word=w))

with_lm = [x for x in picked if base(x["Video file"]) in lm]
print("clips picked:", len(picked), "| with landmark file:", len(with_lm), "| without:", len(picked) - len(with_lm))
if not with_lm:
    sys.exit("No landmark file matches any picked video. Send me the sample landmark names above and these video names: " + str([x["Video file"] for x in picked[:10]]))

(out / "videos").mkdir(parents=True)
(out / "landmarks").mkdir()
for x in picked:
    shutil.copy2(videos[x["Video file"]], out / "videos")
    for p in lm.get(base(x["Video file"]), []):
        shutil.copy2(p, out / "landmarks")

with open(out / "subset.csv", "w", newline="", encoding="utf-8") as h:
    wr = csv.DictWriter(h, fieldnames=list(picked[0]), extrasaction="ignore")
    wr.writeheader()
    wr.writerows(picked)

complete = [s for s in SENTENCES.strip().splitlines()
            if all(w in chosen for w in s.split())]
(out / "sentences.txt").write_text("\n".join(complete), encoding="utf-8")

shutil.make_archive("subset", "zip", out)

print("local videos:", len(videos), "| glosses covered:", len(by_gloss))
print("wanted:", len(words), "| found:", len(chosen), "| clips:", len(picked))
print("complete sentences:", len(complete))
print("zip size MB:", round(Path("subset.zip").stat().st_size / 1e6))
print("MISSING:", [w for w in words if w not in chosen])
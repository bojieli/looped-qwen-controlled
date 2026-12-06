"""Second prompt pool: NuminaMath-CoT (public training set, released 2024-07) -- sources amc_aime and olympiads, only problems whose
reference solution ends in a plain numeric \\boxed{} answer (or an option letter for AMC). AIME 2024 items are removed here by
exact/8-gram match (AIME 2025 postdates the dataset); the full eval-overlap check runs again at merge time.
usage: python -I build_pool2.py <numina dir> <aime.csv> <pool1.jsonl> <out.jsonl>"""
import csv, glob, json, random, re, sys
import pyarrow.parquet as pq
sys.path.insert(0, "/home/ubuntu/loopedqwen-src/tools")
import benchlib
nd, aime_csv, pool1, out = sys.argv[1:5]
norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()
def grams(t, n=8):
    w = re.findall(r"[a-z0-9]+", t.lower()); return {" ".join(w[i:i+n]) for i in range(len(w) - n + 1)}
csv.field_size_limit(10**9)
ev = set()
for r in csv.DictReader(open(aime_csv)):
    if int(r["Year"]) >= 2024: ev |= grams(r["Question"])
have = {norm(json.loads(l)["prompt"]) for l in open(pool1)}
NUM = re.compile(r"^-?\d+(\.\d+)?$|^-?\\d?frac\{\d+\}\{\d+\}$")
rows = {"amc_aime": [], "olympiads": []}
for f in sorted(glob.glob(nd + "/train-*.parquet")):
    for r in pq.read_table(f, columns=["source", "problem", "solution"]).to_pylist():
        if r["source"] not in rows: continue
        g = benchlib.last_boxed(r["solution"])
        if g is None: continue
        g = g.strip()
        p = r["problem"].strip()
        if len(p) < 40 or len(p) > 3000 or re.search(r"\bprove\b|\bshow that\b", p, re.I): continue
        if len(grams(p) & ev) >= 2: continue
        if NUM.match(g):
            item = {"kind": "math", "gold": g, "prompt": p + benchlib.BOX_HINT}
        elif r["source"] == "amc_aime" and re.fullmatch(r"(\\textbf\{|\\text\{|\\mathrm\{)?\(?([A-E])\)?\}?", g):
            item = {"kind": "mc", "gold": re.search(r"[A-E]", g).group(0),
                    "prompt": p + "\n\nPut the letter of the correct option in \\boxed{}."}
        else: continue
        if norm(item["prompt"]) in have: continue
        have.add(norm(item["prompt"])); rows[r["source"]].append(item)
rng = random.Random(7)
pool = []
for s, v in rows.items():
    rng.shuffle(v); n0 = len(v)
    v = v[:6000] if s == "olympiads" else v
    for i, it in enumerate(v): pool.append({"id": f"numina_{s}/{i}", "source": "numina_" + s, **it})
    print(s, "eligible", n0, "used", len(v), {k: sum(1 for x in v if x["kind"] == k) for k in ("math", "mc")})
rng.shuffle(pool)
with open(out, "w") as f:
    for p in pool: f.write(json.dumps(p) + "\n")
print("pool2", len(pool))

"""Prompt pool for the Qwen4 concise-trace experiment: public train-style / pre-2024 problems only.
  math_train  : MATH train split, levels 4-5 (never the test split; math500 texts excluded)
  aime_pre24  : AIME 1983-2023 (gneubig/aime-1983-2024, Year <= 2023; AIME 2024/2025 are eval)
  lc_pre2305  : LeetCode train problems dated before 2023-05-01 (LiveCodeBench starts May 2023), Medium/Hard
  apps_train  : APPS train (interview/competition, stdin/stdout, >= 2 tests; sources predate 2021)
usage: python -I build_pool.py <aime.csv> <apps_train.jsonl> <out.jsonl>
"""
import csv, json, random, re, sys
sys.set_int_max_str_digits(0)
sys.path.insert(0, "/home/ubuntu/loopedqwen-src/tools")
import benchlib
aime_csv, apps_path, out = sys.argv[1:4]
norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()
ev = {norm(i["prompt"]) for b in ("math500",) for i in benchlib.load_bench(b)}
pool = []
for it in benchlib.load_bench("math_train"):
    if it["level"] in ("Level 4", "Level 5") and norm(it["prompt"]) not in ev:
        pool.append({"id": it["id"], "source": "math_train", "kind": "math", "prompt": it["prompt"], "gold": it["gold"]})
csv.field_size_limit(10**9)
for r in csv.DictReader(open(aime_csv)):
    if int(r["Year"]) <= 2023 and r["Answer"].strip().lstrip("-").isdigit():
        pool.append({"id": f"aime/{r['ID']}", "source": "aime_pre24", "kind": "math",
                     "prompt": r["Question"].strip() + benchlib.BOX_HINT, "gold": r["Answer"].strip()})
raw = {r["task_id"]: r for r in benchlib._jsonl(benchlib.EXT / "lc_train.jsonl")}
for it in benchlib.load_bench("lc_train"):
    r = raw[it["id"].split("/", 1)[1]]
    if str(r["estimated_date"]) < "2023-05-01" and it["difficulty"] in ("Medium", "Hard"):
        pool.append({"id": it["id"], "source": "lc_pre2305", "kind": "lc", "prompt": it["prompt"], "pre": it["pre"],
                     "test": it["test"], "entry_point": it["entry_point"], "date": str(r["estimated_date"])})
APPS = ("\n\nWrite a complete Python 3 program that reads from standard input and writes to standard output. "
        "Put the final program in a single ```python code block.")
napps = 0
for ln in open(apps_path):
    r = json.loads(ln)
    if r["difficulty"] not in ("interview", "competition") or not r["input_output"] or r["starter_code"].strip():
        continue
    if len(r["input_output"]) > 60000:
        continue
    try:
        io = json.loads(r["input_output"])
    except Exception:
        continue
    ins, outs = io.get("inputs"), io.get("outputs")
    if "fn_name" in io or not isinstance(ins, list) or len(ins) < 2 or len(ins) != len(outs):
        continue
    if not all(isinstance(x, str) for x in ins + outs):
        continue
    pool.append({"id": f"apps/{r['id']}", "source": "apps_train", "kind": "apps", "prompt": r["question"].strip() + APPS,
                 "inputs": ins[:10], "outputs": outs[:10], "url": r["url"]})
    napps += 1
seen, uniq = set(), []
for p in pool:
    k = norm(p["prompt"])
    if k not in seen:
        seen.add(k); uniq.append(p)
random.Random(42).shuffle(uniq)
cnt = {}
for p in uniq:
    cnt[p["source"]] = cnt.get(p["source"], 0) + 1
with open(out, "w") as f:
    for p in uniq:
        f.write(json.dumps(p) + "\n")
print("pool", len(uniq), cnt)

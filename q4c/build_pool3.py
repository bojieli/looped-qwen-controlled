"""Third prompt pool (code): DeepMind CodeContests train (all problems predate 2022) + the rest of APPS train.
  cc_cf      : Codeforces problems rated 1200-2400, stdin/stdout, untranslated statement
  cc_atcoder : AtCoder problems (CodeContests has no rating for them; all kept)
  apps_train1: APPS train interview/competition problems with exactly one stdin/stdout test (pool 1 took those with >= 2)
Tests: public + private + generated, at most 8 per problem, each input/output <= 20 kB.
usage: python -I build_pool3.py <cc dir> <apps_train.jsonl> <pool1.jsonl> <out.jsonl>"""
import glob, json, random, re, sys
import pyarrow.parquet as pq
sys.set_int_max_str_digits(0)
cc, apps_path, pool1, out = sys.argv[1:5]
INS = ("\n\nWrite a complete Python 3 program that reads from standard input and writes to standard output. "
       "Put the final program in a single ```python code block.")
norm = lambda s: re.sub(r"\s+", " ", s).strip().lower()
have = {norm(json.loads(l)["prompt"]) for l in open(pool1)}
pool, cnt = [], {}
cols = ["name", "description", "public_tests", "private_tests", "generated_tests", "source", "cf_rating",
        "is_description_translated", "input_file", "output_file"]
for f in sorted(glob.glob(cc + "/train-*.parquet")):
    pf = pq.ParquetFile(f)
    for rg in range(pf.num_row_groups):
        for r in pf.read_row_group(rg, columns=cols).to_pylist():
            if r["is_description_translated"] or r["input_file"] or r["output_file"]: continue
            if r["source"] == 2 and 1200 <= (r["cf_rating"] or 0) <= 2400: src = "cc_cf"
            elif r["source"] == 6: src = "cc_atcoder"
            else: continue
            ins, outs = [], []
            for k in ("public_tests", "private_tests", "generated_tests"):
                t = r[k] or {}
                for i, o in zip(t.get("input") or [], t.get("output") or []):
                    if len(ins) < 8 and len(i) <= 20000 and len(o) <= 20000 and o.strip():
                        ins.append(i); outs.append(o)
            d = (r["description"] or "").strip()
            if len(ins) < 3 or len(d) < 80 or len(d) > 6000: continue
            p = d + INS
            if norm(p) in have: continue
            have.add(norm(p))
            pool.append({"id": f"{src}/{r['name'][:60]}", "source": src, "kind": "apps", "prompt": p, "inputs": ins, "outputs": outs,
                         "rating": r["cf_rating"]})
for ln in open(apps_path):
    r = json.loads(ln)
    if r["difficulty"] not in ("interview", "competition") or not r["input_output"] or r["starter_code"].strip(): continue
    if len(r["input_output"]) > 60000: continue
    try: io = json.loads(r["input_output"])
    except Exception: continue
    ins, outs = io.get("inputs"), io.get("outputs")
    if "fn_name" in io or not isinstance(ins, list) or len(ins) != 1 or len(outs) != 1: continue
    if not all(isinstance(x, str) for x in ins + outs) or not outs[0].strip(): continue
    p = r["question"].strip() + INS
    if norm(p) in have: continue
    have.add(norm(p))
    pool.append({"id": f"apps/{r['id']}", "source": "apps_train1", "kind": "apps", "prompt": p, "inputs": ins, "outputs": outs, "url": r["url"]})
ids = set(); uniq = []
for p in pool:
    if p["id"] not in ids: ids.add(p["id"]); uniq.append(p)
random.Random(11).shuffle(uniq)
for p in uniq: cnt[p["source"]] = cnt.get(p["source"], 0) + 1
with open(out, "w") as f:
    for p in uniq: f.write(json.dumps(p) + "\n")
print("pool3", len(uniq), cnt)

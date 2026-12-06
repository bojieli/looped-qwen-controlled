"""Merge verified on-policy traces with gold answer-only items into the trainer's --code-data file.

  python tools/build_sft.py --gen data_gen/X --model models/X --seq-len 2048
"""
import argparse, json, random, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchlib import bare_prompt, load_bench

ap = argparse.ArgumentParser()
ap.add_argument("--gen", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--seq-len", type=int, default=2048)
ap.add_argument("--bare-frac", type=float, default=0.2)
args = ap.parse_args()
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(args.model)
rng = random.Random(0)
rows, drop = [], 0
for line in open(Path(args.gen) / "sft.jsonl").read().split("\n"):
    if not line.strip():
        continue
    r = json.loads(line)
    prompt = r["prompt"] if "prompt" in r else r["messages"][0]["content"]
    n_prompt = len(tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True))
    if n_prompt + r["tokens"] + 8 > args.seq_len:
        drop += 1
        continue
    rows.append(r)
n_bare = int(len(rows) * args.bare_frac / (1 - args.bare_frac))
# gold answer-only items from train slices the generator never touched
pool = load_bench("gsm8k_train")[3000:5500] + load_bench("math_train")[5500:]
rng.shuffle(pool)
for it in pool[:n_bare]:
    rows.append({"task": it["bench"] + "_bare", "id": it["id"],
                 "messages": [{"role": "user", "content": bare_prompt(it)},
                              {"role": "assistant", "content": "\\boxed{" + it["gold"] + "}"}]})
rng.shuffle(rows)
out = Path(args.gen) / "train.jsonl"
out.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
import collections
print("kept", len(rows), "dropped-too-long", drop, dict(collections.Counter(r["task"] for r in rows)))

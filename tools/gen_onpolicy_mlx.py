"""MLX variant of gen_onpolicy.py for models with no vLLM-loadable copy on disk (8-bit A3B).

  python tools/gen_onpolicy_mlx.py --model models/X --out data_gen/X --scale 0.4
Resumable: appends to <out>/raw.jsonl; sft.jsonl is rebuilt from raw at the end.
"""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import mlx.core as mx
from benchlib import grade_many, load_bench, split_think
from gen_onpolicy import PLAN
from mlxgen import generate_block

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--scale", type=float, default=0.4)
ap.add_argument("--batch-size", type=int, default=48)
ap.add_argument("--think-max-tokens", type=int, default=3072)
ap.add_argument("--direct-max-tokens", type=int, default=1024)
args = ap.parse_args()
from mlx_lm import load
model, tok = load(args.model); model.eval()
mx.set_cache_limit(4 * 1024**3); mx.random.seed(0)
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
rawp = out / "raw.jsonl"
done = {}
if rawp.exists():
    for l in rawp.read_text().split("\n"):
        if l.strip():
            r = json.loads(l); done[(r["id"], r["thinking"])] = r
with rawp.open("a", buffering=1) as raw:
    for bench, thinking, start, count in PLAN:
        items = load_bench(bench)[start : start + int(count * args.scale)]
        todo = [it for it in items if (it["id"], thinking) not in done]
        mt = args.think_max_tokens if thinking else args.direct_max_tokens
        t0 = time.time(); nt = 0
        for b0 in range(0, len(todo), args.batch_size * 4):
            blk = todo[b0 : b0 + args.batch_size * 4]
            prompts = [list(tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                       add_generation_prompt=True, enable_thinking=thinking)) for it in blk]
            outs = generate_block(model, tok, prompts, thinking=thinking, max_tokens=mt,
                                  batch_size=args.batch_size, presence_ctx=mt)
            texts = [tok.decode(o[0]) for o in outs]
            answers = [(split_think(t)[1] if "</think>" in t else None) if thinking else t.strip() for t in texts]
            oks = grade_many(blk, answers)
            for it, (ids, fin), t, ok in zip(blk, outs, texts, oks):
                r = {"id": it["id"], "bench": bench, "thinking": thinking, "ok": bool(ok),
                     "tokens": len(ids), "finish": fin, "text": t, "prompt": it["prompt"]}
                done[(it["id"], thinking)] = r; raw.write(json.dumps(r) + "\n"); nt += len(ids)
            print(f"{bench} think={thinking} {b0+len(blk)}/{len(todo)} {nt/(time.time()-t0):.0f} tok/s", flush=True)
stats = {}
with (out / "sft.jsonl").open("w") as sft:
    for (id_, thinking), r in done.items():
        bench = r.get("bench") or id_.split("/")[0]
        key = f"{bench}/{'think' if thinking else 'direct'}"
        s = stats.setdefault(key, {"n": 0, "correct": 0, "kept": 0, "tokens": 0, "capped": 0})
        s["n"] += 1; s["correct"] += r["ok"]; s["tokens"] += r["tokens"]; s["capped"] += r["finish"] != "stop"
        if not r["ok"] or r["finish"] != "stop":
            continue
        s["kept"] += 1
        task = f"{bench}_{'think' if thinking else 'direct'}"
        if thinking:
            reasoning, ans = split_think(r["text"])
            sft.write(json.dumps({"task": task, "id": id_, "prompt": r["prompt"], "reasoning": reasoning,
                                  "answer": ans, "tokens": r["tokens"]}) + "\n")
        else:
            sft.write(json.dumps({"task": task, "id": id_, "tokens": r["tokens"], "messages": [
                {"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["text"].strip()}]}) + "\n")
for k, s in stats.items():
    s["mean_tokens"] = s.pop("tokens") / max(1, s["n"]); print(k, s)
(out / "stats.json").write_text(json.dumps(stats, indent=2))

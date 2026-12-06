"""Paired greedy evaluation of stock (T=1) vs looped (T>=2) on the same items, MLX backend.

  python tools/eval_suite.py --model models/X --checkpoint runs/X/ckpt_600.safetensors \
      --passes 1,2,3 --benches gsm8k_test:300:direct,math500:200:think --out runs/X/eval

Each (bench, mode, T) writes ``<out>/<bench>_<mode>_T<T>.jsonl`` and resumes from it.
Without --checkpoint only T=1 (the unmodified model) is meaningful.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "loopedqwen"))
sys.path.insert(0, str(ROOT / "tools"))

import mlx.core as mx
from benchlib import bare_prompt, grade_many, load_bench, split_think, normalize_think
from mlxgen import generate_block


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--passes", default="1")
    ap.add_argument("--benches", required=True, help="bench:n:mode[,..] with mode bare|direct|think")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--think-max-tokens", type=int, default=6144)
    ap.add_argument("--direct-max-tokens", type=int, default=1024)
    ap.add_argument("--think-budget", type=int, default=0,
                    help="thinking runs: Qwen-docs thinking budget (early-stopping prompt appended "
                         "at N reasoning tokens; end-of-turn inside <think> becomes </think>)")
    ap.add_argument("--loop-cd-omega", type=float, default=0.0)
    args = ap.parse_args()

    from mlx_lm import load
    from looped_qwen38 import LoopConfig, LoopedQwen38

    passes = [int(x) for x in args.passes.split(",")]
    base, tok = load(args.model)
    base.eval()
    if args.checkpoint:
        meta = json.loads(Path(args.checkpoint).with_suffix(".json").read_text())
        cfg = LoopConfig.from_metadata(meta, num_passes=max(passes), loop_cd_omega=args.loop_cd_omega)
        model = LoopedQwen38(base, cfg)
        model.load_adapters(args.checkpoint)
        model.eval()
    else:
        assert passes == [1], "no checkpoint: only T=1"
        model = base
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(4 * 1024**3)

    for spec in args.benches.split(","):
        bench, n, mode = spec.split(":")
        thinking = mode == "think"
        items = load_bench(bench, int(n))
        prompts = [
            list(tok.apply_chat_template([{"role": "user", "content": bare_prompt(it) if mode == "bare" else it["prompt"]}],
                                         add_generation_prompt=True, enable_thinking=thinking))
            for it in items
        ]
        max_tokens = args.think_max_tokens if thinking else (48 if mode == "bare" else args.direct_max_tokens)
        for T in passes:
            path = out / f"{bench}_{mode}_T{T}.jsonl"
            done = {}
            if path.exists():
                for line in path.read_text().split("\n"):
                    if line.strip():
                        r = json.loads(line)
                        done[r["id"]] = r
            todo = [i for i, it in enumerate(items) if it["id"] not in done]
            if hasattr(model, "cfg"):
                model.cfg.num_passes = T
            mx.random.seed(1234)  # same sampling stream start for every arm
            t0 = time.perf_counter()
            ntok = 0
            with path.open("a", buffering=1) as fh:
                # longest prompts first only affects scheduling; grading is per item
                for b0 in range(0, len(todo), args.batch_size * 4):
                    blk = todo[b0 : b0 + args.batch_size * 4]
                    outs = generate_block(model, tok, [prompts[i] for i in blk], thinking=thinking,
                                          max_tokens=max_tokens, batch_size=args.batch_size,
                                          presence_ctx=args.think_max_tokens,
                                          think_budget=args.think_budget)
                    res = dict(zip(blk, outs))
                    idxs = sorted(res)
                    texts = [normalize_think(tok.decode(res[i][0])) for i in idxs]
                    answers = []
                    for t in texts:
                        if thinking:
                            answers.append(split_think(t)[1] if "</think>" in t else None)
                        else:
                            answers.append(t.strip())
                    oks = grade_many([items[i] for i in idxs], answers)
                    for i, t, ok in zip(idxs, texts, oks):
                        think_toks = len(tok.encode(t.split("</think>")[0])) if thinking else 0
                        row = {"id": items[i]["id"], "ok": bool(ok), "tokens": len(res[i][0]),
                               "think_tokens": think_toks, "finish": res[i][1], "text": t}
                        done[row["id"]] = row
                        fh.write(json.dumps(row) + "\n")
                        ntok += row["tokens"]
                    dt = time.perf_counter() - t0
                    rows = list(done.values())
                    print(f"  {bench}:{mode} T={T} {len(rows)}/{len(items)} "
                          f"acc={sum(r['ok'] for r in rows)/len(rows):.3f} {ntok/max(dt,1e-6):.0f} tok/s",
                          flush=True)
            rows = [done[it["id"]] for it in items]
            acc = sum(r["ok"] for r in rows) / len(rows)
            summ = {"bench": bench, "mode": mode, "T": T, "n": len(rows), "acc": acc,
                    "correct": sum(r["ok"] for r in rows),
                    "mean_tokens": sum(r["tokens"] for r in rows) / len(rows),
                    "capped": sum(r["finish"] != "stop" for r in rows),
                    "checkpoint": args.checkpoint, "loop_cd_omega": args.loop_cd_omega}
            print("SUMMARY", json.dumps(summ), flush=True)
            (out / f"{bench}_{mode}_T{T}.summary.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

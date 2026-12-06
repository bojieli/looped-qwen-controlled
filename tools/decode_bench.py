"""Measured decode throughput per arm — because the FLOP proxy is the wrong cost model.

Earlier I reported looping's cost as "+25%/token" from layers re-run (8 of 32, 12 of 40). That
is a FLOP count, and autoregressive decoding at small batch is memory-bandwidth bound, not
compute bound: the arithmetic units idle while weights stream from HBM. For an MoE it is subtler
still, since a decode step reads only the active experts, and `tools/router_probe.py` measured
that pass 2 re-selects ~90% of the same experts as pass 1 — so the second pass may re-read
weights that are partly resident rather than streaming a fresh set.

(This is the same asymmetry speculative decoding exploits in the opposite direction: MTP/DFlash
spend idle compute to verify several tokens per weight-read. Looping spends extra weight-reads
to improve a single token. A FLOP count cannot compare them.)

So: measure. Same prompts, same batch size, same token budget, one arm at a time.

  python tools/decode_bench.py --model models/Qwen3.6-35B-A3B-8bit \\
      --arms stock:-:1 loop:runs/v3_a3b_loop/s1b/ckpt_600.safetensors:2 \\
             ctrl:runs/v3_a3b_ctrl/s1b/ckpt_600.safetensors:2 \\
      --batch 1 --tokens 256 --out runs/decode_bench_a3b.json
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

import mlx.core as mx  # noqa: E402
from benchlib import load_bench  # noqa: E402


def bench(model, tok, prompts, n_tokens, batch):
    """Tokens/sec for a fixed number of decode steps, warm-up excluded."""
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.sample_utils import make_sampler
    from mlxgen import eos_list

    sampler = make_sampler(temp=0.0)
    out = {"prefill_s": 0.0, "decode_tok_s": 0.0, "total_tok": 0}
    bg = BatchGenerator(model, max_tokens=n_tokens, stop_tokens=[[t] for t in eos_list(tok)],
                        sampler=sampler, completion_batch_size=batch, prefill_batch_size=1)
    uids = bg.insert(prompts[:batch], [n_tokens] * min(batch, len(prompts)))
    live = set(uids)
    got, t_first, t0 = 0, None, time.perf_counter()
    try:
        while live:
            resps = bg.next_generated()
            if not resps:
                break
            if t_first is None:
                t_first = time.perf_counter()        # end of prefill
            for r in resps:
                if r.finish_reason != "stop":
                    got += 1
                if r.finish_reason is not None:
                    live.discard(r.uid)
    finally:
        bg.close()
        mx.clear_cache()
    t_end = time.perf_counter()
    out["prefill_s"] = (t_first or t_end) - t0
    dt = max(t_end - (t_first or t0), 1e-6)
    out["decode_tok_s"] = got / dt
    out["total_tok"] = got
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arms", nargs="+", required=True, help="label:ckpt-or-dash:passes")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from mlx_lm import load
    from looped_qwen38 import LoopConfig, LoopedQwen38

    base, tok = load(args.model)
    base.eval()
    mx.set_cache_limit(2 * 1024**3)
    items = load_bench("math500", 8)
    prompts = [list(tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                            add_generation_prompt=True, enable_thinking=False))
               for it in items]

    results = {}
    for spec in args.arms:
        label, ck, passes = spec.split(":")
        passes = int(passes)
        if ck == "-":
            model = base
            assert passes == 1
        else:
            meta = json.loads(Path(ck).with_suffix(".json").read_text())
            cfg = LoopConfig.from_metadata(meta, num_passes=passes)
            model = LoopedQwen38(base, cfg)
            model.load_adapters(ck)
        model.eval()
        bench(model, tok, prompts, 32, args.batch)          # warm-up / kernel compile
        runs = [bench(model, tok, prompts, args.tokens, args.batch) for _ in range(args.reps)]
        best = max(r["decode_tok_s"] for r in runs)          # best-of-N: least noise
        results[label] = {"decode_tok_s": best, "passes": passes,
                          "prefill_s": min(r["prefill_s"] for r in runs)}
        print(f"  {label:6s} T={passes}  decode {best:7.2f} tok/s  "
              f"prefill {results[label]['prefill_s']:.2f}s", flush=True)
        if ck != "-":
            del model
        mx.clear_cache()

    if "stock" in results:
        print("\nrelative decode cost (higher tok/s is cheaper):")
        base_s = results["stock"]["decode_tok_s"]
        for k, v in results.items():
            print(f"  {k:6s} {v['decode_tok_s']/base_s:5.2f}x stock throughput "
                  f"-> {(base_s/v['decode_tok_s']-1)*100:+5.1f}% time per token")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()

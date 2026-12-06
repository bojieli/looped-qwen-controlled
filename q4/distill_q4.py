#!/usr/bin/env python3
"""Self-distilled, outcome-verified training traces from stock Qwen4-35B-A3B-FP8.

Upstream's trace file (sliderforthewin/loopedqwen-v3-staging) is private and their code pool
(data/v3_bugopt/rlvr_pool.jsonl) is not in the public repo, so the traces are regenerated here with
upstream's own procedure (scripts/distill_qwen4_35b_traces.py): K sampled <think> rollouts per prompt,
keep the SHORTEST verified one, plus a Direct trace for a fraction of solved prompts.

Prompt pool (differs from upstream: no code pool, public math train splits instead):
  * GSM8K train and MATH train (tools/benchlib.py prompts + graders; test splits are our benchmarks,
    train/test are disjoint by construction)
  * upstream's synthetic verified generators: Olympiad integer math, multi-file bugfix, tool plans

Output rows match upstream's schema so scripts/build_qwen4_anchor_rows.py runs unmodified:
  {id, mode: think|direct, domain, prompt, reasoning, answer, tokens}
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--upstream", default="/workspace/loopedqwen")
ap.add_argument("--benchlib", default="/root/q4/tools")
ap.add_argument("--out", required=True)
ap.add_argument("--n-gsm", type=int, default=1000)
ap.add_argument("--n-mathtrain", type=int, default=1400)
ap.add_argument("--n-math", type=int, default=400)
ap.add_argument("--n-bugfix", type=int, default=500)
ap.add_argument("--n-agent", type=int, default=400)
ap.add_argument("--k-think", type=int, default=3)
ap.add_argument("--direct-frac", type=float, default=0.35)
ap.add_argument("--max-think-tokens", type=int, default=8192)
ap.add_argument("--max-direct-tokens", type=int, default=2048)
ap.add_argument("--batch-size", type=int, default=256)
ap.add_argument("--min-think-chars", type=int, default=400)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--dry-run-pool", action="store_true")
args = ap.parse_args()

UP = Path(args.upstream)
sys.path.insert(0, str(UP))
sys.path.insert(0, str(UP / "scripts"))
sys.path.insert(0, args.benchlib)

import benchlib  # noqa: E402
from train_v3_rlvr import (  # noqa: E402
    build_bugfix_rlvr_items,
    build_verified_agent_rlvr_items,
    build_verified_math_rlvr_items,
    verify_rlvr_item,
)

rng = random.Random(args.seed)
pool = []
gsm = benchlib.load_bench("gsm8k_train")
rng.shuffle(gsm)
mt = benchlib.load_bench("math_train")
for it in gsm[: args.n_gsm] + mt[: args.n_mathtrain]:
    pool.append({"id": it["id"], "harness": "bench", "prompt": it["prompt"], "item": it})
if args.n_math:
    pool += build_verified_math_rlvr_items(args.n_math, seed=args.seed + 202)
if args.n_bugfix:
    pool += build_bugfix_rlvr_items(args.n_bugfix, seed=args.seed + 101)
if args.n_agent:
    pool += build_verified_agent_rlvr_items(args.n_agent, seed=args.seed + 303)
seen, uniq = set(), []
for it in pool:
    if it["prompt"] not in seen:
        seen.add(it["prompt"]); uniq.append(it)
pool = uniq
rng.shuffle(pool)
dom = {}
for it in pool:
    dom[it["harness"]] = dom.get(it["harness"], 0) + 1
print(f"[distill_q4] pool {len(pool)} {json.dumps(dom)}", flush=True)
if args.dry_run_pool:
    sys.exit(0)


def split(raw):
    if "</think>" in raw:
        pre, _, post = raw.partition("</think>")
        if "<think>" in pre:
            pre = pre.split("<think>", 1)[1]
        return pre.strip(), post.strip()
    return "", raw.strip()


def verify(it, raw, thinking):
    if thinking and "</think>" not in raw:
        return False
    if it["harness"] == "bench":
        try:
            return bool(benchlib.grade(it["item"], split(raw)[1]))
        except Exception:  # noqa: BLE001
            return False
    try:
        return bool(verify_rlvr_item(it, raw, thinking=thinking, timeout_s=4.0)[0])
    except Exception:  # noqa: BLE001
        return False


def verify_many(tasks):
    with cf.ThreadPoolExecutor(32) as ex:
        return list(ex.map(lambda t: verify(*t), tasks))


out_path = Path(args.out)
out_path.parent.mkdir(parents=True, exist_ok=True)
done = set()
if out_path.exists():
    for ln in out_path.read_text().split("\n"):
        if ln.strip():
            r = json.loads(ln); done.add(f"{r['id']}::{r['mode']}")
# a prompt whose think batch was processed (kept or not) is recorded so a resume skips it
tried_path = out_path.with_suffix(".tried")
tried = set(tried_path.read_text().split("\n")) if tried_path.exists() else set()

from qwen4_chat_utils import decode_tokens_keep_think, load_tokenizer_safe, make_vllm_prompt  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

tok = load_tokenizer_safe(args.model)
kw = dict(model=args.model, trust_remote_code=True, gpu_memory_utilization=0.88, max_model_len=12288,
          enable_prefix_caching=True, compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"})
try:
    llm = LLM(**kw, attention_config={"indexer_kv_dtype": "fp8"})
except TypeError:
    llm = LLM(**kw)
sp_think = SamplingParams(n=args.k_think, temperature=1.0, top_p=0.95, top_k=20,
                          max_tokens=args.max_think_tokens, skip_special_tokens=False, seed=args.seed)
sp_direct = SamplingParams(n=2, temperature=0.3, top_p=0.90, top_k=20,
                           max_tokens=args.max_direct_tokens, skip_special_tokens=False, seed=args.seed + 1)

t0 = time.time(); kt = kd = gen = 0
with out_path.open("a") as outf, tried_path.open("a") as trf:
    for b in range(0, len(pool), args.batch_size):
        batch = [it for it in pool[b : b + args.batch_size] if it["id"] not in tried]
        if not batch:
            continue
        outs = llm.generate([make_vllm_prompt(tok, it["prompt"], enable_thinking=True, reasoning_effort="high")[0]
                             for it in batch], sp_think, use_tqdm=False)
        tasks, meta = [], []
        for pi, (it, ro) in enumerate(zip(batch, outs)):
            for comp in ro.outputs:
                n = len(comp.token_ids); gen += n
                if comp.finish_reason != "stop":
                    continue
                txt = decode_tokens_keep_think(tok, comp.token_ids, comp.text)
                r, a = split(txt)
                if len(r) < args.min_think_chars or not a:
                    continue
                tasks.append((it, txt, True)); meta.append((pi, n, txt))
        best = {}
        for (pi, n, txt), ok in zip(meta, verify_many(tasks)):
            if ok and (pi not in best or n < best[pi][0]):
                best[pi] = (n, txt)
        direct = []
        for pi, (n, txt) in sorted(best.items()):
            it = batch[pi]
            r, a = split(txt)
            outf.write(json.dumps({"id": it["id"], "mode": "think", "domain": it["harness"], "prompt": it["prompt"],
                                   "reasoning": r, "answer": a, "tokens": n}) + "\n")
            kt += 1
            if rng.random() < args.direct_frac and f"{it['id']}::direct" not in done:
                direct.append(it)
        if direct:
            douts = llm.generate([make_vllm_prompt(tok, it["prompt"], enable_thinking=False)[0] for it in direct],
                                 sp_direct, use_tqdm=False)
            tasks, meta = [], []
            for pi, (it, ro) in enumerate(zip(direct, douts)):
                for comp in ro.outputs:
                    n = len(comp.token_ids); gen += n
                    if comp.finish_reason != "stop":
                        continue
                    txt = decode_tokens_keep_think(tok, comp.token_ids, comp.text)
                    tasks.append((it, txt, False)); meta.append((pi, n, txt))
            bestd = {}
            for (pi, n, txt), ok in zip(meta, verify_many(tasks)):
                if ok and (pi not in bestd or n < bestd[pi][0]):
                    bestd[pi] = (n, txt)
            for pi, (n, txt) in sorted(bestd.items()):
                it = direct[pi]
                a = split(txt)[1]
                if a:
                    outf.write(json.dumps({"id": it["id"], "mode": "direct", "domain": it["harness"],
                                           "prompt": it["prompt"], "reasoning": "", "answer": a, "tokens": n}) + "\n")
                    kd += 1
        outf.flush()
        for it in batch:
            trf.write(it["id"] + "\n")
        trf.flush()
        el = time.time() - t0
        print(f"[distill_q4] {b + len(batch)}/{len(pool)} kept_think={kt} kept_direct={kd} "
              f"gen_tok/s={gen / el:,.0f} elapsed={el / 60:.1f}m", flush=True)
print(f"[distill_q4] DONE kept_think={kt} kept_direct={kd}", flush=True)

#!/usr/bin/env python3
"""Concise self-distilled traces from stock Qwen4-35B-A3B-FP8 (run on a rented box only: it executes model-written code).

phase 1: one xhigh attempt per prompt (the eval's effort + sampling) -> reasoning length, used to drop short-reasoning prompts.
phase 2: for prompts with phase-1 reasoning >= --min-think tokens (or unfinished): 3 more xhigh + 4 low attempts
         (8 attempts in all), every attempt verified; keep the SHORTEST verified reasoning (no minimum length);
         plus 2 direct (non-thinking) attempts for a hash-chosen 35% of prompts.
Rows keep every attempt's (effort, think tokens, total tokens, finish, ok) so filters are applied afterwards.
"""
def main():
    import argparse, concurrent.futures as cf, hashlib, json, os, subprocess, sys, tempfile, time
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--phase", type=int, required=True); ap.add_argument("--shard", default="0/1")
    ap.add_argument("--p1", default=""); ap.add_argument("--min-think", type=int, default=1000)
    ap.add_argument("--cap-xhigh", type=int, default=16384); ap.add_argument("--cap-low", type=int, default=8192)
    ap.add_argument("--chunk", type=int, default=384); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="/root/model"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--max-eligible", type=int, default=0)
    args = ap.parse_args()
    sys.path.insert(0, "/workspace/loopedqwen"); sys.path.insert(0, "/root/lq/tools")
    import benchlib
    from qwen4_chat_utils import decode_tokens_keep_think, encode_text_with_specials, load_tokenizer_safe, make_vllm_prompt
    si, sn = map(int, args.shard.split("/"))
    pool = [json.loads(l) for l in open(args.pool)]
    pool = [p for i, p in enumerate(pool) if i % sn == si]
    if args.limit: pool = pool[: args.limit]
    if args.phase == 2:
        p1 = {}
        for f in args.p1.split(","):
            if not os.path.exists(f): continue
            for l in open(f):
                r = json.loads(l); p1[r["id"]] = r
        # eligible: the phase-1 xhigh attempt FINISHED with >= min_think reasoning tokens (truncated attempts are not baselines)
        pool = [p for p in pool if p["id"] in p1 and p1[p["id"]]["finish"] == "stop" and p1[p["id"]]["think"] >= args.min_think]
        if args.max_eligible: pool = pool[: args.max_eligible]
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(out)} if out.exists() else set()
    pool = [p for p in pool if p["id"] not in done]
    print(f"[gen] phase {args.phase} shard {args.shard}: {len(pool)} prompts to do, {len(done)} done", flush=True)

    def split(raw):
        if "</think>" in raw:
            pre, _, post = raw.partition("</think>")
            return pre.split("<think>", 1)[-1].strip(), post.strip()
        return "", raw.strip()

    def run_apps(code, ins, outs):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "s.py"); open(p, "w").write(code)
            for i, o in zip(ins, outs):
                try:
                    r = subprocess.run([sys.executable, "-I", p], input=i.encode(), cwd=d, capture_output=True, timeout=6,
                                       preexec_fn=benchlib._limits if hasattr(benchlib, "_limits") else None)
                except subprocess.TimeoutExpired:
                    return False
                if r.returncode != 0 or r.stdout.decode(errors="replace").split() != o.split():
                    return False
        return True

    def verify(it, raw, thinking):
        try:
            if thinking and "</think>" not in raw: return False
            ans = split(raw)[1]
            if not ans: return False
            if it["kind"] == "mc":
                return bool(benchlib.grade({"kind": "mc", "gold": it["gold"]}, ans))
            if it["kind"] == "math":
                return bool(benchlib.grade({"kind": "math", "gold": it["gold"]}, ans))
            if it["kind"] == "lc":
                return bool(benchlib.grade({"kind": "code", "bench": "lc_train", "pre": it["pre"], "test": it["test"],
                                            "entry_point": it["entry_point"]}, ans))
            code = benchlib.extract_code(ans)
            return bool(code) and run_apps(code, it["inputs"], it["outputs"])
        except Exception:
            return False

    from vllm import LLM, SamplingParams
    tok = load_tokenizer_safe(args.model)
    TE = encode_text_with_specials(tok, "</think>", allow_special=True); assert len(TE) == 1; TE = TE[0]
    import torch
    big = torch.cuda.get_device_properties(0).total_memory / 2**30 >= 120
    kw = dict(model=args.model, trust_remote_code=True, gpu_memory_utilization=0.93, max_model_len=args.cap_xhigh + 4096,
              max_num_seqs=256 if big else 128, max_num_batched_tokens=16384, enable_prefix_caching=True,
              compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"})
    llm = None
    for extra in ({"attention_config": {"indexer_kv_dtype": "fp8"}, "engram_config": {"cpu_offload": True}},
                  {"attention_config": {"indexer_kv_dtype": "fp8"}}, {}):
        try:
            llm = LLM(**kw, **extra); print("[gen] engine options", extra, flush=True); break
        except (TypeError, ValueError) as e:
            print("[gen] rejected", extra, e, flush=True)

    def sp(n, cap, seed, temp=0.6, top_p=0.95):
        return SamplingParams(n=n, temperature=temp, top_p=top_p, top_k=20, max_tokens=cap, skip_special_tokens=False, seed=seed)

    def attempts(items, effort, n, cap, seed, thinking=True):
        """-> per item list of dicts {effort, think, total, finish, ok, text}"""
        prompts, room = [], []
        for it in items:
            p, plen = make_vllm_prompt(tok, it["prompt"], enable_thinking=thinking, reasoning_effort=effort if thinking else None)
            prompts.append(p)
        outs = llm.generate(prompts, sp(n, cap, seed) if thinking else sp(n, cap, seed, 0.3, 0.90), use_tqdm=False)
        res, tasks = [], []
        for it, ro in zip(items, outs):
            row = []
            for c in ro.outputs:
                ids = list(c.token_ids); fin = str(c.finish_reason or "stop")
                txt = decode_tokens_keep_think(tok, ids, c.text)
                think = ids.index(TE) if TE in ids else (len(ids) if thinking else 0)
                a = {"effort": effort if thinking else "off", "think": think, "total": len(ids), "finish": fin, "ok": False, "text": txt}
                row.append(a)
                if fin == "stop": tasks.append((it, a))
            res.append(row)
        with cf.ThreadPoolExecutor(48) as ex:
            for (it, a), ok in zip(tasks, ex.map(lambda t: verify(t[0], t[1]["text"], thinking), tasks)):
                a["ok"] = ok
        return res

    t0 = time.time(); gen = 0
    with out.open("a") as f:
        for b in range(0, len(pool), args.chunk):
            batch = pool[b : b + args.chunk]
            if args.phase == 1:
                for it, row in zip(batch, attempts(batch, "xhigh", 1, args.cap_xhigh, args.seed)):
                    a = row[0]; gen += a["total"]
                    f.write(json.dumps({"id": it["id"], "source": it["source"], **{k: a[k] for k in ("think", "total", "finish", "ok")},
                                        "text": a["text"] if a["ok"] else ""}) + "\n")
            else:
                xs = attempts(batch, "xhigh", 3, args.cap_xhigh, args.seed + 1000)
                ls = attempts(batch, "low", 4, args.cap_low, args.seed + 2000)
                dsel = [it for it in batch if int(hashlib.sha1(it["id"].encode()).hexdigest(), 16) % 100 < 35]
                ds = dict(zip([it["id"] for it in dsel], attempts(dsel, None, 2, 2048, args.seed + 3000, thinking=False))) if dsel else {}
                for it, x, l in zip(batch, xs, ls):
                    a0 = p1[it["id"]]
                    first = {"effort": "xhigh", "think": a0["think"], "total": a0["total"], "finish": a0["finish"], "ok": a0["ok"], "text": a0.get("text", "")}
                    allv = [first] + x + l
                    gen += sum(a["total"] for a in x + l)
                    oks = [a for a in allv if a["ok"] and a["text"]]
                    best = min(oks, key=lambda a: a["think"]) if oks else None
                    dok = [a for a in ds.get(it["id"], []) if a["ok"]]
                    dbest = min(dok, key=lambda a: a["total"]) if dok else None
                    f.write(json.dumps({"id": it["id"], "source": it["source"], "prompt": it["prompt"],
                                        "attempts": [{k: a[k] for k in ("effort", "think", "total", "finish", "ok")} for a in allv],
                                        "best": best, "direct": dbest, "direct_tried": it["id"] in ds}) + "\n")
            f.flush()
            el = time.time() - t0
            print(f"[gen] {b + len(batch)}/{len(pool)} gen_tok/s={gen / el:,.0f} elapsed={el / 60:.1f}m", flush=True)
    print("[gen] DONE", flush=True)


if __name__ == "__main__":
    main()

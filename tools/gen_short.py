"""Compression-targeted traces: sample several thinking traces per problem from the stock model
(vLLM) and keep the SHORTEST verified one.  Run with system python3.

  python3 tools/gen_short.py --model models/X --old data_gen/X --out data_gen/X_short
Writes <out>/raw.jsonl (all samples) and <out>/sft.jsonl (shortest-correct think rows + the
direct rows of <old>/sft.jsonl).  <old>/raw.jsonl thinking samples count as extra candidates.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchlib import grade_many, load_bench, split_think

PLAN = [("gsm8k_train", 0, 800), ("math_train", 0, 2000)]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--old", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--gpu-frac", type=float, default=0.85)
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()
    from vllm import LLM, SamplingParams
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    llm = LLM(model=args.model, gpu_memory_utilization=args.gpu_frac, max_model_len=8192,
              limit_mm_per_prompt={"image": 0, "video": 0}, seed=1)
    sp = SamplingParams(n=args.n, temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5,
                        max_tokens=args.max_tokens, seed=1)
    old = {}
    for l in open(Path(args.old) / "raw.jsonl"):
        r = json.loads(l)
        if r["thinking"] and r["ok"] and r["finish"] == "stop":
            old[r["id"]] = r
    raw = (out / "raw.jsonl").open("w"); rows = []; stats = {}
    for bench, start, count in PLAN:
        items = load_bench(bench)[start:start + int(count * args.scale)]
        outs = llm.chat([[{"role": "user", "content": it["prompt"]}] for it in items], sp,
                        chat_template_kwargs={"enable_thinking": True}, use_tqdm=True)
        flat_items, flat = [], []
        for it, o in zip(items, outs):
            for c in o.outputs:
                flat_items.append(it); flat.append((c.text, len(c.token_ids), c.finish_reason))
        answers = [split_think(t)[1] if "</think>" in t else None for t, _, _ in flat]
        oks = grade_many(flat_items, answers)
        cands = {}
        for it, (t, nt, fin), ok in zip(flat_items, flat, oks):
            raw.write(json.dumps({"id": it["id"], "ok": ok, "tokens": nt, "finish": fin, "text": t}) + "\n")
            if ok and fin == "stop":
                cands.setdefault(it["id"], []).append((nt, t))
        allc, kept, first = [], [], []
        for it in items:
            c = list(cands.get(it["id"], []))
            if c: first.append(c[0][0])
            if it["id"] in old:
                c.append((old[it["id"]]["tokens"], old[it["id"]]["text"]))
            if not c:
                continue
            allc += [x[0] for x in c]
            nt, t = min(c)
            r, a = split_think(t)
            kept.append(nt)
            rows.append({"task": bench + "_think", "id": it["id"], "prompt": it["prompt"],
                         "reasoning": r, "answer": a, "tokens": nt})
        m = lambda x: sum(x) / max(1, len(x))
        stats[bench] = {"n": len(items), "kept": len(kept), "mean_shortest": m(kept),
                        "mean_all_correct": m(allc), "mean_first_correct": m(first)}
        print(bench, stats[bench], flush=True)
    for l in open(Path(args.old) / "sft.jsonl"):
        r = json.loads(l)
        if r["task"].endswith("_direct"):
            rows.append(r)
    (out / "sft.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (out / "stats.json").write_text(json.dumps(stats, indent=1))

if __name__ == "__main__":
    main()

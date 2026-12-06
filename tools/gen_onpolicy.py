"""Generate on-policy, answer-verified traces from the *stock* target model with vLLM.

Run with the system python (vLLM):  python3 tools/gen_onpolicy.py --model models/X --out data_gen/X
Writes  <out>/raw.jsonl  (every generation + verdict) and  <out>/sft.jsonl  (verified only,
in the schema ``train_loop.py --code-data`` reads).
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchlib import grade_many, load_bench, split_think

# (bench, thinking, slice start, count)
PLAN = [
    ("gsm8k_train", True, 0, 1500),
    ("math_train", True, 0, 3500),
    ("lc_train", True, 0, 1600),
    ("gsm8k_train", False, 1500, 800),
    ("math_train", False, 3500, 1500),
    ("lc_train", False, 1600, 1000),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu-frac", type=float, default=0.85)
    ap.add_argument("--think-max-tokens", type=int, default=3072)
    ap.add_argument("--direct-max-tokens", type=int, default=1024)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every pool size")
    ap.add_argument("--direct-only", action="store_true",
                    help="skip the thinking pools: prep_v3.py consumes only *_direct rows")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    llm = LLM(model=args.model, gpu_memory_utilization=args.gpu_frac, max_model_len=8192,
              limit_mm_per_prompt={"image": 0, "video": 0}, seed=0)
    raw = (out / "raw.jsonl").open("w")
    sft = (out / "sft.jsonl").open("w")
    stats = {}
    plan = [x for x in PLAN if not (args.direct_only and x[1])]
    for bench, thinking, start, count in plan:
        count = int(count * args.scale)
        items = load_bench(bench)[start : start + count]
        sp = (SamplingParams(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=1.5, max_tokens=args.think_max_tokens, seed=0)
              if thinking else SamplingParams(temperature=0.0, max_tokens=args.direct_max_tokens))
        outs = llm.chat([[{"role": "user", "content": it["prompt"]}] for it in items], sp,
                        chat_template_kwargs={"enable_thinking": thinking}, use_tqdm=True)
        texts = [o.outputs[0].text for o in outs]
        ntoks = [len(o.outputs[0].token_ids) for o in outs]
        fins = [o.outputs[0].finish_reason for o in outs]
        parts = [split_think(t) if thinking else ("", t.strip()) for t in texts]
        # a thinking generation with no </think> has no answer; split_think returns the whole
        # text as "answer" when no tag is present, so require the tag explicitly.
        answers = [(a if (not thinking or "</think>" in t) else None) for (r, a), t in zip(parts, texts)]
        oks = grade_many(items, answers)
        kept = 0
        for it, (r, a), ans, ok, nt, fin, t in zip(items, parts, answers, oks, ntoks, fins, texts):
            raw.write(json.dumps({"id": it["id"], "thinking": thinking, "ok": ok, "tokens": nt,
                                  "finish": fin, "text": t}) + "\n")
            if not ok or fin != "stop":
                continue
            kept += 1
            task = f"{bench}_{'think' if thinking else 'direct'}"
            if thinking:
                row = {"task": task, "id": it["id"], "prompt": it["prompt"], "reasoning": r,
                       "answer": ans, "tokens": nt}
            else:
                row = {"task": task, "id": it["id"], "tokens": nt,
                       "messages": [{"role": "user", "content": it["prompt"]},
                                    {"role": "assistant", "content": ans}]}
            sft.write(json.dumps(row) + "\n")
        key = f"{bench}/{'think' if thinking else 'direct'}"
        stats[key] = {"n": len(items), "correct": sum(oks), "kept": kept,
                      "mean_tokens": sum(ntoks) / max(1, len(ntoks)),
                      "capped": sum(f != "stop" for f in fins)}
        print(key, stats[key], flush=True)
        raw.flush(); sft.flush()
    (out / "stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

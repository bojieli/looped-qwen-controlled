"""Deterministic multiple-choice scoring for MMLU-Pro, by option-letter logprob.

The whole MoE finding rests on MMLU-Pro answer-only accuracy, which until now was measured by
*generating* up to 48 tokens and grading the text. That stacks three noise sources on one
number: sampling, truncation (the model often runs past 48 tokens mid-sentence), and lenient
regex grading, which moves scores by up to 30 points versus strict `\\boxed{}` parsing.

This scores the answer without generating anything: build the answer-only prompt, append each
candidate letter, and compare the model's logprob for that letter token. Deterministic, no
format compliance required, no grader. One forward pass per item (the prompt is shared, so the
letters are scored from a single pass over the prompt).

  python tools/mc_logit.py --model models/Qwen3.6-35B-A3B-8bit \\
      --checkpoint runs/v3_a3b_loop/s1b/ckpt_600.safetensors --passes 2 --n 500 \\
      --out runs/v3_a3b_loop/eval/mmlupro_logit.json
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
from benchlib import LETTERS, bare_prompt, load_bench  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--out", required=True)
    ap.add_argument("--memory-limit-gb", type=float, default=0)
    args = ap.parse_args()

    from mlx_lm import load
    from looped_qwen38 import LoopConfig, LoopedQwen38

    base, tok = load(args.model)
    base.eval()
    if args.checkpoint:
        meta = json.loads(Path(args.checkpoint).with_suffix(".json").read_text())
        cfg = LoopConfig.from_metadata(meta, num_passes=args.passes)
        model = LoopedQwen38(base, cfg)
        model.load_adapters(args.checkpoint)
        model.eval()
    else:
        assert args.passes == 1, "no checkpoint: only T=1 is meaningful"
        model = base
    mx.set_cache_limit(2 * 1024**3)
    if args.memory_limit_gb > 0:
        mx.set_memory_limit(int(args.memory_limit_gb * 1024**3))

    items = load_bench("mmlupro", args.n)
    # token id for each option letter as it would appear after the assistant turn begins
    letter_ids = {}
    for ch in LETTERS:
        for form in (ch, " " + ch):
            ids = tok.encode(form, add_special_tokens=False)
            if len(ids) == 1:
                letter_ids.setdefault(ch, []).append(ids[0])
    missing = [c for c in LETTERS if c not in letter_ids]
    if missing:
        print(f"warning: no single-token form for {missing}", flush=True)

    rows, t0 = [], time.perf_counter()
    for k, it in enumerate(items):
        prompt = list(tok.apply_chat_template(
            [{"role": "user", "content": bare_prompt(it)}],
            add_generation_prompt=True, enable_thinking=False))
        out = model(mx.array([prompt]))
        logits = out[0] if isinstance(out, tuple) else out
        lp = logits[0, -1].astype(mx.float32)
        lp = lp - mx.logsumexp(lp)
        scores = {}
        for ch, ids in letter_ids.items():
            scores[ch] = float(mx.max(mx.stack([lp[i] for i in ids])))
        pred = max(scores, key=scores.get)
        rows.append({"id": it["id"], "pred": pred, "gold": it["gold"], "ok": pred == it["gold"]})
        mx.clear_cache()
        if (k + 1) % 50 == 0:
            acc = sum(r["ok"] for r in rows) / len(rows)
            print(f"  {k+1}/{len(items)} acc={acc:.3f} "
                  f"{(k+1)/max(time.perf_counter()-t0,1e-6):.1f} item/s", flush=True)

    acc = sum(r["ok"] for r in rows) / len(rows)
    summ = {"bench": "mmlupro", "mode": "logit_mc", "T": args.passes, "n": len(rows),
            "acc": acc, "correct": sum(r["ok"] for r in rows), "checkpoint": args.checkpoint}
    print("SUMMARY", json.dumps(summ), flush=True)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"summary": summ, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()

"""Stage-2 "RLVR" of the authors' recipe, ported from their vLLM rollout worker to MLX generation
so it runs on any wrapper config (dense or MoE, looped or the no-loop control).

  ../.venv/bin/python ../tools/rlvr_mlx.py --model ../models/X --resume runs/.../s1b/ckpt_600.safetensors \
      --out ../runs/v3_X_loop/rlvr            (run from the loopedqwen/ directory)

Rollout logic (task mix, T=1 greedy probe, G sampled rollouts, reward, shortest-passing selection,
RLOO advantages) and the GSPO update are the authors' own functions from scripts/train_v3_rlvr.py;
only generation is replaced, the LoopConfig comes from the checkpoint metadata, and MTP is off.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "loopedqwen"))
sys.path.insert(0, str(ROOT / "loopedqwen" / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))

import train_v3_rlvr as R  # noqa: E402


def load_looped(model_dir, ckpt, num_passes):
    from mlx_lm import load
    from looped_qwen38 import LoopConfig, LoopedQwen38

    base, tok = load(model_dir)
    meta = json.loads(Path(ckpt).with_suffix(".json").read_text())
    cfg = LoopConfig.from_metadata(meta, num_passes=num_passes)
    model = LoopedQwen38(base, cfg)
    model.load_adapters(ckpt)
    model.eval()
    return model, tok, cfg


def gen(model, tok, prompts, max_toks, *, greedy, batch_size):
    """[(ids, finish)] for token-id prompts; sorted by budget so batches are homogeneous."""
    import mlx.core as mx
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.sample_utils import make_sampler
    from mlxgen import eos_list

    sampler = make_sampler(temp=0.0) if greedy else make_sampler(temp=0.85, top_p=0.95, top_k=20)
    out = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: (max_toks[i], len(prompts[i])))
    t0 = time.time(); ntok = 0
    for b0 in range(0, len(order), batch_size * 6):
        blk = order[b0:b0 + batch_size * 6]
        bg = BatchGenerator(model, max_tokens=max(max_toks[i] for i in blk), stop_tokens=[[t] for t in eos_list(tok)],
                            sampler=sampler, completion_batch_size=min(batch_size, len(blk)), prefill_batch_size=1)
        uids = bg.insert([prompts[i] for i in blk], [max_toks[i] for i in blk])
        u2i = dict(zip(uids, blk)); toks = {u: [] for u in uids}
        try:
            while u2i:
                resps = bg.next_generated()
                if not resps:
                    break
                for r in resps:
                    if r.uid not in toks:
                        continue
                    if r.finish_reason != "stop":
                        toks[r.uid].append(r.token)
                    if r.finish_reason is not None:
                        ids = toks.pop(r.uid); ntok += len(ids)
                        out[u2i.pop(r.uid)] = (ids, r.finish_reason)
        finally:
            bg.close(); mx.clear_cache()
        print(f"  [gen] {min(b0 + len(blk), len(order))}/{len(order)} {ntok / max(time.time() - t0, 1e-6):.0f} tok/s", flush=True)
    return [o if o is not None else ([], "error") for o in out]


def grade(jobs):
    res = {}
    with ProcessPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as ex:
        for f in as_completed([ex.submit(R._grade_worker, j) for j in jobs]):
            k, ok, rsn = f.result(); res[k] = (ok, rsn)
    return res


def rollouts(args):
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    rollout_file = out_dir / "rollouts_verified.jsonl"
    if rollout_file.exists() and rollout_file.stat().st_size > 4096:
        print("[rlvr] reusing", rollout_file); return rollout_file
    rng = random.Random(args.seed)
    pool = [json.loads(l) for l in Path(args.rlvr_pool).read_text().split("\n") if l.strip()]
    rng.shuffle(pool)
    bug = R.build_bugfix_rlvr_items(max(40, int(args.num_prompts * 0.25)), seed=args.seed)
    probs = bug + pool[: max(1, args.num_prompts - len(bug))]
    rng.shuffle(probs)
    model, tok, cfg = load_looped(args.model, args.resume, 1)
    forced_T = 2 if cfg.no_mixer else None  # control arm: one fixed adapter-on configuration
    metas = []
    for i, p in enumerate(probs):
        thinking = True if p.get("force_thinking") else (rng.random() < args.thinking_mix)
        effort = rng.choice(("medium", "xhigh")) if thinking else None
        T = 2 if rng.random() < args.t2_prob else 3
        ids = list(tok.apply_chat_template([{"role": "user", "content": p["prompt"]}], add_generation_prompt=True,
                                           enable_thinking=thinking))
        metas.append({"idx": i, "prob": p, "thinking": thinking, "T": forced_T or T, "prompt_ids": ids,
                      "max_tok": 3584 if thinking else 1280})
    raw = (out_dir / "rollouts_raw.jsonl").open("w")

    def text_of(m, ids):
        t = tok.decode(ids)
        return f"<think>\n{t}" if (m["thinking"] and not t.lstrip().startswith("<think>")) else t

    print(f"[rlvr] T=1 greedy probe on {len(metas)} prompts", flush=True)
    model.cfg.num_passes = 1
    outs = gen(model, tok, [m["prompt_ids"] for m in metas], [m["max_tok"] for m in metas], greedy=True, batch_size=args.batch_size)
    g = grade([(m["idx"], m["prob"], text_of(m, o[0]), m["thinking"]) for m, o in zip(metas, outs)])
    t1_pass = {k: v[0] for k, v in g.items()}
    print(f"[rlvr] T=1 pass rate {sum(t1_pass.values())}/{len(t1_pass)}", flush=True)

    groups = {m["idx"]: [] for m in metas}
    for T_cur in (2, 3):
        sub = [m for m in metas if m["T"] == T_cur]
        if not sub:
            continue
        model.cfg.num_passes = T_cur
        gp, gm, gmap = [], [], []
        for m in sub:
            for k in range(args.group_size):
                gp.append(m["prompt_ids"]); gm.append(m["max_tok"]); gmap.append((m["idx"], k))
        print(f"[rlvr] {len(gp)} rollouts at T={T_cur}", flush=True)
        outs = gen(model, tok, gp, gm, greedy=False, batch_size=args.batch_size)
        by = {m["idx"]: m for m in sub}
        texts = [text_of(by[mi], o[0]) for (mi, _), o in zip(gmap, outs)]
        graded = grade([(k, by[mi]["prob"], texts[k], by[mi]["thinking"]) for k, (mi, _) in enumerate(gmap)])
        for k, ((mi, gi), o) in enumerate(zip(gmap, outs)):
            m = by[mi]; ok, rsn = graded[k]
            raw_t = tok.decode(o[0])
            think_part = raw_t.partition("</think>")[0] if "</think>" in raw_t else (raw_t if m["thinking"] else "")
            rew = 1.0 if ok else 0.0
            if ok and not t1_pass.get(mi, False):
                rew += 0.30
            if ok and o[1] == "stop":
                rew += 0.08
            if m["thinking"] and (not ok) and len(think_part.strip()) < 350:
                rew -= 0.25
            groups[mi].append({"g": gi, "passed": ok, "reason": rsn, "reward": rew, "finish": o[1],
                               "prompt_ids": m["prompt_ids"], "gen_ids": list(o[0])})
            raw.write(json.dumps({"idx": mi, "T": T_cur, "thinking": m["thinking"], "passed": ok, "finish": o[1],
                                  "tokens": len(o[0]), "t1_pass": t1_pass.get(mi, False)}) + "\n")
    raw.close()

    sel, n_dw, n_mixed = [], 0, 0
    for m in metas:  # authors' selection, verbatim logic
        grp = groups[m["idx"]]
        if len(grp) < 2:
            continue
        rews = [x["reward"] for x in grp]; n_pass = sum(x["passed"] for x in grp); pt1 = t1_pass.get(m["idx"], False)
        if 0 < n_pass < len(grp):
            n_mixed += 1
            mean_r = sum(rews) / len(rews)
            std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rews) / len(rews)) + 0.10
            for x in grp:
                x["adv"] = (x["reward"] - (sum(rews) - x["reward"]) / (len(rews) - 1)) / std_r
            pos = [x for x in grp if x["passed"] and len(x["prompt_ids"]) + len(x["gen_ids"]) <= args.seq_len]
            neg = [x for x in grp if (not x["passed"]) and R.o_len_ok(x, args.seq_len)]
            if pos:
                bp = min(pos, key=lambda z: len(z["gen_ids"]))
                sel.append(R._pack_traj(m, bp, pt1, min(1.5, max(0.25, bp["adv"]))))
                n_dw += (not pt1)
            if pos and neg:
                sel.append(R._pack_traj(m, neg[0], pt1, max(-0.35, min(-0.10, neg[0]["adv"]))))
        elif n_pass == len(grp) and (not pt1):
            pos = [x for x in grp if len(x["prompt_ids"]) + len(x["gen_ids"]) <= args.seq_len]
            if pos:
                sel.append(R._pack_traj(m, min(pos, key=lambda z: len(z["gen_ids"])), pt1, 1.15)); n_dw += 1
    rng.shuffle(sel)
    rollout_file.write_text("\n".join(json.dumps(t) for t in sel) + "\n")
    print(f"[rlvr] saved {len(sel)} trajectories ({sum(t['adv'] > 0 for t in sel)} positive, {n_mixed} mixed groups, "
          f"{n_dw} depth wins)", flush=True)
    del model
    return rollout_file


def update(args, rollout_file):
    import looped_qwen38 as LQ
    import speculative

    meta = json.loads(Path(args.resume).with_suffix(".json").read_text())
    real = LQ.LoopConfig
    n_pass = 2 if meta.get("loop_config", meta).get("no_mixer") else 4

    class _Cfg:  # train_v3_rlvr hardcodes the 27B LoopConfig; hand it this checkpoint's instead
        def __new__(cls, **kw):
            return real.from_metadata(meta, num_passes=n_pass)
    LQ.LoopConfig = _Cfg
    speculative.resolve_mtp_file = lambda *a, **k: None
    try:
        R.run_update_phase(args, rollout_file)
    finally:
        LQ.LoopConfig = real


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--resume", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--phase", default="all", choices=["rollouts", "update", "all"])
    ap.add_argument("--rlvr-pool", default="data/v3_bugopt/rlvr_pool.jsonl")
    ap.add_argument("--cot-ret", default="data/gsm8k_train.parquet")
    ap.add_argument("--num-prompts", type=int, default=420)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--thinking-mix", type=float, default=0.75)
    ap.add_argument("--t2-prob", type=float, default=0.70)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--delta-chunk-size", type=int, default=128)
    ap.add_argument("--kl-window", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.2e-5)
    ap.add_argument("--lora-lr", type=float, default=4e-6)
    ap.add_argument("--eps-clip", type=float, default=0.20)
    ap.add_argument("--beta-ref", type=float, default=0.04)
    ap.add_argument("--lam-kl", type=float, default=0.20)
    ap.add_argument("--ret-frac", type=float, default=0.20)
    ap.add_argument("--memory-limit-gb", type=float, default=60.0)
    ap.add_argument("--ckpt-every", type=int, default=125)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.lam_mtp, args.mtp_weights, args.post_ckpt_cmd = 0.0, None, None
    rf = Path(args.out) / "rollouts_verified.jsonl"
    if args.phase in ("rollouts", "all"):
        rf = rollouts(args)
    if args.phase == "all":
        # fresh process for the update so rollout-time memory is fully released
        os.execv(sys.executable, [sys.executable, "-u", __file__] + [a for a in sys.argv[1:] if a not in ("--phase", "all")] + ["--phase", "update"])
    if args.phase == "update":
        update(args, rf)


if __name__ == "__main__":
    main()

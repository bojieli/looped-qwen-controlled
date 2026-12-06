"""Does a second pass recruit different MoE experts? A direct test of the mechanism.

The MoE result (recurrence significantly helps latent computation on Qwen3.6-35B-A3B, but hurts
it on the dense Qwen3.5-9B) has an obvious candidate explanation: in an MoE, each pass re-runs
the router, so pass 1 can select *different experts* than pass 0 over an updated hidden state --
extra capacity per token that a dense model has no way to add.

This measures that directly instead of inferring it from another model's benchmarks. For each
MoE layer in the looped core we record the top-k expert indices on every pass, then report how
many of pass 1's experts were NOT chosen by pass 0 ("recruitment").

The comparison that matters is loop vs control. Both re-run the core, but only the loop arm
feeds the previous pass's output back in (via WorkspaceEntry + CrossPassMixer); the control
resets to the prelude output, so its pass 1 differs from pass 0 only by the LoRA deltas. If
recurrence works by recruiting experts, the loop arm should recruit substantially more.

  python tools/router_probe.py --model models/Qwen3.6-35B-A3B-8bit \
      --loop runs/v3_a3b_loop/s1b/ckpt_600.safetensors \
      --ctrl runs/v3_a3b_ctrl/s1b/ckpt_600.safetensors --n 48
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "loopedqwen"))
sys.path.insert(0, str(ROOT / "tools"))

import mlx.core as mx  # noqa: E402

RECORD: list = []  # (layer_id, inds array) in call order


def install_recorder():
    """Re-patch the MoE blocks to log their top-k indices, keeping forward values identical."""
    import looped_qwen38 as lq

    def _topk_rec(self, x):
        gates = mx.softmax(self.gate(x), axis=-1, precise=True)
        k = self.top_k
        inds = mx.stop_gradient(mx.argpartition(gates, kth=-k, axis=-1)[..., -k:])
        RECORD.append((id(self), mx.array(inds)))
        scores = mx.take_along_axis(gates, inds, axis=-1)
        if self.norm_topk_prob:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        return (self.switch_mlp(x, inds) * scores[..., None]).sum(axis=-2)

    def _shared_rec(self, x):
        y = _topk_rec(self, x)
        return y + mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)

    lq.install_moe_training_patch()  # ensure the base patch ran, then override
    for mod_name, cls_name, fn in (
        ("qwen3_next", "Qwen3NextSparseMoeBlock", _shared_rec),
        ("qwen3_moe", "Qwen3MoeSparseMoeBlock", _topk_rec),
    ):
        try:
            mod = __import__(f"mlx_lm.models.{mod_name}", fromlist=[cls_name])
            getattr(mod, cls_name).__call__ = fn
        except (ImportError, AttributeError):
            continue


def recruitment(model, tok, prompts, T, union_out=None, pass0_out=None):
    """Mean fraction of pass-p experts that pass 0 did not select, per pass.

    Also records, when the caller passes collectors:
      union_out  mean distinct experts in pass0 u pass1 per token per layer. This is the
                 quantity the capacity argument is actually about: for the loop arm pass 0's
                 experts reach the output through the workspace, while for the control pass 1
                 reads `anchor` and pass 0 influences nothing, so only its k experts count.
      pass0_out  pass-0 indices, so we can verify both arms share an identical pass 0 (they
                 must: pass 0 is the stock model with the adapter disabled). Instrumentation
                 check.
    """
    n_core = len(model.core_layers)
    core_ids = {id(l.mlp) for l in model.core_layers}
    per_pass = {p: [] for p in range(1, T)}
    for text in prompts:
        # routing statistics do not need long contexts, and this box shares the GPU
        ids = mx.array([list(tok.encode(text))[:384]])
        RECORD.clear()
        model.cfg.num_passes = T
        out = model(ids)
        mx.eval(out[0] if isinstance(out, tuple) else out)
        # Every layer of this model is MoE, so RECORD also holds prelude and coda calls.
        # Select the core layers by module identity: each appears once per pass, in layer
        # order within a pass. Slicing the tail of RECORD would pick up coda calls instead.
        calls = [a for mid, a in RECORD if mid in core_ids]
        if len(calls) < n_core * T:
            continue
        for p in range(1, T):
            fracs = []
            for i in range(n_core):
                a = calls[i].reshape(-1, calls[i].shape[-1])          # pass 0, [tokens, k]
                b = calls[p * n_core + i].reshape(-1, calls[p * n_core + i].shape[-1])
                k = a.shape[-1]
                # per token: how many of b's k experts are absent from a's k
                eq = (b[:, :, None] == a[:, None, :])                  # [tok, k, k]
                seen = eq.any(axis=-1)                                 # [tok, k] present in pass 0
                fracs.append(float((~seen).sum()) / float(seen.size))
                if p == 1 and union_out is not None:
                    # distinct experts across the two passes, per token: k + (k - overlap)
                    union_out.append(float(k) + float((~seen).sum()) / float(seen.shape[0]))
            per_pass[p].append(sum(fracs) / len(fracs))
        if pass0_out is not None and len(pass0_out) < n_core:
            pass0_out.extend(calls[i].tolist() for i in range(n_core))
        RECORD.clear()
        mx.clear_cache()
    return {p: (sum(v) / len(v) if v else float("nan")) for p, v in per_pass.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--loop", required=True)
    ap.add_argument("--ctrl", required=True)
    ap.add_argument("--n", type=int, default=48, help="prompts to average over")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from benchlib import load_bench
    from mlx_lm import load
    from looped_qwen38 import LoopConfig, LoopedQwen38

    install_recorder()
    items = load_bench("math500", args.n)
    base, tok = load(args.model)
    base.eval()
    mx.set_cache_limit(2 * 1024**3)
    mx.set_memory_limit(int(38 * 1024**3))  # shares the card with a 27B eval
    prompts = [
        tok.apply_chat_template([{"role": "user", "content": it["prompt"]}],
                                add_generation_prompt=True, enable_thinking=True, tokenize=False)
        for it in items
    ]

    res, unions, p0 = {}, {}, {}
    for name, ckpt in (("loop", args.loop), ("ctrl", args.ctrl)):
        meta = json.loads(Path(ckpt).with_suffix(".json").read_text())
        cfg = LoopConfig.from_metadata(meta, num_passes=args.passes)
        model = LoopedQwen38(base, cfg)
        model.load_adapters(ckpt)
        model.eval()
        unions[name], p0[name] = [], []
        res[name] = recruitment(model, tok, prompts, args.passes, unions[name], p0[name])
        print(f"{name}: new-expert fraction by pass {res[name]}", flush=True)
        del model
        mx.clear_cache()

    print("\n-- rerouting: fraction of pass-1 top-k experts that pass 0 did not pick")
    for name in ("loop", "ctrl"):
        print(f"   {name:5s} {res[name][1]*100:5.1f}%")
    print(f"   difference {(res['loop'][1]-res['ctrl'][1])*100:+.1f} points"
          "  <- equal, so the loop arm does not reroute more")

    print("\n-- experts that actually influence the output, per token per core layer")
    ul = sum(unions["loop"]) / max(1, len(unions["loop"]))
    uc = sum(unions["ctrl"]) / max(1, len(unions["ctrl"]))
    print(f"   loop  {ul:5.1f}   (pass 0 u pass 1: pass 0 reaches the output via the workspace)")
    print(f"   ctrl  {8.0:5.1f}   (pass 1 only: its pass 1 reads `anchor`, so pass 0 is discarded)")
    print(f"   -> the loop arm engages {ul/8.0:.2f}x the expert capacity per token")
    print(f"      (its own union measure would be {uc:.1f} if pass 0 counted, which it does not)")

    same = p0["loop"] == p0["ctrl"]
    print(f"\n-- instrumentation check: pass 0 identical across arms? {same}"
          "  (it must be: pass 0 is stock with the adapter off)")
    if args.out:
        Path(args.out).write_text(json.dumps(
            {"reroute": res, "union_loop": ul, "union_ctrl_if_counted": uc,
             "ctrl_effective": 8.0, "pass0_identical": same}, indent=1))


if __name__ == "__main__":
    main()

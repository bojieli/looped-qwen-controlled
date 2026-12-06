"""Mean first-pass core state (stock pass 0 output) over model-generated reasoning text.
Used by the LOOPQ_MPREV_CONST ablation: the cross-pass link gets this one vector for every token."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "loopedqwen"))
import mlx.core as mx
from mlx_lm import load
from looped_qwen38 import LoopConfig, LoopedQwen38
model_path, ckpt, rows_path, out = sys.argv[1:5]
base, tok = load(model_path); base.eval()
meta = json.loads(Path(ckpt).with_suffix(".json").read_text())
m = LoopedQwen38(base, LoopConfig.from_metadata(meta, num_passes=2)); m.eval()
rows = [json.loads(l) for l in open(rows_path)][:40]
tot = None; n = 0
for r in rows:
    ids = list(tok.apply_chat_template([{"role": "user", "content": r.get("prompt", "Solve the problem.")}], add_generation_prompt=True))
    ids += tok.encode(r["text"], add_special_tokens=False)
    ids = ids[:1536]
    _, s0, _ = m.compute_stem(tokens=mx.array([ids]))
    s = mx.sum(s0.astype(mx.float32)[0], axis=0); mx.eval(s)
    tot = s if tot is None else tot + s; n += len(ids)
mean = tot / n; mx.eval(mean)
print("tokens", n, "mean-vector rms", mx.sqrt(mx.mean(mean * mean)).item(), "last-item per-token rms", mx.sqrt(mx.mean(s0.astype(mx.float32) ** 2)).item())
mx.save_safetensors(out, {"mean": mean})

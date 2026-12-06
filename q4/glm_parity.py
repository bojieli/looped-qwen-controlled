#!/usr/bin/env python3
"""Cross-stack parity fixture for the GLM-gate arm.

Fills the GLM adapter with fixed random NON-trivial values (gates open, LoRA B != 0), scores held-out NLL at
T=1 (stock) and T=2 in the trainer's PyTorch model, and writes the serving checkpoint. Serving that
checkpoint with the patched vLLM plugin and scoring the same rows (vllm_nll.py) must give the same NLL.

  PYTHONPATH=/root/lq/q4:/workspace/loopedqwen-next/src python3 glm_parity.py /root/model /root/anchors_qwen4_b12 /root/runs/glm_parity 16
"""
import json, sys
import torch
from looped_qwen_next.anchor_store import BoundaryAnchorStore, load_qwen4_fp8_causal_lm_selective
from looped_qwen_next.loop_math import LoopNextConfig, chunked_head_ce_kl_stop
from glm_model import GLMLoopedQwen4Exp

model_path, store_path, out_dir, n_rows = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
dev = torch.device("cuda")
base = load_qwen4_fp8_causal_lm_selective(model_path, mode="suffix", core_start=12, compute_dtype=torch.bfloat16,
                                          device=dev, pin_layers="all")
cfg = LoopNextConfig(hidden_size=int(base.config.hidden_size), hc_count=int(base.config.hc_count), core_start=12,
                     core_end=28, num_passes=2, max_trained_passes=2, mixer_layers=(15, 19, 23, 27),
                     mixer_source="core_exit", coda_lora_layers=8, gate_lora_rank=16, loop_cd_omega=0.0)
m = GLMLoopedQwen4Exp(base, cfg)
m.unload_prelude_and_ple()
gen = torch.Generator().manual_seed(1234)
with torch.no_grad():
    for mod in m._core_loras + m._coda_loras:
        mod.lora_b.copy_((torch.randn(mod.lora_b.shape, generator=gen) * 0.004).to(mod.lora_b.device))
    for j, (g, b) in enumerate(((0.3, 0.1), (0.2, -0.1))):
        dg = m.damp_gates[j]
        dg.g.fill_(g); dg.b.fill_(b)
        dg.w.copy_((torch.randn(dg.w.shape, generator=gen) * 0.02).to(dg.w.device))
m.eval()
store = BoundaryAnchorStore(store_path)
# same order as the rows jsonl "val" bucket
rows = [json.loads(l) for l in open("/root/data/qwen4_35b_rows.jsonl") if l.strip()]
val_ids = [r["row_id"] for r in rows if r.get("bucket") == "val"][:n_rows]
metas = {e.row_id: e for e in store.entries("val")}
sums = {"nll_t1": 0.0, "nll_t2": 0.0}; tot = 0
with torch.no_grad():
    for rid in val_ids:
        meta = metas[rid]
        _, t = store.load_entry(rid, verify_sha256=False, device=dev)
        ah = t["anchor_h"].unsqueeze(0).to(dev, torch.bfloat16)
        ids = t["input_ids"].to(dev)
        L = ah.shape[1]
        labels = torch.full((1, L), -100, dtype=torch.long, device=dev)
        labels[0, : L - 1] = ids[1:]
        if meta.prompt_len > 1:
            labels[0, : meta.prompt_len - 1] = -100
        n = int((labels != -100).sum())
        tot += n
        for k, T in (("nll_t1", 1), ("nll_t2", 2)):
            out = m.forward_from_anchor(ah, num_passes=T)
            sums[k] += float(chunked_head_ce_kl_stop(out.last_hidden_state, m.lm_head.weight, labels,
                                                     stop_token_ids=(248069, 248046))["ce"]) * n
m.save_alesha_v3_checkpoint(f"{out_dir}/ckpt_alesha_v3.safetensors", step=0)
print(json.dumps({"rows": len(val_ids), "tokens": tot, **{k: v / tot for k, v in sums.items()}, **m.last_gate_stats}))

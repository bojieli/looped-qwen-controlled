#!/usr/bin/env python3
"""Numerical check that the GLM-gate loop is the stock model at init (and that its gates get gradient).

  PYTHONPATH=/root/lq/q4:/workspace/loopedqwen-next/src python3 glm_identity.py /root/model /root/anchors_qwen4_b12
"""
import json, sys
import torch
from looped_qwen_next.anchor_store import BoundaryAnchorStore, load_qwen4_fp8_causal_lm_selective
from looped_qwen_next.loop_math import LoopNextConfig, chunked_head_ce_kl_stop
from glm_model import GLMLoopedQwen4Exp

model_path, store_path = sys.argv[1], sys.argv[2]
dev = torch.device("cuda")
base = load_qwen4_fp8_causal_lm_selective(model_path, mode="suffix", core_start=12, compute_dtype=torch.bfloat16,
                                          device=dev, pin_layers="all")
cfg = LoopNextConfig(hidden_size=int(base.config.hidden_size), hc_count=int(base.config.hc_count), core_start=12,
                     core_end=28, num_passes=2, max_trained_passes=2, mixer_layers=(15, 19, 23, 27),
                     mixer_source="core_exit", coda_lora_layers=8, gate_lora_rank=16, loop_cd_omega=0.0)
m = GLMLoopedQwen4Exp(base, cfg)
m.unload_prelude_and_ple()
store = BoundaryAnchorStore(store_path)
res = {}
for k, meta in enumerate(store.entries("val")[:4]):
    _, t = store.load_entry(meta.row_id, verify_sha256=False, device=dev)
    ah = t["anchor_h"].unsqueeze(0).to(dev, torch.bfloat16)
    for mode in ("eval", "train"):
        m.train(mode == "train")
        with torch.no_grad():
            h1 = m.forward_from_anchor(ah, num_passes=1).last_hidden_state.float()
            h2 = m.forward_from_anchor(ah, num_passes=2).last_hidden_state.float()
            h3 = m.forward_from_anchor(ah, num_passes=3).last_hidden_state.float()
        res[f"row{k}_{mode}"] = {"L": int(ah.shape[1]), "max_abs_T2_vs_stock": float((h2 - h1).abs().max()),
                                 "max_abs_T3_vs_T2": float((h3 - h2).abs().max()),
                                 "stock_abs_mean": float(h1.abs().mean())}
# gradient reaches both gate scalars at init
m.train()
ids = t["input_ids"].to(dev)
labels = torch.full((1, ah.shape[1]), -100, dtype=torch.long, device=dev)
labels[0, :-1] = ids[1:]
out = m.forward_from_anchor(ah, num_passes=2)
loss = chunked_head_ce_kl_stop(out.last_hidden_state, m.lm_head.weight, labels, stop_token_ids=(248069, 248046))["loss"]
loss.backward()
res["grad_g0"] = float(m.damp_gates[0].g.grad.abs().item())
res["grad_g1"] = float(m.damp_gates[1].g.grad.abs().item())
res["n_lora_with_grad"] = sum(1 for mod in m._core_loras if mod.lora_b.grad is not None and float(mod.lora_b.grad.abs().sum()) > 0)
print(json.dumps(res, indent=1))

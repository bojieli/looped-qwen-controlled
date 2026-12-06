"""GLM-5.4-style loop for upstream's PyTorch Qwen4 trainer (subclass, upstream files untouched).

Port of the `glm_gate` mode in loopedqwen/looped_qwen38.py (MLX) to `LoopedQwen4Exp`:

    x1 = x0 + c1 * (core(x0) - x0)          c1 = g1 * 2*sigmoid(w1 . rmsnorm(x0) + b1)   (0 at init)
    x2 = core(x1) - c2 * (core(x1) - x1)    c2 = g2 * 2*sigmoid(w2 . rmsnorm(x1) + b2)   (0 at init)
    out = coda(x2)

* one scalar gate per token per pass, computed from the state ENTERING the pass (GLM's damp gate);
* the first pass is trainable and gated; both passes share one set of core LoRA weights
  (no per-pass conditioning), GLM trains shared weights for both passes;
* no workspace entry, no cross-pass mixers;
* at init (g = 0, LoRA B = 0): x1 == x0 and x2 == core(x0), i.e. the stock forward, exactly.

State is the 4-stream hyper-connection residual (4 x 2048 = 8192 wide); the gate reads all of it.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from looped_qwen_next.model import LoopedForwardOutput, LoopedQwen4Exp

EPS = 1e-6


class DampGate(nn.Module):
    def __init__(self, dim: int, open_init: bool) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.zeros(dim, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.g = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.open_init = bool(open_init)

    def coeff(self, x_in: torch.Tensor) -> torch.Tensor:
        xf = x_in.float()
        n = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + EPS)
        return (self.g * 2.0 * torch.sigmoid(n @ self.w + self.b)).unsqueeze(-1)

    def forward(self, x_in: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        c = self.coeff(x_in)
        xf, hf = x_in.float(), h.float()
        out = (hf - c * (hf - xf)) if self.open_init else (xf + c * (hf - xf))
        return out.to(h.dtype)


class GLMLoopedQwen4Exp(LoopedQwen4Exp):
    def __init__(self, base_causal_lm: nn.Module, loop_cfg) -> None:
        super().__init__(base_causal_lm, loop_cfg)
        dev = self.lm_head.weight.device
        self.damp_gates = nn.ModuleList(
            [DampGate(loop_cfg.stream_dim, open_init=False), DampGate(loop_cfg.stream_dim, open_init=True)]
        ).to(dev)
        # entry / mixers are unused in this mode: keep them out of the optimizer and the checkpoint
        for p in self.workspace_entry.parameters():
            p.requires_grad_(False)
        for p in self.cross_pass_mixers.parameters():
            p.requires_grad_(False)
        self.last_gate_stats: dict = {}

    # ---- parameters / checkpoint -------------------------------------------------------------
    def all_loop_named_parameters(self) -> List[Tuple[str, nn.Parameter]]:
        out = [(n, p) for n, p in super().all_loop_named_parameters()
               if not (n.startswith("workspace_entry.") or n.startswith("cross_pass_mixers."))]
        for n, p in self.damp_gates.named_parameters():
            out.append((f"damp_gates.{n}", p))
        return out

    def parameter_groups(self, base_lr=1e-4, gate_lr_mult=20.0, weight_decay=0.01, *, lora_lr=None,
                         scale_lora_by_out_dim=False, damp_lr: float = 1e-3, damp_w_lr: float = 1e-5):
        # The per-token projection w is stream_dim (8192) wide and its input has unit RMS, so under Adam's
        # sign-like steps the gate logit can move by ~lr * 8192 per step: at the scalar LR (5e-3) it saturated
        # the sigmoid within ~6 steps (first run, kept as q4_glm_s1_wlr5e-3). w therefore gets its own small LR.
        damp = list(self.damp_gates.parameters())
        damp_w = [dg.w for dg in self.damp_gates]
        damp_gb = [p for dg in self.damp_gates for p in (dg.g, dg.b)]
        damp_ids = {id(p) for p in damp}
        groups, gate_params, lora_params = super().parameter_groups(
            base_lr=base_lr, gate_lr_mult=gate_lr_mult, weight_decay=weight_decay, lora_lr=lora_lr,
            scale_lora_by_out_dim=scale_lora_by_out_dim)
        for g in groups:
            g["params"] = [p for p in g["params"] if id(p) not in damp_ids]
        groups = [g for g in groups if g["params"]]
        groups.insert(0, {"params": damp_gb, "lr": damp_lr, "base_lr": damp_lr, "weight_decay": 0.0,
                          "group_name": "gates_damp"})
        groups.insert(1, {"params": damp_w, "lr": damp_w_lr, "base_lr": damp_w_lr, "weight_decay": 0.0,
                          "group_name": "gates_damp_w"})
        gate_params = [p for p in gate_params if id(p) not in damp_ids] + damp
        lora_params = [p for p in lora_params if id(p) not in damp_ids]
        return groups, gate_params, lora_params

    def export_alesha_v3_state_dict(self):
        sd = super().export_alesha_v3_state_dict()
        for n, p in self.damp_gates.named_parameters():
            sd[f"damp_gates.{n}"] = p.detach().cpu().contiguous()
        return sd

    def gate_diagnostics(self):
        d = super().gate_diagnostics()
        with torch.no_grad():
            d["damp_g0"] = round(float(self.damp_gates[0].g.item()), 5)
            d["damp_g1"] = round(float(self.damp_gates[1].g.item()), 5)
        d.update(self.last_gate_stats)
        return d

    # ---- forward -----------------------------------------------------------------------------
    def _core(self, x, pos_emb, use_ckpt, doc_ids, cu_seqlens, conv_mask, lora: bool, rec=None):
        cs, ce = self.loop_cfg.core_start, self.loop_cfg.core_end
        for lid in range(cs, ce):
            if lora:
                x = self._run_layer_maybe_ckpt(lid, x, pos_emb, p_eff=None, r_eff=None, is_core_extra=True,
                                               use_ckpt=use_ckpt, doc_ids=doc_ids, cu_seqlens=cu_seqlens,
                                               conv_mask=conv_mask, record_topk_into=rec)
            else:
                x = self._run_single_layer(self.text_model.layers[lid], x, pos_emb, doc_ids=doc_ids,
                                           cu_seqlens=cu_seqlens, conv_mask=conv_mask)
        return x

    def forward_from_anchor(self, anchor_h, position_ids=None, *, num_passes=None, doc_ids=None, cu_seqlens=None,
                            conv_mask=None, zero_gates=False, anchor_only=False, force_carry=False,
                            control_t1=False, return_teacher_coda=False, return_pre_mixer=False,
                            apply_loop_cd=False, loop_cd_omega=None, loop_cd_ref=None,
                            track_expert_jaccard=False) -> LoopedForwardOutput:
        T = 1 if control_t1 else int(num_passes if num_passes is not None else self.loop_cfg.num_passes)
        if control_t1 or T == 1 or zero_gates:
            return super().forward_from_anchor(
                anchor_h, position_ids, num_passes=1 if zero_gates else num_passes, doc_ids=doc_ids,
                cu_seqlens=cu_seqlens, conv_mask=conv_mask, control_t1=control_t1,
                return_teacher_coda=return_teacher_coda, return_pre_mixer=return_pre_mixer)

        pos_emb = self._compute_position_embeddings(anchor_h[..., :1], position_ids)
        use_ckpt = bool(self.training and self.loop_cfg.grad_checkpoint)
        n_layers = int(self.config.num_hidden_layers)
        ce = self.loop_cfg.core_end
        kw = dict(doc_ids=doc_ids, cu_seqlens=cu_seqlens, conv_mask=conv_mask)
        anchor = anchor_h.detach()

        teacher_h = None
        if return_teacher_coda:
            with torch.no_grad():
                self._set_core_lora_state(False)
                self._set_coda_lora_state(False)
                ht = self._core(anchor, pos_emb, False, lora=False, **kw)
                for lid in range(ce, n_layers):
                    ht = self._run_single_layer(self.text_model.layers[lid], ht, pos_emb, **kw)
                teacher_h = self.text_model.hyper_connection_mixer(ht).detach()

        x = anchor
        stats = {}
        for p in range(T):
            gate = self.damp_gates[min(p, 1)]  # pass 0: closed-init gate; later passes: open-init gate
            x_in = anchor if (anchor_only and p == T - 1) else x
            h = self._core(x_in, pos_emb, use_ckpt, lora=True, **kw)
            if use_ckpt:
                x = grad_checkpoint(lambda a, b, _g=gate: _g(a, b), x_in, h, use_reentrant=False)
            else:
                x = gate(x_in, h)
            with torch.no_grad():
                c = gate.coeff(x_in)
                beta = (1.0 - c) if gate.open_init else c
                stats[f"beta{p}_mean"] = round(float(beta.mean().item()), 5)
                stats[f"beta{p}_max"] = round(float(beta.max().item()), 5)
                stats[f"beta{p}_min"] = round(float(beta.min().item()), 5)
        self._set_core_lora_state(False)
        self.last_gate_stats = stats

        self._set_coda_lora_state(True)
        for lid in range(ce, n_layers):
            x = self._run_layer_maybe_ckpt(lid, x, pos_emb, p_eff=None, r_eff=None, is_core_extra=False,
                                           use_ckpt=use_ckpt, **kw)
        self._set_coda_lora_state(False)
        return LoopedForwardOutput(last_hidden_state=self.text_model.hyper_connection_mixer(x),
                                   teacher_hidden_state=teacher_h,
                                   pre_mixer_stream=x if return_pre_mixer else None)

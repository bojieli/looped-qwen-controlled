"""Batched MLX generation shared by the evaluator and the MLX on-policy trace generator."""
from __future__ import annotations

import mlx.core as mx


EARLY_STOP = ("\n\nConsidering the limited time by the user, I have to give the solution based on "
              "the thinking directly now.\n</think>")


def eos_list(tok):
    eos = tok.eos_token_ids
    return sorted(set(eos if isinstance(eos, (list, tuple, set)) else [eos]))


def generate_block(model, tok, prompts, *, thinking: bool, max_tokens: int, batch_size: int,
                   presence_ctx: int = 8192, think_budget: int = 0):
    """Generate for a list of token-id prompts. Returns [(token_ids, finish_reason)] in order.

    Thinking runs use the model card's sampling (temperature 1.0, top_p 0.95, top_k 20,
    presence_penalty 1.5); greedy thinking makes the stock models loop. Other runs are greedy.
    """
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.sample_utils import make_logits_processors, make_sampler

    if thinking:
        sampler = make_sampler(temp=1.0, top_p=0.95, top_k=20)
        procs = make_logits_processors(presence_penalty=1.5, presence_context_size=presence_ctx)
    else:
        sampler, procs = make_sampler(temp=0.0), None
    if think_budget and thinking:
        # Thinking budget, as in the official Qwen docs (qwen.readthedocs.io quickstart): once the
        # reasoning reaches the budget without closing, the early-stopping prompt is appended and
        # the model writes its answer from what it has. The same idea covers the other way a turn
        # can end with no answer: end-of-turn sampled inside <think> is turned into </think>.
        enc = lambda t: list(tok.encode(t, add_special_tokens=False))
        eos_ids = mx.array(eos_list(tok))
        harmony = len(enc("<|channel|>")) == 1 and "<|channel|>" in tok.decode(enc("<|channel|>"))
        if harmony:  # gpt-oss: reasoning is the analysis channel; closing it opens `final`
            chan_id, = enc("<|channel|>")
            close_id, = enc("<|end|>")
            start_id, = enc("<|start|>")
            forced = enc(EARLY_STOP.replace("\n</think>", "")
                         + "<|end|><|start|>assistant<|channel|>final<|message|>")
            closed = lambda t: mx.sum(t == chan_id).item() >= 2
        else:
            close_id, = enc("</think>")
            start_id, = enc("<|im_start|>")
            forced = enc(EARLY_STOP)
            assert forced[-1] == close_id, forced
            closed = lambda t: mx.any(t == close_id).item()

        def budget(tokens, logits):
            if closed(tokens):
                return logits
            n = tokens.shape[-1]
            if harmony:  # generation starts at the first channel marker (the prompt has none)
                start = min(mx.min(mx.where(tokens == chan_id, mx.arange(n), n)).item(), n - 1)
            else:
                start = mx.max(mx.where(tokens == start_id, mx.arange(n), -1)).item()
            j = (n - 1 - start) - think_budget          # tokens generated past the budget
            if j >= 0:
                out = mx.full(logits.shape, -mx.inf, dtype=logits.dtype)
                out[..., forced[min(j, len(forced) - 1)]] = 0.0
                return out
            eos_mass = mx.logsumexp(logits[..., eos_ids], axis=-1)
            logits[..., close_id] = mx.logaddexp(logits[..., close_id], eos_mass)
            logits[..., eos_ids] = -mx.inf
            return logits

        procs = list(procs) + [budget]
    bg = BatchGenerator(model, max_tokens=max_tokens, stop_tokens=[[t] for t in eos_list(tok)],
                        sampler=sampler, logits_processors=procs,
                        completion_batch_size=min(batch_size, len(prompts)), prefill_batch_size=1)
    uids = bg.insert(prompts, [max_tokens] * len(prompts))
    u2i = {u: i for i, u in enumerate(uids)}
    toks = {u: [] for u in uids}
    res = {}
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
                    res[u2i.pop(r.uid)] = (toks.pop(r.uid), r.finish_reason)
    finally:
        bg.close()
        mx.clear_cache()
    return [res.get(i, ([], "error")) for i in range(len(prompts))]

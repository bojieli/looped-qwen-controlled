# Does looping do the work? A controlled replication of the Looped-Qwen retrofit

> **Historical working notes.** Written while the project was running and kept for the record. Parts are superseded: early results here predate the shared thinking budget, the link ablations, the per-token-gate and revised designs, and all Qwen4 work. The current numbers are in [`RESULTS.md`](../RESULTS.md) and the article in [`article/x_article.md`](../article/x_article.md). File names such as `RESULTS_9B.md` in the text refer to the `WORKING_NOTES_*.md` files in this folder.


The "Looped Qwen3.8-27B" post retrofits recurrent depth into a stock model with a single LoRA
adapter — prelude once, core layers T times, coda once — and reports dramatically shorter
reasoning at equal or better accuracy. The write-up has **no non-looped control**, so "looping
causes this" was never separated from "the training data causes this."

This replication runs the authors' full recipe twice per model: once with recurrent depth, once
with a matched control. Per-model detail in `RESULTS_9B.md` and `RESULTS_A3B.md`.

## Update 2026-12-04: multi-seed thinking-token study (supersedes the headline below where they differ)

Everything in this section is thinking mode, 150 items per benchmark, 16,384-token cap, paired
loop vs control on identical items, with the **Qwen-docs thinking budget on both arms** (at
14,336 reasoning tokens the early-stop sentence and `</think>` are forced; before that, any
end-of-turn probability inside `<think>` is moved onto `</think>`). Results live in
`runs/<run>/eval_budget/`; `tools/budget_table.py` prints the tables.

**Why the budget.** Without it, fine-tuned arms sometimes emit end-of-turn *inside* the
reasoning block and give no answer, which is graded wrong. That one failure produced two false
readings: a 15-point "loop loses accuracy" on Qwen3.6-35B seed 3 (21 of 150 no-answer stops in
the loop arm) and a "loop preserves accuracy" on Qwen3-30B (4-12 no-answer stops in the control).
With the budget there are zero no-answer stops in every arm, and both readings disappear.

### Loop vs control, thinking tokens and accuracy

| Model | Seeds | Benchmark | Think tokens loop / control | Per-seed change | Accuracy wins / losses (loop) |
|---|---|---|---|---|---|
| Qwen3.6-35B-A3B | 5 | GSM8K | 268 / 747 | -50% to -72% | 14 / 23 (p=0.19) |
| | 5 | MATH-500 | 1,286 / 1,918 | -10% to -47% | 20 / 33 (p=0.10) |
| | 5 | MMLU-Pro | 1,134 / 1,697 | -13% to -45% | 51 / 58 (p=0.57) |
| Qwen3.5-35B-A3B | 2 | GSM8K | 285 / 597 | -40%, -60% | 4 / 2 |
| | 2 | MATH-500 | 1,072 / 2,555 | -56%, -60% | 17 / 12 |
| Qwen3-30B-A3B | 3 | GSM8K | 1,150 / 1,136 | -6% to +9% | 4 / 2 |
| | 3 | MATH-500 | 2,656 / 2,852 | -12% to -1% | 14 / 12 |
| Qwen3-Next-80B-A3B (thinking-only, 4-bit) | 1 | GSM8K | 287 / 267 | +7% | 7 / 3 |
| | 1 | MATH-500 | 1,071 / 1,067 | 0% | 10 / 10 |
| gpt-oss-20b | 1 | GSM8K | 343 / 270 | +27% | 5 / 14 (p=0.06) |
| | 1 | MATH-500 | 1,404 / 1,247 | +13% | 10 / 11 |
| Qwen3.8-27B (dense, no budget) | 3 | MATH-500 | 1,250 / 1,186 | -4% to +18% | 12 / 5 |
| | 3 | MMLU-Pro | 1,435 / 1,653 | -32% to +10% | 25 / 15 |
| Qwen3.5-9B (dense, no budget) | 3 | GSM8K | 540 / 588 | -22% to +9% | 11 / 9 |
| | 3 | MATH-500 | 2,001 / 2,949 | -20% to -50% | 30 / 16 |

The 80B, 27B and 9B rows are from the original evals (`eval/`), not re-scored with the budget;
a 9B re-score is running. The 80B and gpt-oss rows are one seed each.

### What this supports

1. **The loop saving is real on the Qwen 35B-A3B architecture and reproduces across
   checkpoints.** Qwen3.6-35B: fewer thinking tokens than the control on all 15 seed x benchmark
   pairs, including a non-maths benchmark. Qwen3.5-35B (same config: 40 layers, 256 experts x 8,
   shared expert; previous checkpoint): same size of saving on both seeds. So the effect is not a
   property of one checkpoint.
2. **It is not free on Qwen3.6-35B.** Pooled over GSM8K and MATH-500 the loop arm has 34 wins and
   56 losses against the control (roughly 1.5-2 points); MMLU-Pro is tied. Qwen3.5-35B shows no
   deficit so far (21 wins, 14 losses, two seeds).
3. **It is not a general MoE property.** Qwen3-30B (3 seeds), the 80B and gpt-oss-20b show no
   saving. On gpt-oss-20b the recipe as a whole is a net loss: stock scores 97.3% / 87.3%
   (GSM8K / MATH-500) at 303 / 1,075 thinking tokens, the control 92.0% / 81.3% at 270 / 1,247.
   The training set is built from Qwen-style traces and gpt-oss already reasons briefly.
4. **Dense models: no consistent saving.** The 27B flips sign across seeds on MMLU-Pro and is
   flat on MATH-500. The 9B shows a MATH-500 saving on all three seeds but not on GSM8K.
5. **Most of the reduction against stock is the training data, on every model.** Stock ->
   control -> loop mean thinking tokens: Qwen3.6-35B GSM8K 2,767 -> 761 -> 273 and MATH-500
   6,931 -> 1,708 -> 1,207 (original evals); Qwen3-30B 1,751 -> 1,168 -> 1,132 and 3,892 ->
   3,049 -> 2,804; 80B 1,264 -> 267 -> 287 and 3,781 -> 1,067 -> 1,071. The control alone
   delivers 80-100% of the cut.

### Earlier claims this retracts

- "Qwen3-30B: loop preserves accuracy where the control loses it" - an artefact of control
  no-answer stops.
- "Qwen3-Next-80B: attempted and excluded" - it was later run thinking-only (never in instruct
  mode); loop equals control.
- The MoE-vs-dense "architecture sign-flip" framing below is too broad: the effect tracks one
  architecture family (Qwen 35B-A3B), not sparsity in general.

## The control

`--mode anchor_reset --no-mixer --force-passes 2 --lora-rank 24`. Reading
`looped_qwen38.py`: with `anchor_reset`, pass >= 1 takes `x = anchor` (the prelude output), and
the only other consumer of the previous pass is the `CrossPassMixer`, which `--no-mixer`
removes. Pass 0 always runs with the adapter disabled and is never supervised
(`pass_weights` gives it weight 0.0 regardless of settings). So **pass 1 is mathematically
independent of pass 0**, and the control computes `core_with_LoRA(prelude(x))` — a single-pass
LoRA model that happens to burn one wasted core pass. It controls for recurrence *and* extra
depth simultaneously, on identical data for identical steps.

## Headline: the compression is the data; recurrence's value depends on architecture

| | Dense 9B | Sparse A3B (MoE) |
|---|---|---|
| Recipe vs stock (MATH-500 think) | +12.7 pts, 3.6x fewer tokens | +9.3 pts, 5.6x fewer tokens |
| **Loop vs control, thinking accuracy** | **tie, p = 1.0000** (x2 stages) | **tie, p = 1.0000** (x2 benchmarks) |
| Loop vs control, tokens | -25% | -31% to -59% |
| Loop vs control, **net compute** | **-6% (a wash)** | **-10% to -46%** |
| Loop vs control, MMLU-Pro answer-only | **-6.6 pts (p < 0.0001)** | **+7.4 pts (p < 0.0001)** |
| Loop vs control, MATH-500 answer-only | -0.6 (n.s.) | **+5.4 pts (p = 0.005)** |
| Loop vs control, HumanEval+ non-think | -2.4 | **+4.3 pts (p = 0.016)** |

Three findings:

**1. The article's compression reproduces, and it is a data effect.** Both models compress
3.6-5.6x versus stock with accuracy up, and the control reproduces it in every case. Thinking
accuracy is a dead tie between loop and control in all four independent tests across two models.

**2. On dense models recurrence is a wash, or worse.** Its 25% token saving is cancelled by the
+25%-per-token cost of re-running 8 of 32 layers, and it loses 2-7 points on retrieval and
coding.

**3. On the first MoE, recurrence appeared to help — but a second MoE does not replicate it.**
On Qwen3.6-35B-A3B there were three significant wins and zero losses, plus a real net compute
saving; most striking was MMLU-Pro with reasoning forbidden, where the dense model loses 6.6
points and that MoE gains 7.4, both at p < 0.0001.

**A second MoE, Qwen3-30B-A3B, replicates it.** MMLU-Pro answer-only, 500 paired items, lenient:

| | stock | loop | control | loop vs control |
|---|---|---|---|---|
| Qwen3.6-35B-A3B | 50.4% | **58.2%** | 50.8% | **+7.4, p < 0.0001** (49/12) |
| Qwen3-30B-A3B | 52.0% | 51.4% | **42.6%** | **+8.8, p < 0.0001** (61/17) |

(I first recorded this as a *failure* to replicate, on the basis that the 30B loop arm lands on
stock, 51.4 vs 52.0, p = 0.766. That was the wrong comparison: the claim is about recurrence,
which needs the matched control, not stock. Against the control the second MoE gives a slightly
larger effect than the first.)

**What differs between the two MoEs is how the gap arises, and it changes the interpretation:**

- First MoE: the loop arm *gained* 7.8 points over stock; the control held at stock.
- Second MoE: the loop arm *held* at stock; the control *lost* 9.4 points below it (64/17,
  p < 0.0001).

So the better description is not "recurrence adds latent computation" but **"recurrence protects
latent computation that brevity training otherwise destroys."** On the 30B, single-pass LoRA
training on concise traces costs 9.4 points of answer-only accuracy, and adding recurrence
prevents that loss entirely.

### The architecture sign-flip, replicated on four models

| Model | loop - control, MMLU-Pro answer-only | other significant answer-only results |
|---|---|---|
| Qwen3.5-9B **dense** | **-6.6** (p < 0.0001; control preserves stock, loop loses) | — |
| Qwen3.8-27B **dense** | null everywhere (12 tests) | — |
| Qwen3.6-35B-A3B **MoE** | **+7.4** (p < 0.0001) | MATH-500 **+5.4** (p = 0.005) |
| Qwen3-30B-A3B **MoE** | **+8.8** (p < 0.0001) | GSM8K **+8.6** (p < 0.0001) |

Two independently pretrained MoEs agree with each other and oppose the dense models, each at
p < 0.0001, with four significant answer-only wins between them and no losses. On the 30B the
structure is cleaner still: every effect is in the answer-only probe and non-thinking mode is
flat on all four benchmarks. Per-model detail in `RESULTS_30B.md`.

### Seed variance: the direction is robust, the magnitude is not

A second training seed on the A3B (identical data and steps, `--seed 1`, which changes data
order and LoRA init) gives a much weaker effect on the same benchmark:

| MMLU-Pro answer-only (lenient, 500 paired) | loop | control | delta | p |
|---|---|---|---|---|
| A3B **seed 0** | 58.2% | 50.8% | **+7.4** | **< 0.0001** |
| A3B **seed 1** | 56.0% | 53.4% | **+2.6** | 0.066 |
| 30B MoE | 51.4% | 42.6% | **+8.8** | **< 0.0001** |
| 9B dense | 46.0% | 52.6% | **-6.6** | **< 0.0001** |

**All four MoE measurements favour recurrence** (+7.4, +2.6, +8.8, and GSM8K +8.6 on the 30B)
and the dense model goes the other way at p < 0.0001, so the *sign* is consistent across two
models and two seeds. But the effect on one model spans +2.6 to +7.4 depending only on the
training seed, and the seed-1 run does not reach significance.

Worse: on MATH-500 answer-only the same model and benchmark gives a **significant result in both
directions** depending only on the seed:

| A3B, MATH-500 answer-only | loop | control | delta | p |
|---|---|---|---|---|
| seed 0 | 41.0% | 35.6% | **+5.4** | **0.005** (win) |
| seed 1 | 41.7% | 50.7% | **-9.0** | **0.0072** (loss) |

The loop arm is stable across seeds (41.0 -> 41.7); the **control arm swings 15 points**
(35.6 -> 50.7). So that benchmark's "significant effect" was control-arm seed noise in both runs.

**This is the most important methodological finding here.** Single-seed significance in this
setup is unreliable: the controls vary by up to 15 points between training runs, which
manufactures p < 0.01 results in whichever direction the control happens to land. Every
per-model table in these files rests on one seed and should be read with that in mind.

### Measured decode cost replaces the FLOP proxy (which was wrong)

Earlier versions of this file priced looping as "+25-30% compute per token", from layers re-run
(8 of 32, 12 of 40). That is a FLOP count, and small-batch autoregressive decoding is
memory-bandwidth bound: the arithmetic units idle while weights stream from HBM. Measured
throughput, best-of-3 (`tools/decode_bench.py`):

| | batch 1 (latency) | batch 16 (throughput) |
|---|---|---|
| A3B MoE | loop **+122%**, ctrl **+97%** time/token | loop **+34%**, ctrl **+38%** |
| 9B dense | loop **+108%**, ctrl **+90%** | loop **+25%**, ctrl **+24%** |

**Two corrections.**

1. **At batch 1 the real cost is ~2x, not +25%.** Re-running 12 of 40 layers roughly doubles
   decode latency, because the second pass re-streams those layers' weights with no
   amortisation. The FLOP proxy understated it fourfold. The whole retrofit family is therefore
   a poor fit for latency-sensitive single-stream decoding, and only makes sense batched.
2. **At batch 16 loop and control cost the same** (A3B 110.2 vs 107.1 tok/s; 9B 145.6 vs 146.8),
   because the control *also* runs T=2 -- its pass 0 is dead compute by construction, since the
   adapter is disabled on pass 0. So charging looping a penalty against a hypothetical
   single-pass control was wrong: the two trained artifacts cost the same to run. A single-pass
   control would need a code change (LoRA active on pass 0) plus retraining, which was never
   validated.

Corrected efficiency ledger, loop vs the control as actually trained (equal decode cost):

| | tokens vs control | verdict |
|---|---|---|
| A3B GSM8K | **-59%** | genuine ~59% saving |
| A3B MATH-500 | **-31%** | genuine ~31% saving |
| 30B GSM8K / MATH-500 | -3% / -17% | small saving |
| 27B MATH-500 | **+18%** | still worse |

This is also the quantitative form of the speculative-decoding asymmetry: the batch-1 to
batch-16 gap (122% -> 34%) is the bandwidth headroom that MTP/DFlash-style methods harvest by
verifying several tokens per weight-read. Looping spends that same headroom to improve one token.

### Deterministic re-measurement: the effect is not a grading artifact

Everything above was measured by *generating* <=48 tokens and grading the text, which stacks
sampling, truncation and lenient-regex grading on one number (lenient vs strict grading moves
scores by up to 30 points). `tools/mc_logit.py` re-measures the same benchmark with **no
generation at all**: it reads the model's logprob over the option letters as a forced choice.
Fully deterministic, no format compliance needed, no grader.

| MMLU-Pro, logit-scored, n=500 | stock | loop | control | loop - ctrl | p |
|---|---|---|---|---|---|
| 9B **dense** | 50.2% | 50.4% | 53.0% | **-2.6** | 0.066 |
| 27B **dense** | 53.0% | 59.6% | 61.2% | **-1.6** | 0.229 |
| **A3B MoE** | 52.6% | **61.2%** | 53.2% | **+8.0** | **0.00000** |
| **30B MoE** | 47.6% | 40.6% | 31.6% | **+9.0** | **0.00001** |

**The architecture split survives with every noise source removed**, at the same magnitude as the
generation-based numbers (+8.0 vs +7.4; +9.0 vs +8.8). This is now the primary measurement for
this benchmark, and the generation-based figures are retained only for comparison.

#### ...but it does not survive a third training seed

Three independent A3B training runs, same data, same steps, logit-scored:

| seed | loop | control | delta | p |
|---|---|---|---|---|
| 0 | 61.2% | 53.2% | **+8.0** | 0.00000 |
| 1 | 61.4% | 54.2% | **+7.2** | 0.00001 |
| **2** | **55.0%** | **58.0%** | **-3.0** | 0.082 |

**Mean +4.1, sd 6.1.** The spread exceeds the mean; with n = 3 that is ~1.2 standard errors from
zero. Two earlier claims in this file were wrong and are retracted here:

- that the loop arm was "remarkably stable across seeds" (61.2, 61.4) -- seed 2 gives 55.0;
- that the seed instability was "mostly a measurement artifact" of the generation path -- the
  deterministic measurement shows the same instability, so it is **training** variance.

Pooling all four MoE measurements (A3B x3 seeds, 30B x1): **+8.0, +7.2, -3.0, +9.0 -> mean +5.3,
sd 5.5**, against dense -2.6 and -1.6 (mean -2.1).

> The architecture difference appears in the **average across training runs** (MoE +5.3 vs dense
> -2.1), but MoE run-to-run variation is large enough that a single run is nearly as likely to
> give -3 as +9. Looping does not reliably help any individual MoE model; it helps on average,
> sometimes substantially and sometimes not at all.

This is materially weaker than "recurrence helps MoE latent computation, p < 0.0001", which is
what two seeds supported. Anyone extending this work should budget >=3 seeds per arm before
believing any single-run effect, and the per-model tables in the other files should be read as
single draws from a distribution this wide.

#### Best-checkpoint selection, done symmetrically

A practitioner would train several runs and ship the best, which is legitimate. But the
selection has to be applied to **both** arms, and the reported number must not come from the
items used to select. Doing it properly:

| selection rule | loop | control | delta |
|---|---|---|---|
| **held-out** (best per arm chosen on 242 items, reported on the other 258) | 61.2% | 58.9% | **+2.3** (p = 0.41) |
| best-vs-best, all 500 | 61.4% | 58.0% | **+3.4** |
| mean-vs-mean | 59.2% | 55.1% | +4.1 |
| worst-vs-worst | 55.0% | 53.2% | +1.8 |
| **best loop vs worst control** | 61.4% | 53.2% | **+8.2** |

The last row is what the "+8.0, p < 0.0001" headline actually was: seed 0's loop paired with
seed 0's control, which happened to be a high loop run against a low control run. Under every
symmetric rule the effect is **+1.8 to +4.1**, and after honest held-out selection it is **+2.3,
p = 0.41**.

Selecting the max on the same items one then reports also biases the estimate upward by roughly
0.85 sd for n = 3 -- about 5 points here -- so a fresh run would not reproduce the selected
score.

**Two claims, separated:**

1. *Engineering*: best-of-3 looping gives ~+3 points on MoE latent computation over best-of-3
   control, at equal decode cost in batched serving (see the decode measurements above). Real,
   modest, and it costs several training runs to obtain.
2. *Science*: the recipe's seed variance (sd ~6) exceeds the effect, so no single run
   demonstrates it. Settling it needs ~5-8 seeds per arm to pin the mean to about +/-2 points.

Two corrections it forces:

- **The dense harm was partly a grading artifact.** The 9B's -6.6 (p < 0.0001) becomes -2.6
  (p = 0.066). The defensible dense claim is "no benefit, possibly a small cost", not "harms".
- Their published 27B adapter, logit-scored: 59.2% vs our control's 61.2%, 34/44, **p = 0.31**.
  Still indistinguishable, now with no grader in the path -- a third independent route to the
  same conclusion about that checkpoint.

### Qwen3-Next-80B-A3B: attempted and excluded

A third MoE at the sparse extreme (10 of 512 experts = 1.95% active, vs the A3B's 3.1% and the
30B's 6.3%) was trained to completion on both arms. **It is excluded from the comparison**, for a
reason worth recording.

The model is **thinking-only**: its chat template has no `enable_thinking` flag. It was first
abandoned for that reason, then revived on the theory that logit scoring -- which never
generates -- would sidestep the problem by reading option-letter logprobs as a forced choice.
That reasoning was wrong, and the diagnostic shows why:

| 80B, MMLU-Pro logit-scored | score |
|---|---|
| T=1 (= stock: pass 0 runs with the adapter disabled) | **5.0%** |
| loop arm, T=2 | 8.0% |
| control arm, T=2 | 41.4% |

Chance is ~10%. **Stock scores at chance**, because a thinking-only model puts almost no mass on
an answer letter at the first generated position. So the 41.4% vs 8.0% gap measures *which arm
learned to suppress thinking* -- the control did, the loop arm largely did not -- and not latent
computation. Training was healthy for both arms (loss 0.02-1.55, gnorm 0.35-2.0, no NaN), and
the loop arm does emit a clean letter when asked to generate, so this is not divergence.

With no meaningful floor on the benchmark there is nothing to attribute, so reporting
"control beats loop by 33 points on a third MoE" would have been an artifact. The requirement
this exposes: **the answer-only probe needs a base model that can answer without thinking**,
which hybrid models (Qwen3, Qwen3.5/3.6) satisfy and thinking-only releases do not.

### What survives a directional-consistency requirement

| Benchmark | A3B s0 | A3B s1 | 30B | 9B dense | verdict |
|---|---|---|---|---|---|
| **MMLU-Pro answer-only** | **+7.4** | **+2.6** | **+8.8** | **-6.6** | **consistent**: 3 MoE positive, dense negative |
| GSM8K answer-only | +2.8 | pending | **+8.6** | +0.6 | consistently positive on MoE |
| MATH-500 answer-only | **+5.4** | **-9.0** | +2.6 | +0.6 | **inconsistent -- discard** |
| non-thinking (4 benchmarks) | flat | flat | flat | flat | consistently null |
| thinking | null | — | +4.7 / +6.0 | null (one budget artifact) | mostly null |

So the defensible claim is narrow: **on MoE models recurrence improves MMLU-Pro answer-only
accuracy, direction consistent across two models and two seeds, magnitude 2.6 to 8.8 points,
while the dense model moves the opposite way.** Everything else is null or seed-dependent.

### Mechanism: the obvious explanation is ruled out

The natural hypothesis is expert recruitment: in an MoE each pass re-runs the router, so T=2
selects **different experts** on the second pass — extra capacity per token that a dense model
cannot add. A3B activates 8 of 256 experts (3.1%), leaving plenty unrecruited.

`tools/router_probe.py` tests this directly by logging top-k expert indices on every pass for
every MoE layer in the core (24 MATH-500 prompts). The probe asserts that pass 0 is identical
across arms, which it must be — pass 0 is the stock model with the adapter disabled. That check
caught a real bug: every layer of this model is MoE, so the record also holds prelude and coda
calls, and an earlier version sliced the tail of the record and compared core passes against
coda calls. Numbers below are from the corrected version, which passes the check.

| | Loop | Control |
|---|---|---|
| pass-1 experts pass 0 did NOT pick | **11.8%** | **10.3%** |
| effective experts / token / core layer | **8.9** | **8.0** |

"Effective" is what the capacity argument is about: in the loop arm pass 1 reads
`workspace_entry(anchor, pass0_output)`, so pass 0's experts reach the output; in the control
pass 1 reads `anchor`, so pass 0 influences nothing and only its own k=8 count.

Three findings:

1. **MoE routing is stable across passes, not near-random.** Only ~10-12% of the top-8 experts
   change between passes — about one expert in eight, where random selection would change ~97%.
   The second pass refines rather than re-decides.
2. **The loop arm does reroute more than the control** (11.8% vs 10.3%; +14% relative), so
   cross-pass state changes routing beyond what the LoRA deltas alone do. The direction matches
   the capacity hypothesis.
3. **But the magnitude is small: +12% effective expert capacity** (8.9 vs 8.0). That is a thin
   explanation for +7.4 points on MMLU-Pro answer-only (p < 0.0001).

So the probe **constrains** the mechanism rather than confirming it. Capacity moves in the right
direction but looks too small to carry the effect; the likelier story is that the workspace
state carries *computed information* from pass 0 which an MoE exploits better than a dense model
can. This probe cannot separate "more capacity" from "better-informed computation", because it
measures how much routing changes, not whether it changes for the better. The cheap next test is
router confidence (top-1 gate mass or gate entropy) per pass per arm.

Either way, a sparsity ladder is no longer a mechanism test, so `Qwen3-30B-A3B` (10% active) and
`Qwen3-Next-80B-A3B-Thinking` (3.8% active) are worth running as **replications of the
dense/sparse flip**.

## Stage 2 (RLVR) is not the mechanism either

Ported to MLX in `tools/rlvr_mlx.py`; our checkpoints reproduce the published adapter's metadata
exactly (`stage: v3_stage2_rlvr`, `step: 250`). On the 9B loop arm it bought ~1 point and 17%
fewer tokens on GSM8K and nothing on MATH-500. Loop still ties control after RLVR (9/8,
p = 1.0000).

**Corroboration from inside their own reward function.** RLVR awards +0.30 for a rollout that
passes a problem stock greedy T=1 failed — the term that credits the extra passes. Same 420
prompts, same seeds:

| | loop arm | control |
|---|---|---|
| stock T=1 pass rate | 336/420 | 336/420 |
| trajectories saved | 322 | 320 |
| **"depth wins"** | **49** | **49** |

The control has no recurrent state and earns exactly the same 49. The statistic measures
"trained adapter beats stock", not "recurrence beats a single pass" — measured during rollout
generation, independent of the benchmark suite.

## Two measurement errors found and corrected

Both initially produced *false positives for looping*, and are worth flagging for anyone
repeating this.

**1. Token-budget truncation.** At an 8192-token cap, stock 9B scores 59.3% on MATH-500 thinking
and the loop arm appears +8 points ahead of the control (p = 0.023). At 16384, stock scores
**77.3%** and the loop-control gap is exactly zero (9/9, p = 1.0000). A truncated generation is
scored wrong, so a tight budget flatters whichever arm was trained to be brief. 10 of the loop
arm's 18 apparent wins were items where the control merely ran out of budget. Every thinking
number here uses 16k.

**2. Strict `\boxed{}` grading.** The brevity-trained adapters answer with a naked number or
letter. Stock 9B reads 23.4% on MMLU-Pro answer-only under strict grading and **51.8%** under
lenient grading. An earlier reading of that gap as a 32-point win for the retrofit was wrong;
the real gain is ~3.6 points. All answer-only numbers use `tools/regrade_bare.py`, applied
identically to every arm.

## Method notes

- Modes: **thinking** (`enable_thinking=True`, 16384-token cap), **non-thinking** (standard, 2048
  cap), **answer-only** (prompt forbids working, 48-token cap — a latent-computation probe, not
  an operating mode).
- Paired sign tests over identical items; 150 items (thinking), 164-500 (other modes).
- One seed and one checkpoint per arm. The repeated p = 1.0 ties are a strong null but not a
  variance estimate; the value of the MoE/dense contrast is that it replicates across two
  architectures, not that any single run is decisive.
- Both arms of every pair share byte-identical data (md5-verified across machines).

## Status

| Model | Arms | State |
|---|---|---|
| Qwen3.5-9B (dense) | loop, control | complete through all 4 stages incl. RLVR |
| Qwen3.6-35B-A3B (MoE) | loop, control | complete, 3 modes |
| Qwen3.8-27B | loop, control, their published adapter, stock | trained; evaluating |
| Qwen3-30B-A3B (MoE replication) | loop, control | data pipeline running |

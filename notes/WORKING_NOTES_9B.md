# Looped Qwen3.5-9B — authors' recipe, with the control they never ran

> **Historical working notes.** Written while the project was running and kept for the record. Parts are superseded: early results here predate the shared thinking budget, the link ablations, the per-token-gate and revised designs, and all Qwen4 work. The current numbers are in [`RESULTS.md`](../RESULTS.md) and the article in [`article/x_article.md`](../article/x_article.md). File names such as `RESULTS_9B.md` in the text refer to the `WORKING_NOTES_*.md` files in this folder.

Replication of the "Looped Qwen3.8-27B" post's multi-stage recipe on Qwen3.5-9B, with a
matched **no-loop control** at every stage. The control is the same retrofit, same LoRA
budget, same data, same step count, but with no loop state: `--mode anchor_reset --no-mixer
--force-passes 2 --lora-rank 24`. Pass 0 is the stock model in both arms.

### What the control arm is, exactly

Read from `looped_qwen38.py`: the model runs prelude (layers 0-11) once, core (12-19) `T`
times over the same weights with per-pass KV-cache slots, coda (20+) once. Pass 0 always runs
with the core adapter disabled (`_set_core_lora_active(False)`) and `stop_gradient`'d, so it is
literally the stock computation. Passes >= 1 run with the adapter on, and their input depends
on `--mode`:

- `gated_workspace` (the article's design): `x = workspace_entry(anchor, m_prev, ...)` -- a
  learned gate blends the prelude output with the previous pass's output. Recurrence lives here.
- `anchor_reset` (control): `x = anchor`, discarding `m_prev`.

The only other consumer of `m_prev` is the `CrossPassMixer`, which `--no-mixer` removes
(`CoreStep.__call__`: `mixed = self.mixer(x, m_prev, ...) if self._has_mixer else x`). So in the
control, **pass 1 is mathematically independent of pass 0**, and pass 0's output never reaches
the loss (only the final pass is weighted, `--multi-coda-ds` being off).

The control therefore computes `core_with_LoRA(prelude(x))`: it is a **single-pass LoRA
baseline** that burns one wasted core pass. It isolates the training data from *both* recurrence
and extra depth, which is what makes the loop-vs-control contrasts below interpretable.

(A separate `--force-passes 1` arm is impossible here and was abandoned: at T=1 the core adapter
is off and the coda adapter activates only when `T > 1`, so no adapter is active, no gradient
flows, and training is a silent no-op -- `gnorm == 0.000` throughout.)

Both arms ran v2 (concise warm start) -> stage 1A -> stage 1B with the authors' published
flags. Stage 2 (RLVR on shortest passing rollouts) is in progress.

## The complete matrix

Stock at T=1, both retrofits at T=2. Thinking/non-thinking cells show accuracy and mean tokens.
"non-thinking" is `enable_thinking=False` with a 2048-token budget (the standard no-think mode).
"answer-only" is a harsher probe: the prompt forbids showing work and generation is capped at 48
tokens, so it measures what the forward pass computes on its own. Answer-only is graded leniently
for every arm (`tools/regrade_bare.py`).

| Benchmark | Mode | Stock | Loop T=2 | No-loop control |
|---|---|---|---|---|
| GSM8K | thinking | 93.3% @ 3,121t | 95.3% @ **412t** | 96.0% @ 493t |
| MATH-500 | thinking | 59.3% @ 5,103t | 86.7% @ **1,464t** | 78.7% @ 2,016t |
| MATH-500 | non-thinking | 81.0% | 83.5% | 83.5% |
| HumanEval+ | non-thinking | 82.9% | 80.5% | 82.9% |
| LeetCode | non-thinking | 29.3% | 29.3% | 32.0% |
| MMLU-Pro | non-thinking | 74.0% | 73.0% | 73.0% |
| GSM8K | answer-only | 29.6% | 22.6% | 22.0% |
| MATH-500 | answer-only | 29.4% | 20.8% | 20.2% |
| MMLU-Pro | answer-only | 51.8% | 46.0% | **52.6%** |

The control equals or beats the loop arm in **seven of nine** measurements. The loop arm wins
only MATH-500 thinking, and that win is budget-mediated (below). Its three losses to the
control -- MMLU-Pro answer-only (-6.6, p < 0.0001), LeetCode (-2.7), HumanEval+ (-2.4) -- are
small but all in the same direction.

## The budget correction (read this before the 8192-token tables below)

Thinking-mode results at an 8192-token cap are badly confounded: the stock model runs past the
budget and is scored wrong for not finishing, which flatters any arm trained to be brief. Re-run
at 16384 tokens, MATH-500 thinking, 150 paired items:

| | Accuracy | Thinking tokens | Truncated |
|---|---|---|---|
| Stock 9B | 77.3% | 7,292 | 30 |
| Loop T=2 | **90.0%** | **2,008** | 3 |
| No-loop control | **90.0%** | 2,664 | 7 |

Paired sign tests: **loop vs control 9-9, p = 1.0000** (a perfect tie, 135/150 each); loop vs
stock 24-5, p = 0.0005; control vs stock 22-3, p = 0.0002. Loop uses 656 fewer thinking tokens
per item than the control (-24.6%) and is shorter on 82/150 items.

Two conclusions, and one retraction:

1. The recipe is real: +12.7 points over stock and a 3.6x cut in thinking tokens. The control
   reproduces it, so it is the SFT data, not recurrence.
2. Looping's *only* measurable contribution is token efficiency: ~25% fewer thinking tokens than
   the identical non-looped control, at identical accuracy.
3. **Retracted:** the "+8 points for looping, p = 0.023" reported from the 8192-cap run. That
   gap was entirely truncation -- 10 of the loop arm's 18 apparent wins were items where the
   control simply ran out of budget. At 16k the accuracy difference is exactly zero.

Stock still truncated on 30/150 items even at 16k, so its ceiling is marginally higher again;
the two retrofit arms are essentially unaffected (3 and 7).

## Final: the complete four-stage matrix

Both arms run the whole recipe (v2 -> 1A -> 1B -> RLVR). 16k thinking cap, 150 paired items.

| MATH-500 | Accuracy | Thinking tokens | Truncated |
|---|---|---|---|
| Stock | 77.3% | 7,292 | 30 |
| Stage 1B, loop | 90.0% | **2,008** | 3 |
| Stage 1B, control | 90.0% | 2,664 | 7 |
| + RLVR, loop | 89.3% | **2,041** | 4 |
| + RLVR, control | 88.7% | 2,691 | 6 |

GSM8K after RLVR: loop 96.0% @ 342 tok, control 97.3% @ 452 tok.

**Four independent loop-vs-control sign tests, none significant:**

| | loop-only / control-only | p |
|---|---|---|
| Stage 1B, MATH-500 | 9 / 9 | 1.0000 |
| + RLVR, MATH-500 | 9 / 8 | 1.0000 |
| + RLVR, GSM8K | 1 / 3 | 0.6250 |

Recurrence adds no accuracy at either stage on either benchmark. What it does, reliably, is
shorten output: 2,008 vs 2,664 at stage 1B, 2,041 vs 2,691 after RLVR, 342 vs 452 on GSM8K --
about 25% every time. Since T=2 re-runs 8 of 32 layers (+25% compute per token) while the
control is deployable as a single pass, that saving nets out to roughly zero on this dense model.

### Corroboration from inside the authors' own reward function

The RLVR reward includes +0.30 for a rollout that passes a problem stock greedy T=1 failed --
the term that credits the extra passes with doing real work. Rollout statistics, same 420
prompts, identical seeds:

| | loop arm | control |
|---|---|---|
| stock T=1 pass rate | 336/420 | 336/420 |
| trajectories saved | 322 | 320 |
| positive | 169 | 167 |
| mixed groups | 157 | 155 |
| **"depth wins"** | **49** | **49** |

The control has no recurrent state and earns exactly the same 49. The statistic measures
"trained adapter beats stock", not "recurrence beats a single pass". This is independent of the
benchmark suite -- it is measured during rollout generation, inside their own training signal.

## Stage 2 (RLVR) barely moves anything

The authors' stage 2 runs G=6 rollouts per prompt from the looped adapter and trains on the
*shortest passing* trajectory per group (GSPO surrogate + CE + ref drift + KL, 250 steps). It is
the stage most likely to reward recurrence specifically, and the one their published checkpoint
ends on. Ported to MLX in `tools/rlvr_mlx.py`; our run reproduced their metadata exactly
(`stage: v3_stage2_rlvr`, `step: 250`). 9B loop arm, before and after:

| 16k cap | MATH-500 acc / think tok | GSM8K acc / think tok |
|---|---|---|
| Stage 1B | 90.0% / 2,008 | 95.3% / 412 |
| + RLVR | 89.3% / 2,041 | 96.0% / **342** |

A further ~17% compression on GSM8K, nothing on MATH-500, accuracy flat within noise. **The
expensive RL stage is not where the compression comes from** -- the SFT data already did it.

Useful side effect: this largely removes the stage-matching worry when comparing our stage-1B
27B arms against the authors' post-RLVR 27B adapter. RLVR is worth about a point of accuracy and
some brevity on the easier benchmark, so our stage-1B numbers are, if anything, slightly
conservative.

## Headline

Training on the authors' concise 27B-distilled traces reproduces their dramatic thinking-token
compression on the 9B. **It is not caused by looping**: the no-loop control reproduces it too.
Looping's one independent effect is token efficiency on the harder benchmark, which converts
into accuracy only under a binding generation budget.

## Thinking mode

| 150 items, 8192-token cap | Accuracy | Thinking tokens | Hit cap |
|---|---|---|---|
| **GSM8K** stock | 93.3% | 3,403 | 9 |
| GSM8K loop T=2 | 95.3% | **618** | 0 |
| GSM8K control | 96.0% | 681 | 0 |
| **MATH-500** stock | 59.3% | 5,419 | 58 |
| MATH-500 loop T=2 | 86.7% | **1,464** | 8 |
| MATH-500 control | 78.7% | 2,016 | 17 |

GSM8K: loop and control are a dead heat (0.7 points apart on 150 items). Compression is ~82%
for both.

MATH-500: the loop arm beats the control by 12 items, paired sign test **p = 0.023**
(18 loop-only wins vs 6 control-only). But 10 of those 18 wins are items where the control ran
past the 8,192-token budget and was scored wrong for not finishing. Restricted to the 130 items
where **both** arms finished inside the budget: loop 120, control 115, **p = 0.23** — not
significant.

So the honest claim is: looping is ~27% more token-efficient than the identical non-looped
control (1,464 vs 2,016 thinking tokens), and under a fixed budget that efficiency buys
accuracy. Conditioned on both arms finishing, it buys nothing measurable.

## Standard non-thinking mode (2048-token budget)

| | Stock | Loop s1b | Control |
|---|---|---|---|
| MATH-500 (200) | 81.0% | 83.5% | 83.5% |
| HumanEval+ (164) | 82.9% | 80.5% | **82.9%** |
| LeetCode (150) | 29.3% | 29.3% | **32.0%** |
| MMLU-Pro (200) | 74.0% | 73.0% | 73.0% |

Roughly neutral for the recipe as a whole, but both coding benchmarks are small loop-specific
costs: on HumanEval+ the control lands exactly on stock (136/164 for both) while the loop arm
loses 4 items, and on LeetCode the control is 2.7 points above both stock and the loop arm.

This is the mode to quote when asked "does it hurt non-thinking performance?" -- it does not.
The large regressions are confined to the answer-only probe below, which is a deliberately
harsher test of latent computation, not a standard operating mode.

## Answer-only probe — latent computation

The answer-only probe forbids reasoning ("reply with only the final answer") and caps generation at 48
tokens, so it measures what the model computes inside the forward pass. **Graded leniently**
(see `tools/regrade_bare.py`): the brevity-trained adapters answer with a naked number instead
of `\boxed{}`, which the strict grader scores wrong. All arms are graded the same way.

| 500 items, lenient | Stock | Loop s1b | Control |
|---|---|---|---|
| GSM8K | 29.6% | 22.6% | 22.0% |
| MATH-500 | 29.4% | 20.8% | 20.2% |
| MMLU-Pro | 51.8% | 46.0% | **52.6%** |

On the two math benchmarks the recipe **costs** 8-9 points of latent computation and the control
loses the same amount, so that loss is the data, not the loop. This matters for interpretation:
recurrent-depth models are motivated by *adding* latent compute, and this retrofit does the
opposite while making explicit reasoning much shorter.

MMLU-Pro bare is the exception, and the cleanest loop-specific effect in the whole dataset.
Paired sign tests over the same 500 items:

- control vs loop: 47 control-only wins, 14 loop-only, **p < 0.0001**
- stock vs loop: 41 vs 12, **p = 0.0001**
- control vs stock: 27 vs 23, **p = 0.67** (indistinguishable)

The control preserves stock performance exactly; the loop arm loses 6 points. On single-shot
knowledge retrieval the loop machinery actively hurts. The math benchmarks do not show this
because both retrofit arms are already near the floor there (20-22% vs 29% stock).

### What looping itself contributes on the 9B

| | Looping's independent effect (vs the matched control) |
|---|---|
| MATH-500 thinking, token efficiency | **-25% tokens** at a 16k cap, at identical accuracy (p = 1.0) |
| MMLU-Pro answer-only, latent recall | **-6.6 points** (p < 0.0001) |
| LeetCode non-thinking | **-2.7 points** |
| HumanEval+ non-thinking | **-2.4 points** (control sits exactly on stock) |
| Accuracy, everywhere measured | indistinguishable from the control, or worse |

Net: on a dense 9B, a single adapter does make looping *run*, but recurrence buys only brevity.
It never buys accuracy, and it costs a few points on retrieval and coding.

Reading: extra passes help when the task is iterative computation under length pressure, and
hurt when it is single-shot retrieval, where re-running layers over the same representation
appears to distort it.

### A grading correction this surfaced

Strict `\boxed{}` grading badly understated bare-mode scores. The stock 9B on MMLU-Pro bare is
23.4% strict but **51.8% lenient**. An earlier reading of mine treated the 23.4 -> 55.4 jump as
a 32-point win for the retrofit; the real gain is ~3.6 points, and the control matches it
exactly. Every bare-mode number here is lenient.

## Reference: the article's own 27B adapter in this harness

| 100 items, think | Stock 27B | Adapter T=2 | T=3 |
|---|---|---|---|
| MATH-500 | 89% @ 1,320 tok | 89% @ 1,092 | 90% @ 1,013 |
| MMLU-Pro | 77% @ 2,534 tok | 87% @ 1,495 | 84% @ 1,494 |

The published adapter does compress (17-23% on MATH-500, 41% on MMLU-Pro) and gains on
MMLU-Pro. No no-loop control exists for the 27B, which is the gap this replication fills.

## Caveats

- One seed, one checkpoint per arm; 150-500 items per benchmark.
- GSM8K thinking was only measured at the 8192-token cap. Almost nothing truncates there
  (0/150 for both retrofits, 9/150 stock), so it is far less budget-sensitive than MATH-500,
  but it has not been re-run at 16k.
- Stock still truncated on 30/150 MATH-500 items at the 16k cap, so its ceiling is marginally
  higher than 77.3%. Both retrofit arms are near-unaffected (3 and 7).
- Stage 2 (RLVR) completed for the loop arm (`runs/v3_9b_loop/rlvr/ckpt_final`, 250 update
  steps, metadata `stage: v3_stage2_rlvr` matching the published adapter). Control-arm RLVR is
  training; thinking-mode evaluation of both is in progress at the 16k cap.
- The answer-only probe is a non-standard operating mode. It is reported because it isolates
  latent computation, not because anyone would deploy that way.
- Pending: the MoE arms (Qwen3.6-35B-A3B, loop + control, both trained; evaluation running) and
  the 27B three-way comparison (their published adapter vs our recurrent vs our control).

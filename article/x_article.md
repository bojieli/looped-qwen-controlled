# Can a small looped adapter make a model think less? Yes for Qwen 3.5/3.6, no for Qwen4 and others

![The complete reasoning of Qwen3.6 on one GSM8K question: 1,176 tokens for the stock model, 191 with a looped adapter](fig0_one_question.png)

On this GSM8K question, stock Qwen3.6-35B writes 1,176 thinking tokens. The same model with a looped adapter writes 191. Both answers are correct.

## TL;DR

We tested small looped adapters on eight open models, in more than 60 training runs, each paired with a no-loop control trained on the same data.

- **On Qwen3.5 and Qwen3.6, a looped adapter cuts thinking tokens by 80–90%.** Most of that comes from the SFT data, but the loop adds a real saving of its own.
- **On Qwen4, a looped adapter does not cut thinking.** Three looped designs did no better than the no-loop control.
- **The score gains published for a looped Qwen4 did not reproduce.** LiveCodeBench, reported to rise from 48.3% to 66.7%, came out at 61.1% stock and 60.0% looped. A reported AIME 2024 jump from 40% to 60% comes from a 4,096-token limit.
- **On five other models, a looped adapter gives no reliable saving.**
- **A looped adapter never made any model more accurate.**

## A looped adapter runs the model's middle layers twice

![A looped model sends each token through its middle layers twice; a gate sets how much of the first pass the second pass sees](fig1_looped_model.png)

A looped transformer runs a block of middle layers more than once per token with shared weights. The idea is to move some reasoning into depth, so less of it has to be written out as thinking tokens.

A looped adapter retrofits this onto a pretrained model. The base weights stay frozen. LoRA adapters and a learned gate, which controls how much of the first pass's output the second pass sees, are trained with SFT for a few hundred to a couple of thousand steps on a few thousand concise reasoning traces. The design tested here is by Jason Titus ([@jasontitus](https://x.com/jasontitus)), who published the code ([loopedqwen](https://github.com/jasontitus/loopedqwen), [loopedqwen-next](https://github.com/jasontitus/loopedqwen-next)) and adapters for Qwen3.8-27B and Qwen4, with reports of much shorter reasoning and, on Qwen4, higher benchmark scores. Our training code is built on his, and this study would not exist without his open release.

## Most of the saving comes from the SFT data, not the loop

The looped adapter differs from the stock model in two ways: it has a loop, and it was fine-tuned on concise traces. The published results do not separate the two. So every looped adapter we trained has a no-loop control: same base model, same data, same steps, same seed, LoRA only.

![How each pair of adapters was made and tested: the same 7,320 training examples, the same 1,800 steps of supervised fine-tuning with the model frozen, and the same benchmarks under the same thinking budget](fig9_method.png)

For Qwen3.5 and Qwen3.6, both arms see the same 7,320 examples for 1,800 steps. Most are reasoning traces from two public Qwen3.8-27B distillation sets ([Qwen3.8-27B-Distillation-40K](https://huggingface.co/datasets/meromorphic/Qwen3.8-27B-Distillation-40K) and [Qwen3.8-27B-multi-turn-agent-sft](https://huggingface.co/datasets/ukisai/Qwen3.8-27B-multi-turn-agent-sft)), the sources used in the original recipe. The rest are program-tracing exercises and problems from the GSM8K, MATH and LeetCode training splits that the base model answered correctly without thinking. Evaluation is on 150 problems each from GSM8K, MATH-500 and MMLU-Pro, with the same thinking budget for every arm.

Here is the opening question again with the control added.

![The same question with the no-loop control added: SFT alone brings 1,176 tokens down to 307, and the loop brings it to 191](fig2_three_versions.png)

The control needs 307 tokens. SFT alone takes 1,176 down to 307; the loop takes 307 down to 191. The control enumerates every meal for weekdays and weekends and then verifies the total. The looped model counts four glasses a day, subtracts the weekend dinners, and stops.

![Each dot is one problem; dots below the dashed line are problems where the looped adapter thought less than the no-loop control](fig3_per_problem.png)

Per problem, on one seed, the looped adapter thinks less than the control on 118 of 150 GSM8K problems, 115 of 150 MATH-500 problems and 93 of 150 MMLU-Pro questions.

![Median thinking tokens for the stock model, the no-loop control and the looped adapter](fig4_typical.png)

At the median, SFT alone removes about 80% of the thinking tokens on all three benchmarks. The loop removes a further 42% on GSM8K, 40% on MATH-500 and 23% on MMLU-Pro. Any comparison of a looped adapter against the stock model alone is mostly measuring the SFT data.

## On Qwen3.5 and Qwen3.6 the loop's saving repeats on every seed, and closing the gate removes it

We trained five seeds on Qwen3.6 and two on Qwen3.5, the previous checkpoint of the same architecture.

![Mean thinking tokens and accuracy, averaged over five seeds on Qwen3.6 and two on Qwen3.5](fig2_qwen36_loop.png)

On Qwen3.6, the looped adapter used fewer mean thinking tokens than its control in all 15 seed-by-benchmark comparisons. The size of the saving varies widely by seed, from 10% to 72%. On Qwen3.5 it is 40–78% on both seeds.

The cost: on Qwen3.6 the looped adapter is about 1.5 to 2 points less accurate than the control on GSM8K and MATH-500 and tied on MMLU-Pro; Qwen3.5 shows no deficit. The second pass also costs about a third more time per token in batched serving. The token saving is larger, so the looped adapter is still a net win on these two models.

**Closing the gate between the two passes brings the long reasoning back.**

![With the gate closed, the looped adapter thinks almost as long as the stock model](fig3_link_cut.png)

As an ablation, we zeroed the gate of a trained looped adapter at inference, so the second pass sees nothing from the first. Mean thinking on GSM8K went from 253 tokens back to 2,145, against 2,822 for the stock model. It was longer on 150 of 150 problems, on three seeds, with accuracy unchanged.

Replacing the first pass's output with a constant vector has the same effect as zeroing it. So the saving depends on the token-level content of the first pass, not on a fixed bias.

The trained gate is only about 1% open. That small signal from the first pass is enough to change when Qwen3.6 stops thinking.

## Across eight models, the loop cuts thinking reliably on only two

![For each of eight models, the change in thinking from adding the loop, one dot per seed and benchmark; only Qwen3.6-35B and Qwen3.5-35B sit clearly on the side where the loop helps](fig8_eight_models.png)

We ran the same looped-versus-control comparison on eight models. The figure shows every result, one dot per seed and benchmark. All 21 dots for the two 35B models are on the side where the loop thinks less. No other model looks like that.

- **Qwen3-30B** (three seeds): −12% to +9%. On GSM8K the looped adapter was shorter on half the problems and longer on the other half.
- **Qwen3-Next-80B** (one seed): 0% and +7%.
- **gpt-oss-20b** (one seed), the only non-Qwen model: +13% and +27%.
- **Qwen3.8-27B** (three seeds): −32% to +18%, with the sign changing between seeds.
- **Qwen3.5-9B** (three seeds): −20% to −50% on MATH-500 on every seed, but on GSM8K the looped adapter was longer on more than half the problems on every seed.
- **Qwen4-35B** (three designs, two seeds each): no difference; details below.

The 80B, 27B and 9B runs were evaluated before we applied the thinking budget to every arm, so they are weaker evidence.

We do not know what sets the two 35B models apart. They share an architecture, and both think at great length before any training. But Qwen3-30B also thinks at length, and the loop did nothing for it.

## On Qwen4, three looped designs do no better than the no-loop control

![Median thinking tokens for stock Qwen3.6 and stock Qwen4](fig5_stock_medians.png)

Stock Qwen4-35B already uses 25 to 37 times fewer thinking tokens than stock Qwen3.6-35B at the median, with accuracy 2 to 3 points lower. It still writes thousands of tokens on AIME and LiveCodeBench.

The Qwen3.x training traces are longer than Qwen4's own reasoning, so training on them made Qwen4 think more. We rebuilt the data: we sampled Qwen4 many times on problems from public training sets, verified every answer, and kept only correct traces much shorter than its usual reasoning. That gave 2,185 traces, a median 65% shorter, with no overlap with any test set.

We trained four arms on that data, two seeds each: the no-loop control and three looped designs that differ in the gate between passes.

![The three looped designs tried on Qwen4: one gate for the whole model, the same gate made easier to open, and a separate gate for every token](fig10_three_designs.png)

- **The original design has one scalar gate for the whole model.** This is the design that works on Qwen3.5 and Qwen3.6.
- **The revised design, also by Jason Titus, makes that gate easier to open.** The first pass's signal is RMS-matched and the gate gets a 12× learning rate.
- **The third design has a per-token gate,** computed from each token's hidden state, as Z.ai describes for [GLM-5.4](https://z.ai/blog/glm-5.4).

![Mean thinking tokens and accuracy on Qwen4 for the stock model, the no-loop control and three looped designs](fig4_qwen4.png)

No looped design separates from the control. The original design is 25% shorter on MATH-500 on one seed and no different on the other. No accuracy difference is consistent. On AIME 2024 all three looped designs lose slightly more problems than they win against the control on both seeds, within noise.

The gates stayed nearly shut after training, between 0.01% and 2% open, and unlike on Qwen3.6 that small signal changed nothing.

SFT itself did change Qwen4, but only to reproduce something it already has. Every trained arm thinks less than stock and solves fewer LiveCodeBench problems, which is the same trade as Qwen4's built-in low reasoning effort. About 80% of our concise traces came from low-effort samples.

## Two reported score gains on Qwen4 come from noise and a token limit, not the loop

The three designs above are our own training runs. To rule out a difference in training, we also evaluated the Qwen4 adapter published by Jason Titus, exactly as released.

**The reported LiveCodeBench gain, from 48.3% to 66.7%, did not appear in three reruns.**

![Published scores for the Qwen4 looped adapter next to our three reruns of the same adapter and the stock model](fig6_recheck.png)

We ran the published adapter three times with its author's own serving code, harness and settings. On LiveCodeBench v6 (60 problems), stock averaged 61.1% and looped 60.0%. On AIME 2024 it was 91.1% against 90.0%, and on AIME 2025 88.9% against 91.1%.

Paired wins and losses for the looped adapter against stock were 14 to 16 on LiveCodeBench, 2 to 3 on AIME 2024 and 3 to 1 on AIME 2025. A rerun with the same thinking budget on both arms gave the same picture. Two runs of the same stock model disagree on 6 to 12 of the 60 LiveCodeBench problems.

**The reported AIME 2024 gain, from 40% to 60%, is explained by a 4,096-token limit.**

![The same three AIME 2024 runs scored two ways: with room to finish, and counting only answers finished within 4,096 tokens](fig7_token_limit.png)

A result that keeps circulating says a looped Qwen4 lifts AIME 2024 from 40% to 60%. Those runs use a 4,096-token output limit.

In our runs, 12 or 13 of the 30 problems need more than 4,096 tokens, for stock and looped alike, and a truncated answer is graded wrong. Rescoring our three full-length runs to count only answers that were correct and finished within 4,096 tokens gives 53% stock and 57% looped, a gap of one problem. Stock alone ranges from 14 to 17 solved across runs. With that limit and a single run, 40% against 60% is within noise. With room to finish, the two score 91% and 90%.

The looped model does not reach its answers in fewer tokens: mean tokens per problem were 6,100 to 8,900 looped against 6,700 to 8,500 stock. On AIME 2025 the same rescoring gives 46% stock and 47% looped. At three passes, the setting these reports use, throughput was about 1.8 times lower.

These are rescored full-length runs, not reruns with the limit enforced.

## Two of our own early results were wrong until every arm had the same thinking budget

Without a thinking budget, fine-tuned models sometimes emit end-of-turn inside the thinking block and give no answer, which is graded wrong. That produced one false finding that the loop loses 15 points of accuracy, and another that it preserves accuracy. Both vanished once every arm had the same budget and was forced to close its thinking and answer.

## What this means: thinking length is mostly a trained habit

**How long a model thinks is mostly set by training.** The largest changes we measured had nothing to do with looping: an 80% drop from SFT on shorter traces, and a 25 to 37 times drop between Qwen3.6 and Qwen4.

**A small looped adapter can shorten thinking further, but only on some models.** On Qwen3.5 and Qwen3.6 the effect is real, repeatable and removed by the gate ablation. On the other six models, Qwen4 among them, it is missing or unreliable.

**A small looped adapter never made a model more accurate.** That does not mean looping cannot. [Z.ai reports](https://z.ai/blog/glm-5.4) that GLM-5.4, which loops, is more accurate and writes 10–14% less than an iso-parameter non-looped model. But Z.ai continued training the whole model with about 10% of its original training compute. Our adapters train for at most a couple of thousand steps and their gates barely open. The two results are consistent: a second pass may be worth having, but only if the model is trained enough to use it.

## Questions we cannot answer yet

- How does a gate that is 1% open decide when Qwen3.6 stops thinking?
- Why does the same recipe leave the gate useless on Qwen4?
- If labs can now train thinking length directly, as Qwen4 suggests, what is left for adapters to save?

## Code, data and references

- Our code, training data and per-problem outputs for every run: https://github.com/bojieli/looped-qwen-controlled
- Our adapter checkpoints: https://huggingface.co/boj-pine/looped-qwen-controlled-adapters
- Jason Titus ([@jasontitus](https://x.com/jasontitus)), the looped adapter design, code and published adapters: https://github.com/jasontitus/loopedqwen and https://github.com/jasontitus/loopedqwen-next
- Z.ai, GLM-5.4 announcement: https://z.ai/blog/glm-5.4
- Training data sources: [Qwen3.8-27B-Distillation-40K](https://huggingface.co/datasets/meromorphic/Qwen3.8-27B-Distillation-40K), [Qwen3.8-27B-multi-turn-agent-sft](https://huggingface.co/datasets/ukisai/Qwen3.8-27B-multi-turn-agent-sft), and the GSM8K, MATH and LeetCode training splits
- Benchmarks: GSM8K, MATH-500, MMLU-Pro, AIME 2024 and 2025, LiveCodeBench v6

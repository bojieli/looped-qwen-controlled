# Can a small looped adapter make Qwen think less? Yes for Qwen3.5 and Qwen3.6, no for Qwen4.

*A controlled test of looped adapters across two Qwen generations: 60+ training runs, a matched no-loop control for every one.*

![Same question, two models](fig0_same_question.png)

Ask Qwen3.6-35B a grade-school arithmetic question and it thinks for 1,724 tokens before answering. It restates the problem, solves it, solves it again another way, lists "potential pitfalls", re-reads the question and drafts its answer. Ask Qwen4-35B the same question and it thinks for 53 tokens. Both get it right.

Thinking tokens are latency and money, so there is real interest in any trick that makes a model reason less without getting worse. One such trick has been getting attention: bolt a small "looped" adapter onto an existing model. We tested it properly. The short version:

- **Qwen3.5 and Qwen3.6 (35B): yes.** A looped adapter cuts thinking tokens by 80–90% against the stock model, and by a further third to two-thirds beyond what plain fine-tuning on the same data achieves. We can switch the effect off by cutting one connection, so it is the loop doing it.
- **Qwen4 (35B): no.** Three different looped designs, two seeds each, are indistinguishable from plain fine-tuning. Plain fine-tuning itself only reproduces the low-effort setting Qwen4 already ships with.
- **Accuracy: never.** In no model did a looped adapter make answers more accurate than the matched fine-tune.

## What a looped model is

![A looped model runs its middle layers twice](fig1_looped_model.png)

A normal language model pushes each token through its stack of layers once. A looped model runs a block of middle layers more than once per token, reusing the same weights. The hope is that the extra pass lets the model do some reasoning silently, inside the network, so it has to write less of it out as thinking tokens.

You can train a model this way from scratch, or you can retrofit an existing one. The retrofit is the cheap version: freeze the model, add a small trainable adapter (low-rank weight updates, a small fraction of the model's size), add a gate that controls how much of the first pass the second pass can see, and fine-tune for a few hundred steps on a few thousand reasoning examples. Public "Looped Qwen" adapters built this way report much shorter reasoning and, on Qwen4, higher benchmark scores.

## The test: same training, with and without the loop

Those adapters are trained on examples of concise reasoning. So when a looped model reasons less, there are two possible causes: the loop, or simply having been fine-tuned on short reasoning. The published results did not separate them.

We did, with one rule: every looped run gets a twin. The twin uses the same base model, same data, same training steps and same random seed, but no loop. We call it "fine-tune only". Then we compare three things on the same problems: the stock model, the fine-tune-only twin and the looped adapter.

All arms are evaluated with the same thinking budget, and comparisons are paired problem by problem. We repeated training across seeds because, as it turns out, a single run can show almost anything.

## Result 1: on Qwen3.5 and Qwen3.6, the loop really does cut thinking

![Qwen3.5 and Qwen3.6 results](fig2_qwen36_loop.png)

Two things stand out.

**Fine-tuning alone does most of the work.** On Qwen3.6-35B, plain fine-tuning takes GSM8K reasoning from 2,822 tokens to 747, MATH-500 from 6,243 to 1,918 and MMLU-Pro from 6,051 to 1,697. That is a 65–76% cut with no loop anywhere. Anyone crediting a looped adapter for shorter reasoning without this comparison is mostly measuring the training data.

**The loop then adds a real second cut.** On top of the fine-tune, the looped adapter goes to 268, 1,286 and 1,134 tokens. Across five training seeds and three benchmarks, the looped adapter used fewer thinking tokens than its twin in all 15 comparisons. The size varies a lot by seed: 50–72% on GSM8K, 10–47% on MATH-500, 13–45% on MMLU-Pro.

Qwen3.5-35B, the previous checkpoint of the same architecture, shows the same thing on both seeds we ran: 40–60% fewer tokens than the twin on GSM8K, 56–60% on MATH-500, 71–78% on MMLU-Pro.

It is not free. On Qwen3.6, pooled over the two math benchmarks, the looped adapter wins 34 problems the twin misses and loses 56 the twin gets, a deficit of about 1.5–2 points. MMLU-Pro is a tie. Qwen3.5 shows no deficit. Running the middle layers twice also costs time: in batched serving we measured about a third more time per token. The token savings are larger than that, so it is still a net win on these two models, but smaller than the raw token counts suggest.

## Result 2: we can switch the effect off

![Cutting the link](fig3_link_cut.png)

To check that the loop itself is responsible, we took a trained looped adapter and forced its gate to zero at test time, so the second pass could no longer see the first. Nothing else changed.

Reasoning length jumped from 253 tokens back to 2,145, close to the stock model's 2,822. It got longer on 150 of 150 problems, on both seeds we tested. Accuracy did not move.

So on Qwen3.6 the looped adapter's brevity runs through the connection between passes. The odd part is how little flows through it: the trained gate is only about 1% open. A trickle of information from the first pass is enough to tell the model it can stop thinking sooner.

## Result 3: on Qwen4, nothing

Qwen4 changed the starting point. On the same 450 problems, stock Qwen4-35B uses 6–18× fewer thinking tokens than stock Qwen3.6-35B, at accuracy within 2–3 points. On a typical problem the gap is 25–37×.

![Stock Qwen3.6 vs stock Qwen4](fig5_stock_medians.png)

Our first attempt at Qwen4 failed for an instructive reason: the training examples were longer than Qwen4's own reasoning, so every trained arm thought *more* than stock. We rebuilt the data. We had Qwen4 solve problems from public training sets and pre-2024 contests many times, checked each answer (exact match for math, running the tests for code), and kept only verified solutions that were much shorter than its usual reasoning: 2,185 traces, a median 65% shorter, with no overlap with any test set.

Then we trained four arms on that data, two seeds each: fine-tune only, the original looped recipe, the author's newer "open channel" recipe, and a third design with a per-token gate modelled on a recently announced looped production model.

![Qwen4 results](fig4_qwen4.png)

No looped design separates from fine-tune only. The original recipe is 25% shorter on MATH-500 on one seed and no different on the other. The open channel is never shorter. The per-token gate is within ±12% everywhere. No accuracy difference is significant, and on AIME 2024 all three looped designs lose slightly more problems than they win against the twin, on both seeds.

The gates explain why. On Qwen4 they stayed shut: 0.2% open for the original recipe, 1.9% for the open channel, and under 0.05% for the per-token gate's first pass. The second pass was barely being used.

Fine-tuning itself did something, but not something new. Every trained arm thinks 22–45% less than stock Qwen4 on MATH-500 and 7–17% less on LiveCodeBench, and loses about 10 of 180 LiveCodeBench problems in exchange. Stock Qwen4 switched to its built-in low-effort setting does the same: 39% and 14% shorter, with the same accuracy cost. About 80% of our concise training traces had come from low-effort attempts, so we had mostly taught the model a setting it already has.

## Published Qwen4 gains we could not reproduce

The released looped adapter for Qwen4 reports LiveCodeBench rising from 48.3% to 66.7%, with gains on AIME as well. We reran it three times using the author's own serving code, test harness, prompts and settings.

![Published results against three reruns](fig6_recheck.png)

Stock Qwen4 averaged 61.1% on LiveCodeBench and the looped adapter 60.0%. On AIME 2024 it was 91.1% against 90.0%, and on AIME 2025 88.9% against 91.1%. Paired wins and losses were 14 to 16, 2 to 3 and 3 to 1. A rerun with a thinking budget gave the same picture.

The likely explanation is noise. Run the same stock model twice and 6–12 of the 60 LiveCodeBench results flip. A single run on 60 problems cannot distinguish 48% from 67%. We sent these results to the author and have not heard back; we will update this if we do.

## It is not just Qwen4

The loop also added nothing over fine-tune only on Qwen3-30B (three seeds), Qwen3-Next-80B and gpt-oss-20b (one seed each), and it flipped sign between seeds on the dense Qwen3.8-27B. The dense Qwen3.5-9B showed a saving on one benchmark and not another. The effect belongs to one architecture family, not to looping in general.

## What we got wrong along the way

Two of our own early findings were artifacts. Without a thinking budget, fine-tuned models sometimes stopped in the middle of their reasoning and never answered, which is graded as wrong. That produced a false "the loop loses 15 points" on one model and a false "the loop preserves accuracy" on another. With the same budget applied to every arm, both vanished. We also first reported that the newer recipe "behaves like stock" on Qwen3.6; against a properly budgeted baseline it reasons 25–58% shorter.

One limit on the positive result: the Qwen3.5 and Qwen3.6 numbers use the final training checkpoint for every arm. The Qwen4 numbers use the checkpoint with the lowest held-out loss for every arm.

## What this means

**How long a model thinks is mostly a trained habit.** The biggest changes we measured had nothing to do with looping: 6–18× between two model generations, and 65–76% from fine-tuning one model on shorter examples.

**A cheap looped adapter can add to that, on some models.** On Qwen3.5 and Qwen3.6 it is real, repeatable and causal. On Qwen4 and five other models it is absent or inconsistent.

**A cheap looped adapter did not make any model more accurate.** This does not say looping cannot. Z.ai reports that GLM-5.4, a looped model, gains accuracy and writes 10–14% less than a same-size non-looped model. But they retrained the entire model with about 10% of its original training compute. Our adapters train for a few hundred steps, and their gates barely open. The two results fit together: the second pass may be worth something, but only if the model is trained enough to use it.

## Open questions

- Why does a 1%-open gate control when Qwen3.6 stops thinking, and why does the same recipe leave the gate useless on Qwen4?
- Is Qwen3.6's long reasoning a habit that is unusually easy to interrupt, so that almost any extra signal shortens it?
- If labs can now train reasoning length directly, as Qwen4 suggests, is there anything left for add-on tricks to save?

The code, training data and per-problem outputs for every run are at https://github.com/bojieli/looped-qwen-controlled, and the adapter checkpoints are at https://huggingface.co/boj-pine/looped-qwen-controlled-adapters, so these can be argued from data.

---

*Setup: 150 problems per benchmark for GSM8K, MATH-500 and MMLU-Pro; 60 for LiveCodeBench v6; 30 each for AIME 2024 and 2025, with three repeats. Greedy decoding for the Qwen3.x runs. Qwen3.x models run at 8-bit, Qwen4 at FP8. Significance by paired sign tests.*

# Can a small looped adapter make Qwen think less? Yes for Qwen3.5 and Qwen3.6, no for Qwen4.

![The same question, answered by two models](fig0_same_question.png)

Ask the open model Qwen3.6 a grade-school arithmetic question, and before answering it writes 1,724 tokens of reasoning to itself. It restates the problem, solves it, solves it again a second way, lists possible pitfalls, re-reads the question, and drafts its answer. Ask its successor, Qwen4, the same question and it writes 53 tokens. Both answer correctly.

That hidden reasoning is called thinking, and it is not free. Every thinking token takes time and costs money, and the user waits through all of it. So a trick that makes a model think less without making it worse is valuable.

One such trick has drawn attention recently: add a small "looped" adapter to an existing model. We tested it across two generations of Qwen, with more than 60 training runs. Here is what we found.

- **On Qwen3.5 and Qwen3.6, it works.** The looped adapter cuts thinking by 80–90% compared with the original model. It also beats, by a wide margin, the same training done without a loop.
- **On Qwen4, it does not work.** Three different looped designs did no better than the same training without a loop.
- **It never made any model more accurate.**

## What a looped adapter is

![A looped model runs its middle layers twice](fig1_looped_model.png)

A language model is a tall stack of layers. To produce each new token, the text so far passes through the stack once, bottom to top.

A looped model sends the text through its middle layers twice before moving on. Nothing is added to the stack; the same layers are simply used again. The hope is that the second pass lets the model do some of its reasoning silently, inside the network, so it needs to write less of it out.

A looped adapter is the cheap way to get there. You keep an existing model exactly as it is and train a small add-on, a tiny fraction of the model's size, for a few hundred steps on a few thousand examples of short, correct reasoning. The add-on includes a gate: a dial that sets how much of the first pass the second pass is allowed to see.

Adapters of this kind have been published for Qwen, with reports of much shorter reasoning and, on Qwen4, higher test scores.

## The missing comparison

Those adapters are trained on examples of short reasoning. So when the looped model reasons less, there are two possible causes. It could be the loop. Or it could be the examples: train any model on short reasoning and it may learn to reason briefly, loop or no loop.

The published results did not separate the two. So we set one rule. Every time we trained a looped adapter, we also trained a second adapter on the same model, with the same examples, for the same number of steps, but with the loop removed.

We then put three versions of each model through the same test problems: the original model, the one trained without a loop, and the looped one. Every version had the same cap on how long it could think. We repeated each training several times from different random starting points, because a single run turned out to prove very little.

The tests are standard public ones: grade-school word problems, competition math, a mixed-subject multiple-choice exam, harder contest math, and coding problems.

## Qwen3.5 and Qwen3.6: the loop really helps

![Results on Qwen3.5 and Qwen3.6](fig2_qwen36_loop.png)

Start with the grey and blue bars. Training without any loop already removes most of the thinking. On Qwen3.6, reasoning on grade-school math falls from 2,822 tokens to 747. On competition math it falls from 6,243 to 1,918, and on the mixed-subject exam from 6,051 to 1,697. That is a cut of 65–76% with no loop involved.

This is the first lesson. Most of the shorter reasoning comes from the training examples. Anyone who credits the loop without making this comparison is mostly measuring the examples.

Now the orange bars. The looped adapter goes further: 268, 1,286 and 1,134 tokens on the same three tests. We trained it five separate times on Qwen3.6 and tested each on three sets of problems. In all 15 cases the looped adapter thought less than its no-loop counterpart. The size of the extra saving varied a lot from one training run to the next, from 10% to 72%.

Qwen3.5, the previous release of the same model design, behaved the same way in both of our training runs. The looped adapter thought 40–78% less than the no-loop version.

There is a price. On Qwen3.6 the looped adapter answered slightly fewer math problems correctly, by about 1.5 to 2 percentage points. On the mixed-subject exam the two tied, and Qwen3.5 showed no loss. Using the middle layers twice also makes each token slower to produce, by about a third when many requests are served together. The saving in tokens is larger than that, so the looped adapter still comes out ahead on these two models.

## We can switch the effect off

![Cutting the connection between the two passes](fig3_link_cut.png)

To be sure the loop itself was responsible, we ran one more test. We took a trained looped adapter and turned its gate all the way down, so the second pass could no longer see anything from the first. Nothing else changed.

The long reasoning came straight back. Thinking on grade-school math went from 253 tokens to 2,145, close to the original model's 2,822. It grew on every one of the 150 problems, and the same happened with a second, separately trained adapter. Accuracy stayed the same.

So on Qwen3.6 the saving really does flow through the connection between the two passes. What surprised us is how little flows. After training, the gate is only about 1% open. A trickle of information from the first pass is enough to tell the model it can stop thinking sooner.

## Qwen4: the loop adds nothing

Qwen4 starts from a very different place.

![Qwen4 thinks far less than Qwen3.6 before any training](fig5_stock_medians.png)

With no training from us at all, Qwen4 thinks 25 to 37 times less than Qwen3.6 on a typical problem, and it used fewer thinking tokens on 446 of the 450 problems we compared. Its accuracy was 2 to 3 points lower. Qwen4 still thinks hard when a problem demands it, writing thousands of tokens on contest math and coding.

This made our first attempt on Qwen4 fail in an instructive way. The short reasoning examples we had prepared were longer than what Qwen4 writes on its own, so training on them made it think more, not less.

We built new examples. We had Qwen4 solve problems from public practice sets many times over, checked every answer, and kept only correct solutions that were much shorter than its usual reasoning. That gave us 2,185 examples, typically 65% shorter, none of them overlapping with any test.

We then trained four versions, twice each: one without a loop, and three with different looped designs. The first was the original design. The second was a revised design from the same author. The third copied a gate used in a commercial looped model.

![Results on Qwen4](fig4_qwen4.png)

None of the three looped designs stands apart from the version trained without a loop. One design thought 25% less on competition math in one training run, and then showed no difference in the second. No difference in accuracy held up either. On one contest math test, all three looped designs did slightly worse than the no-loop version in both runs, though by an amount that chance alone could produce.

The gates explain why. On Qwen4 they stayed almost completely shut after training, between 0.01% and 2% open. The second pass was barely used.

The training did change Qwen4, but only in a way Qwen4 can already do by itself. Every trained version thought less than the original model and solved somewhat fewer coding problems as a result. Qwen4 comes with a built-in low-effort setting that makes the same trade. Most of our short examples had come from that setting, so in effect we taught the model a switch it already has.

## Published gains we could not reproduce

![Published Qwen4 scores against our three reruns](fig6_recheck.png)

The looped adapter published for Qwen4 reports that it raises the score on a coding test from 48.3% to 66.7%, with gains on contest math as well. We downloaded that adapter and ran it three times, using its author's own code and settings.

On the coding test, the original Qwen4 averaged 61.1% and the looped adapter 60.0%. On the two contest math tests the results were 91.1% against 90.0%, and 88.9% against 91.1%. We found no gain.

The likely reason is chance. Run the very same unmodified model twice on these 60 coding problems, and between 6 and 12 of the results flip. One run on 60 problems cannot tell 48% from 67%. We sent our results to the author and have not yet had a reply. We will update this article if we do.

## Why some people see 40% jump to 60%

![The same runs scored with and without a 4,096-token limit](fig7_token_limit.png)

A result that keeps circulating says a looped Qwen4 lifts a contest math score from 40% to 60%. Those numbers come from tests that stop the model after 4,096 tokens.

That limit changes what the test measures. Qwen4 often needs more room than that on contest math: in our runs, 12 or 13 of the 30 problems took more than 4,096 tokens, for the original model and the looped one alike. Any answer cut off at the limit counts as wrong. So a model that scores 91% with room to finish scores about half that when it is cut short.

We recounted our own three runs, crediting only answers that were correct and finished within 4,096 tokens. The original model scored 53% and the looped adapter 57%, a gap of one problem. The original model alone moved between 14 and 17 solved from run to run. With a tight limit and a single run, a swing from 40% to 60% is what chance looks like. Given room to finish, the two models score 91% and 90%.

## Other models

We ran the same comparison on five more open models. The looped adapter added nothing on three of them, gave opposite results in different training runs on a fourth, and helped on one test but not another on the fifth. The benefit appears to belong to one model family, not to looping in general.

## Our own mistakes

Two of our early results were wrong. At first we did not cap thinking, and some trained models stopped partway through their reasoning without ever giving an answer. That counted as a wrong answer and distorted the scores. It produced one false finding that the loop badly hurts accuracy, and another that it protects accuracy. Both vanished once every model had the same cap.

## What this means

**How long a model thinks is mostly a habit it learned in training.** The largest changes we measured had nothing to do with looping: a 25 to 37 times drop between two generations of Qwen, and a 65–76% drop from training one model on shorter examples.

**A small looped adapter can add to that on some models.** On Qwen3.5 and Qwen3.6 the effect is real and repeatable, and we can switch it off. On Qwen4 and five other models it is missing or unreliable.

**A small looped adapter never made a model more accurate.** That does not mean looping cannot. Z.ai says its new model GLM-5.4, which loops, is more accurate and writes 10–14% less than an equal-sized model that does not. But Z.ai retrained the whole model, spending about a tenth of the original training effort. Our adapters train for a few hundred steps and their gates barely open. The two results fit together: a second pass may be worth having, but only if the model is trained enough to use it.

## Questions we cannot answer yet

- How does a gate that is 1% open decide when Qwen3.6 stops thinking?
- Why does the same method leave the gate useless on Qwen4?
- If model makers can now train thinking length directly, as Qwen4 suggests, what is left for add-ons to save?

All of our code, training examples and every model answer are public at https://github.com/bojieli/looped-qwen-controlled. The trained adapters are at https://huggingface.co/boj-pine/looped-qwen-controlled-adapters. We would like to be checked.

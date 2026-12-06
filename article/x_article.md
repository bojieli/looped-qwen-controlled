# Can a small looped adapter make Qwen think less? Yes for Qwen3.5 and Qwen3.6, no for Qwen4.

![The complete reasoning of Qwen3.6 on one grade-school question: 1,176 tokens for the original model, 191 with a looped adapter](fig0_one_question.png)

Ask the open model Qwen3.6 how many glasses of water John drinks in a week, and before answering it writes 1,176 tokens of reasoning to itself. It lists John's habits, counts each weekday, counts again day by day, checks for trick wording, and drafts its answer. Add a small looped adapter to the same model and it reasons for 191 tokens. Both answer 26.

That hidden reasoning is called thinking, and it is not free. Every thinking token takes time and costs money, and the user waits through all of it. So a trick that makes a model think less without making it worse is valuable.

## TL;DR

We tested small looped adapters on eight open models, in more than 60 training runs, each paired with the same training without a loop.

- **On Qwen3.5 and Qwen3.6, a looped adapter cuts thinking by 80–90%.** Most of that comes from the training examples, but the loop adds a real saving of its own.
- **On Qwen4, a looped adapter does not cut thinking.** Three looped designs did no better than the same training without a loop.
- **The score gains published for a looped Qwen4 did not reproduce.** A coding score reported to rise from 48.3% to 66.7% came out at 61.1% without the loop and 60.0% with it. A reported jump from 40% to 60% on contest math comes from a 4,096-token limit.
- **On five other models, a looped adapter gives no reliable saving.**
- **A looped adapter never made any model more accurate.**

## A looped adapter runs the model's middle layers twice

![A looped model sends each token through its middle layers twice; a gate sets how much of the first pass the second pass sees](fig1_looped_model.png)

A language model is a tall stack of layers. To produce each new token, the text so far passes through the stack once, bottom to top.

A looped model sends the text through its middle layers twice before moving on. Nothing is added to the stack; the same layers are simply used again. The hope is that the second pass lets the model do some of its reasoning silently, inside the network, so it needs to write less of it out.

A looped adapter is the cheap way to get there. You keep an existing model exactly as it is and train a small add-on, a tiny fraction of the model's size, for a few hundred to a couple of thousand steps on a few thousand examples of short, correct reasoning. The add-on includes a gate: a dial that sets how much of the first pass the second pass is allowed to see.

Adapters of this kind have been published for Qwen, with reports of much shorter reasoning and, on Qwen4, higher test scores.

## Most of the saving comes from the training examples, not the loop

Look again at the opening example. There, the looped adapter differs from the original model in two ways, not one. It has a loop, and it was trained on examples of short reasoning. Either could be the reason it thinks less. Train any model on short reasoning and it may learn to be brief, loop or no loop.

The published results did not separate the two. So we set one rule. Every time we trained a looped adapter, we also trained a second adapter on the same model, with the same examples, for the same number of steps, but with the loop removed.

**How we trained both versions: supervised fine-tuning of a small adapter, with the model itself frozen.** Supervised fine-tuning, or SFT, means showing the model a question together with a worked answer and nudging it to reproduce that answer. Only the adapter's weights change. We followed the original author's schedule of three stages of 600 steps each, 1,800 steps in all, and tested the final result of every run. The looped and no-loop versions saw the same examples in the same order.

**What the training examples were, and how we filtered them.** We rebuilt the original author's training set from public sources. In its final stage it has 7,320 examples. About 4,500 are worked solutions to math, coding, logic and bug-fixing problems, with the reasoning written out, taken from public collections of answers by another Qwen model. Their reasoning runs to about 1,800 tokens on a typical example. The rest are answers given with no reasoning at all. Among these are 881 practice problems that the model being trained had itself answered correctly without thinking, each checked against the known answer and counted twice. Following the original recipe, we dropped examples too long to fit in training (2,048 tokens in the second stage, 4,096 in the third) and examples whose reasoning was shorter than 550 characters. No test problem appears in the training set.

**How we capped thinking during testing.** Every version, the original model included, could write up to 16,384 tokens per answer. If its thinking reached 14,336 tokens, we ended the thinking with the stop sentence that Qwen's own documentation recommends and let the model write its answer. If a model tried to end its reply while still thinking, we made it close its thinking and answer instead. Without that second rule some trained models stopped mid-thought and never answered, which spoiled our early results, as described below.

Here is the same question again, with that third version added in the middle.

![The same question with the no-loop version added: training alone brings 1,176 tokens down to 307, and the loop brings it to 191](fig2_three_versions.png)

The version trained without a loop needs 307 tokens. Most of the gap has closed before the loop does anything: from 1,176 down to 307 is the training examples at work. The loop takes it from 307 to 191. Read the two short answers side by side and the difference is visible. The no-loop version counts every meal for weekdays and weekends and then verifies its total. The looped version counts four glasses a day, removes the weekend dinners, and stops.

One question proves nothing, so here is the same comparison on every problem. We used three standard public tests of 150 problems each: grade-school word problems, competition math, and a mixed-subject multiple-choice exam.

![Each dot is one problem; dots below the dashed line are problems where the looped adapter thought less than the no-loop version](fig3_per_problem.png)

Each dot is one problem. A dot below the dashed line means the looped adapter thought less on that problem than the no-loop version. That is the case for 118 of 150 grade-school problems, 115 of 150 competition math problems, and 93 of 150 exam questions. The loop helps on most problems, not on all of them.

![Thinking tokens on a typical problem for the original model, the no-loop version and the looped adapter](fig4_typical.png)

On a typical problem, training alone removes about 80% of the thinking on all three tests. The loop then removes a further 42% on grade-school math, 40% on competition math and 23% on the exam.

This is the first lesson. Most of the shorter reasoning comes from the training examples. Anyone who credits the loop without this comparison is mostly measuring the examples.

## On Qwen3.5 and Qwen3.6 the loop's saving repeats in every training run, and closing the gate removes it

The figures above come from one training run. A single run turned out to prove very little, so we trained everything five times on Qwen3.6 from different random starting points, and twice on Qwen3.5, the previous release of the same model design.

![Mean thinking tokens and accuracy, averaged over five training runs on Qwen3.6 and two on Qwen3.5](fig2_qwen36_loop.png)

On Qwen3.6, five runs on three tests give 15 comparisons. The looped adapter thought less than its no-loop counterpart in all 15. The size of the extra saving varied a lot from run to run, from 10% to 72%. On Qwen3.5 the looped adapter thought 40–78% less than the no-loop version in both runs.

There is a price. On Qwen3.6 the looped adapter answered slightly fewer math problems correctly, by about 1.5 to 2 percentage points. On the mixed-subject exam the two tied, and Qwen3.5 showed no loss. Using the middle layers twice also makes each token slower to produce, by about a third when many requests are served together. The saving in tokens is larger than that, so the looped adapter still comes out ahead on these two models.

**Closing the gate between the two passes brings the long reasoning back.**

![With the gate closed, the looped adapter thinks almost as long as the original model](fig3_link_cut.png)

To be sure the loop itself was responsible, we ran one more test. We took a trained looped adapter and turned its gate all the way down, so the second pass could no longer see anything from the first. Nothing else changed.

The long reasoning came straight back. Thinking on grade-school math went from 253 tokens to 2,145, close to the original model's 2,822. It grew on every one of the 150 problems, and the same happened with two more separately trained adapters. Accuracy stayed the same.

We also tried feeding the second pass one fixed, average signal in place of what the first pass actually produced. The long reasoning came back just the same. So what shortens the thinking is the specific content of the first pass, token by token, and not a general nudge.

What surprised us is how little of it flows. After training, the gate is only about 1% open. A trickle of information from the first pass is enough to tell the model it can stop thinking sooner.

## Across eight models, the loop cuts thinking reliably on only two

![For each of eight models, the change in thinking from adding the loop, one dot per training run and test; only Qwen3.6-35B and Qwen3.5-35B sit clearly on the side where the loop helps](fig8_eight_models.png)

Qwen3.5 and Qwen3.6 are two of the eight models we tested. We ran the same comparison on all eight: a looped adapter against the same training without a loop. The figure shows every result, one dot for each training run on each test.

The two 35B models stand alone. All 21 of their dots are on the side where the loop thinks less. No other model looks like that.

- **Qwen3-30B**, an older model of the same general design, in three training runs: between 12% less and 9% more thinking. On grade-school math the looped adapter was shorter on half the problems and longer on the other half.
- **Qwen3-Next-80B**, in one training run: the same on one test and 7% more on the other.
- **gpt-oss-20b**, the one model from another maker, in one training run: the looped adapter thought 13% and 27% more.
- **Qwen3.8-27B**, in three training runs: from 32% less to 18% more, with the direction changing from one run to the next.
- **Qwen3.5-9B**, in three training runs: 20–50% less on competition math every time, but on grade-school math the looped adapter thought longer on more than half the problems in every run.
- **Qwen4-35B**, the newest: no difference. The next section looks at it closely, because it is the model the published claims are about.

The 80B, 27B and 9B models were tested before we gave every model the same cap on thinking, so treat those three as weaker evidence.

We do not know what sets the two 35B models apart. They share one design and are consecutive releases, and both think at great length before any training, so there is a lot to cut. But Qwen3-30B also thinks at length, and the loop did nothing for it.

## On Qwen4, three looped designs do no better than training without a loop

Qwen4 starts from a very different place.

![Thinking tokens on a typical problem for unmodified Qwen3.6 and unmodified Qwen4](fig5_stock_medians.png)

With no training from us at all, Qwen4 thinks 25 to 37 times less than Qwen3.6 on a typical problem. Its accuracy was 2 to 3 points lower. Qwen4 still thinks hard when a problem demands it, writing thousands of tokens on contest math and coding.

This made our first attempt on Qwen4 fail in an instructive way. The short reasoning examples we had prepared were longer than what Qwen4 writes on its own, so training on them made it think more, not less.

We built new examples. We had Qwen4 solve problems from public practice sets many times over, checked every answer, and kept only correct solutions that were much shorter than its usual reasoning. That gave us 2,185 examples, typically 65% shorter, none of them overlapping with any test.

We then trained four versions, twice each: one without a loop, and three with different looped designs. The first was the original design. The second was a revised design from the same author. The third copied a gate used in a commercial looped model.

![Mean thinking tokens and accuracy on Qwen4 for the original model, the no-loop version and three looped designs](fig4_qwen4.png)

None of the three looped designs stands apart from the version trained without a loop. One design thought 25% less on competition math in one training run, and then showed no difference in the second. No difference in accuracy held up either. On one contest math test, all three looped designs did slightly worse than the no-loop version in both runs, though by an amount that chance alone could produce.

The gates explain why. On Qwen4 they stayed almost completely shut after training, between 0.01% and 2% open, and unlike on Qwen3.6 that trickle changed nothing. The second pass was barely used.

The training did change Qwen4, but only in a way Qwen4 can already do by itself. Every trained version thought less than the original model and solved somewhat fewer coding problems as a result. Qwen4 comes with a built-in low-effort setting that makes the same trade. Most of our short examples had come from that setting, so in effect we taught the model a switch it already has.

## Two reported score gains on Qwen4 come from chance and a token limit, not the loop

The three designs above are ones we trained ourselves. Someone could fairly object that the adapter already published for Qwen4 was trained differently and might do better. So we tested that adapter directly, exactly as released. Two claims of higher scores from it are in wide circulation. Neither survived a closer look.

**The reported coding score gain, from 48.3% to 66.7%, did not appear in three reruns.**

![Published scores for the Qwen4 looped adapter next to our three reruns of the same adapter and the original model](fig6_recheck.png)

The looped adapter published for Qwen4 reports that it raises the score on a coding test from 48.3% to 66.7%, with gains on contest math as well. We downloaded that adapter and ran it three times, using its author's own code and settings.

On the coding test, the original Qwen4 averaged 61.1% and the looped adapter 60.0%. On the two contest math tests the results were 91.1% against 90.0%, and 88.9% against 91.1%. We found no gain.

Counting problem by problem tells the same story. On coding, the looped adapter solved 14 problems the original missed and missed 16 the original solved. On the two contest math tests those counts were 2 against 3, and 3 against 1. We also repeated everything with the same cap on thinking for both models, and the picture did not change.

The likely reason is chance. Run the very same unmodified model twice on these 60 coding problems, and between 6 and 12 of the results flip. One run on 60 problems cannot tell 48% from 67%. We sent our results to the author and have not yet had a reply. We will update this article if we do.

**The reported contest math gain, from 40% to 60%, is explained by a 4,096-token limit.**

![The same three contest math runs scored two ways: with room to finish, and counting only answers finished within 4,096 tokens](fig7_token_limit.png)

A result that keeps circulating says a looped Qwen4 lifts a contest math score from 40% to 60%. Those numbers come from tests that stop the model after 4,096 tokens.

That limit changes what the test measures. Qwen4 often needs more room than that on contest math: in our runs, 12 or 13 of the 30 problems took more than 4,096 tokens, for the original model and the looped one alike. Any answer cut off at the limit counts as wrong. So a model that scores 91% with room to finish scores about half that when it is cut short.

We recounted our own three runs, crediting only answers that were correct and finished within 4,096 tokens. The original model scored 53% and the looped adapter 57%, a gap of one problem. The original model alone moved between 14 and 17 solved from run to run. With a tight limit and a single run, a swing from 40% to 60% is what chance looks like. Given room to finish, the two models score 91% and 90%.

A looped model could still earn a real advantage under a tight limit if it reached its answers in fewer tokens. This one does not. In our runs it used about as many tokens per problem as the original model, between 6,100 and 8,900 against 6,700 to 8,500. On the second contest math test the same recount gives 46% for the original and 47% for the looped adapter. Running the middle layers three times, as these reports do, also made the model about 1.8 times slower per token in our measurements.

One caution about our own numbers here: they are a recount of full-length runs, not a rerun with the limit enforced.

## Two of our own early results were wrong until every model had the same thinking cap

Two of our early results were wrong. At first we did not cap thinking, and some trained models stopped partway through their reasoning without ever giving an answer. That counted as a wrong answer and distorted the scores. It produced one false finding that the loop badly hurts accuracy, and another that it protects accuracy. Both vanished once every model had the same cap.

## What this means: thinking length is mostly a trained habit

**How long a model thinks is mostly a habit it learned in training.** The largest changes we measured had nothing to do with looping: an 80% drop from training Qwen3.6 on shorter examples, and a 25 to 37 times drop between Qwen3.6 and Qwen4.

**A small looped adapter can shorten thinking further, but only on some models.** On Qwen3.5 and Qwen3.6 the effect is real and repeatable, and we can switch it off. On the other six models we tested, Qwen4 among them, it is missing or unreliable.

**A small looped adapter never made a model more accurate.** That does not mean looping cannot. Z.ai says its new model GLM-5.4, which loops, is more accurate and writes 10–14% less than an equal-sized model that does not. But Z.ai retrained the whole model, spending about a tenth of the original training effort. Our adapters train for at most a couple of thousand steps and their gates barely open. The two results fit together: a second pass may be worth having, but only if the model is trained enough to use it.

## Questions we cannot answer yet

- How does a gate that is 1% open decide when Qwen3.6 stops thinking?
- Why does the same method leave the gate useless on Qwen4?
- If model makers can now train thinking length directly, as Qwen4 suggests, what is left for add-ons to save?

All of our code, training examples and every model answer are public at https://github.com/bojieli/looped-qwen-controlled. The trained adapters are at https://huggingface.co/boj-pine/looped-qwen-controlled-adapters. We would like to be checked.

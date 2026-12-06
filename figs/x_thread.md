# X thread: Qwen4 thinks far less than Qwen3.6

Stock models only. Images are in this folder. Each post is under 280 characters.

---

**1/**

Qwen4 "thinks" far less than Qwen3.6.

On the same 450 problems, Qwen4-35B used 6–18× fewer thinking tokens than Qwen3.6-35B, at roughly the same accuracy.

Here is one question with each model's complete reasoning, side by side. 🧵

![](x4_trace_gsm8k.png)

---

**2/**

A typical GSM8K question.

Qwen3.6: 1,724 tokens. It restates the problem, solves it, solves it again another way, lists "potential pitfalls", re-reads the question, then drafts its answer.

Qwen4: 53 tokens. One pass through the arithmetic.

---

**3/**

Same story on harder math: x = √(11 − 2x) + 4.

Qwen3.6 spends 3,964 tokens, including a detour through parabola intersections.

Qwen4 spends 141: isolate the root, square, factor, reject the extraneous solution, check.

![](x5_trace_math.png)

---

**4/**

These two are typical cases, not extremes. Median thinking tokens per problem:

GSM8K: 1,633 → 53
MATH-500: 3,982 → 158
MMLU-Pro: 3,932 → 106

That is 25–37× less reasoning on a typical problem.

![](x3_typical_problem.png)

---

**5/**

Problem by problem, Qwen4 used fewer thinking tokens than Qwen3.6 on 446 of 450.

Each dot below is one problem. Everything under the dashed line is Qwen4 thinking less.

![](x2_per_problem.png)

---

**6/**

Mean thinking tokens, with accuracy:

GSM8K: 2,822 → 160 (96.7% → 94.7%)
MATH-500: 6,243 → 390 (94.0% → 91.3%)
MMLU-Pro: 6,051 → 938 (85.3% → 83.3%)

![](x1_mean_tokens.png)

---

**7/**

The honest caveat: Qwen4 scores 2–3 points lower on all three. That is 3–4 problems out of 150, within run-to-run noise on any one benchmark, but it points the same way each time.

---

**8/**

Qwen4 isn't simply terse. It scales effort with difficulty: a few dozen tokens for grade-school arithmetic, but thousands on AIME and LiveCodeBench problems at its highest effort setting.

Qwen3.6 writes over a thousand tokens to work out that 2 + 1 = 3.

---

**9/**

Why it matters: thinking tokens are latency and cost. On everyday questions, most of what Qwen3.6 writes before answering is re-checking that never changes the answer.

---

**10/**

Setup: unmodified models, 150 problems per benchmark, thinking on, greedy decoding.

Qwen3.6-35B-A3B: 8-bit, 14,336-token thinking budget.
Qwen4-35B-A3B: FP8, default effort, 16,384-token cap.

One run each; a second Qwen4 run gave similar numbers.

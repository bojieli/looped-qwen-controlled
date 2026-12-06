"""Shared task loading, prompting and grading for on-policy data generation and evaluation.

Pure-Python (no torch / mlx) so both the vLLM generator and the MLX evaluator import it.
Every item is ``{"id", "bench", "prompt", ...grader fields}``; ``grade(item, answer_text)``
takes the text after ``</think>``.
"""
from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "data_ext"
GSM = ROOT / "loopedqwen" / "data"

BOX_HINT = "\n\nPut your final answer in \\boxed{}."
MATH_SUBJECTS = (
    "algebra", "counting_and_probability", "geometry", "intermediate_algebra",
    "number_theory", "prealgebra", "precalculus",
)
HE_PROMPT = (
    "Complete the following Python function. Reply with the complete function "
    "(including the signature) in a single ```python code block.\n\n```python\n{p}\n```"
)
LETTERS = "ABCDEFGHIJ"


# ------------------------------------------------------------------ loading
def _parquet(path):
    import pyarrow.parquet as pq

    return pq.read_table(str(path)).to_pylist()


def _jsonl(path):
    with open(path) as fh:
        return [json.loads(l) for l in fh.read().split("\n") if l.strip()]


def last_boxed(text: str) -> Optional[str]:
    idx = text.rfind("\\boxed")
    if idx < 0:
        return None
    i = text.find("{", idx)
    if i < 0:
        return None
    depth, j = 0, i
    while j < len(text):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j]
        j += 1
    return None


def load_bench(name: str, n: Optional[int] = None, seed: int = 0) -> List[dict]:
    rng = random.Random(seed)
    items: List[dict] = []
    if name in ("gsm8k_test", "gsm8k_train"):
        rows = _parquet(GSM / f"{name}.parquet")
        if name == "gsm8k_train":
            rows = rows[300:]  # first 300 are the trainer's built-in CoT-retention rows
        for i, r in enumerate(rows):
            gold = r["answer"].split("####")[-1].strip().replace(",", "")
            items.append({"id": f"{name}/{i}", "bench": name, "kind": "math",
                          "prompt": r["question"].strip() + BOX_HINT, "gold": gold})
    elif name == "math500":
        for r in _jsonl(EXT / "math500.jsonl"):
            items.append({"id": "math500/" + r["unique_id"], "bench": name, "kind": "math",
                          "prompt": r["problem"].strip() + BOX_HINT, "gold": r["answer"],
                          "level": r["level"], "subject": r["subject"]})
    elif name == "math_train":
        for s in MATH_SUBJECTS:
            for i, r in enumerate(_parquet(EXT / f"math_train_{s}.parquet")):
                gold = last_boxed(r["solution"])
                if gold is None:
                    continue
                items.append({"id": f"math_train/{s}/{i}", "bench": name, "kind": "math",
                              "prompt": r["problem"].strip() + BOX_HINT, "gold": gold,
                              "level": r["level"]})
        rng.shuffle(items)
    elif name in ("lc_train", "lc_test"):
        for r in _jsonl(EXT / f"{name}.jsonl"):
            items.append({"id": f"{name}/{r['task_id']}", "bench": name, "kind": "code",
                          "prompt": r["query"].strip(), "pre": r["prompt"], "test": r["test"],
                          "entry_point": r["entry_point"], "difficulty": r["difficulty"]})
        if name == "lc_train":
            rng.shuffle(items)
    elif name == "humaneval":
        for r in _jsonl(EXT / "humanevalplus.jsonl"):
            items.append({"id": r["task_id"], "bench": name, "kind": "code",
                          "prompt": HE_PROMPT.format(p=r["prompt"].rstrip()),
                          "pre": "from typing import *\nimport math\n", "stub": r["prompt"],
                          "test": r["test"], "entry_point": r["entry_point"]})
    elif name == "mmlupro":
        rows = _parquet(EXT / "mmlupro_test.parquet")
        rng.shuffle(rows)  # seeded -> a fixed random subset when n is given
        for r in rows:
            opts = "\n".join(f"{LETTERS[k]}. {o}" for k, o in enumerate(r["options"]))
            items.append({"id": f"mmlupro/{r['question_id']}", "bench": name, "kind": "mc",
                          "prompt": f"{r['question'].strip()}\n\n{opts}\n\nPut the letter of the "
                                    "correct option in \\boxed{}.",
                          "gold": r["answer"], "category": r["category"]})
    else:
        raise ValueError(name)
    return items[:n] if n else items


BARE_MATH = "\n\nReply with only the final answer in \\boxed{}. Do not show any work."
BARE_MC = "\n\nReply with only the letter of the correct option in \\boxed{}. Do not explain."


def bare_prompt(item: dict) -> str:
    """Answer-only variant of a math / multiple-choice prompt (tests latent computation)."""
    if item["kind"] == "math":
        assert item["prompt"].endswith(BOX_HINT)
        return item["prompt"][: -len(BOX_HINT)] + BARE_MATH
    if item["kind"] == "mc":
        return item["prompt"].rsplit("\n\n", 1)[0] + BARE_MC
    raise ValueError("bare mode needs a math or mc item")


# ------------------------------------------------------------------ grading
def normalize_think(text: str) -> str:
    """gpt-oss (harmony) output -> the <think>...</think> convention the graders expect."""
    if "<|channel|>" not in text:
        return text
    fin = "<|channel|>final<|message|>"
    if fin in text:
        head, _, ans = text.rpartition(fin)
        ans = ans.split("<|return|>")[0].split("<|end|>")[0]
    else:
        head, ans = text, None
    head = head.split("<|channel|>analysis<|message|>")[-1] if "<|channel|>analysis<|message|>" in head else ""
    head = head.split("<|end|>")[0]
    return f"<think>{head}" + ("" if ans is None else f"</think>{ans}")


def split_think(text: str):
    """Return (reasoning, answer). answer is None when a <think> block never closed."""
    if "</think>" in text:
        r, _, a = text.rpartition("</think>")
        return r.replace("<think>", "").strip(), a.strip()
    if "<think>" in text:
        return text.replace("<think>", "").strip(), None
    return "", text.strip()


def _fix_fracs(s: str) -> str:
    s = re.sub(r"\\frac(\d)(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac(\d)\{", r"\\frac{\1}{", s)
    s = re.sub(r"\\frac\{([^{}]*)\}(\d)", r"\\frac{\1}{\2}", s)
    return s


def norm_math(s: str) -> str:
    s = s.strip().replace("\n", "").replace("\\!", "").replace("\\,", "").replace("\\ ", "")
    s = s.replace("\\left", "").replace("\\right", "").replace("tfrac", "frac").replace("dfrac", "frac")
    s = s.replace("^\\circ", "").replace("^{\\circ}", "").replace("\\$", "").replace("$", "")
    s = re.sub(r"\\text\{\s*([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:mathrm|textbf|mathbf)\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\%", "").replace("%", "")
    if "=" in s and len(s.split("=")[0]) <= 2:
        s = s.split("=", 1)[1]
    s = s.replace(" ", "")
    s = _fix_fracs(s)
    s = re.sub(r"(\d),(\d{3})(?!\d)", r"\1\2", s)
    s = s.rstrip(".")
    if s.startswith("."):
        s = "0" + s
    m = re.fullmatch(r"(-?\d+)/(\d+)", s)
    if m:
        s = ("-" if m.group(1).startswith("-") else "") + "\\frac{%s}{%s}" % (m.group(1).lstrip("-"), m.group(2))
    return s


def _to_float(s: str) -> Optional[float]:
    try:
        return float(s)
    except ValueError:
        m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(\d+)\}", s)
        if m and int(m.group(3)):
            return (-1 if m.group(1) else 1) * int(m.group(2)) / int(m.group(3))
    return None


def math_equal(pred: Optional[str], gold: str) -> bool:
    if pred is None:
        return False
    a, b = norm_math(pred), norm_math(gold)
    if a == b:
        return True
    fa, fb = _to_float(a), _to_float(b)
    if fa is not None and fb is not None:
        return abs(fa - fb) <= 1e-6 * max(1.0, abs(fb))
    # unit / word suffix on a numeric prediction, e.g. "18 dollars" vs "18"
    ma = re.fullmatch(r"(-?[\d.]+)[a-zA-Z ]*", a)
    if ma and fb is not None:
        try:
            return abs(float(ma.group(1)) - fb) <= 1e-6 * max(1.0, abs(fb))
        except ValueError:
            return False
    return False


CODE_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)


def extract_code(answer: str) -> Optional[str]:
    blocks = CODE_RE.findall(answer)
    if not blocks:
        return None
    return max(blocks, key=len)


def run_code(program: str, timeout: float = 20.0) -> bool:
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "prog.py")
        with open(p, "w") as fh:
            fh.write(program)
        try:
            r = subprocess.run(
                [sys.executable, "-I", p], cwd=d, capture_output=True, timeout=timeout,
                env={"PATH": os.environ.get("PATH", ""), "OMP_NUM_THREADS": "1"},
                preexec_fn=_limits,
            )
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def _limits():
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    os.setsid()


def grade(item: dict, answer: Optional[str]) -> bool:
    if answer is None:
        return False
    kind = item["kind"]
    if kind == "math":
        return math_equal(last_boxed(answer), item["gold"])
    if kind == "mc":
        b = last_boxed(answer)
        if b is None:
            return False
        b = re.sub(r"\\text\{([^{}]*)\}", r"\1", b).strip().strip(".").strip("()")
        return b[:1].upper() == item["gold"] and (len(b) == 1 or not b[1].isalnum())
    if kind == "code":
        code = extract_code(answer)
        if code is None:
            return False
        if item["bench"] == "humaneval" and f"def {item['entry_point']}" not in code:
            code = item["stub"] + code  # body-only completion
        prog = f"{item['pre']}\n{code}\n\n{item['test']}\n\ncheck({item['entry_point']})\n"
        return run_code(prog)
    raise ValueError(kind)


def grade_many(items, answers, workers: int = 16):
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda p: grade(*p), zip(items, answers)))


if __name__ == "__main__":
    # self-check: graders accept reference solutions
    assert math_equal("\\dfrac{1}{2}", "\\frac12") and math_equal("0.5", "\\frac{1}{2}")
    assert math_equal("18", "18.0") and math_equal("1,000", "1000") and not math_equal("17", "18")
    assert math_equal("x=5", "5") and math_equal("\\text{east}", "east")
    lc = _jsonl(EXT / "lc_train.jsonl")[:20]
    its = load_bench("lc_train")
    by = {i["id"]: i for i in its}
    ok = grade_many([by[f"lc_train/{r['task_id']}"] for r in lc],
                    [f"```python\n{r['completion']}\n```" for r in lc])
    print("leetcode reference pass:", sum(ok), "/", len(ok))
    he = _jsonl(EXT / "humanevalplus.jsonl")[:30]
    hi = load_bench("humaneval")[:30]
    ok = grade_many(hi, [f"```python\n{r['prompt']}{r['canonical_solution']}\n```" for r in he])
    print("humaneval+ reference pass:", sum(ok), "/", len(ok))
    ok = grade_many(hi, ["```python\n    return None\n```"] * 30)
    print("humaneval+ wrong-answer pass:", sum(ok), "/ 30")
    for b in ("gsm8k_test", "gsm8k_train", "math500", "math_train", "lc_test", "mmlupro"):
        x = load_bench(b)
        print(b, len(x), repr(x[0].get("gold", ""))[:40])

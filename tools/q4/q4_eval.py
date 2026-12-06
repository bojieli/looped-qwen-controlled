"""OpenAI-API eval client for the Qwen4 arms (stock / d1 / T2 / T3), served by vLLM.

Same 150-item subsets, prompts and graders as tools/eval_suite.py (tools/benchlib.py). Thinking on,
greedy unless --temperature is given. Row schema: id, ok, tokens, think_tokens, finish, text.

  python tools/q4/q4_eval.py --base http://127.0.0.1:8000/v1 --arm stock --benches gsm8k_test,math500,mmlupro
"""
import argparse, json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from benchlib import load_bench, grade_many, split_think, normalize_think  # noqa: E402


def post(url, body, timeout=3600):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--benches", default="gsm8k_test,math500,mmlupro")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()
    model = json.loads(urllib.request.urlopen(args.base + "/models", timeout=60).read())["data"][0]["id"]
    root = args.base[: -len("/v1")]
    out = ROOT / "runs" / f"q4_{args.arm}" / "eval"
    out.mkdir(parents=True, exist_ok=True)

    def one(it, idx):
        body = {"model": model, "messages": [{"role": "user", "content": it["prompt"]}],
                "max_tokens": args.max_tokens, "temperature": args.temperature,
                "skip_special_tokens": False}
        if args.top_p is not None: body["top_p"] = args.top_p
        if args.top_k is not None: body["top_k"] = args.top_k
        if args.seed is not None: body["seed"] = args.seed + idx
        for attempt in range(4):
            try:
                r = post(args.base + "/chat/completions", body)
                break
            except Exception as e:  # noqa: BLE001
                err = e; time.sleep(5 * (attempt + 1))
        else:
            raise err
        ch = r["choices"][0]
        msg = ch["message"]
        content = msg.get("content") or ""
        rc = msg.get("reasoning_content") or msg.get("reasoning")
        # reasoning parser splits the turn: empty content after reasoning = never left the think block
        if rc:
            text = "<think>" + rc + ("</think>" + content if content.strip() else "")
        else:
            text = content
        for sp in ("<|im_end|>", "<|endoftext|>"):
            text = text.replace(sp, "")
        text = normalize_think(text)
        det = (r.get("usage") or {}).get("completion_tokens_details") or {}
        nthink = det.get("reasoning_tokens")
        if nthink is None:
            try:
                nthink = post(root + "/tokenize", {"model": model, "prompt": rc or "", "add_special_tokens": False}, 120)["count"]
            except Exception:  # noqa: BLE001
                nthink = -1
        return {"id": it["id"], "tokens": r["usage"]["completion_tokens"], "think_tokens": nthink,
                "finish": ch["finish_reason"], "text": text}

    for bench in args.benches.split(","):
        items = load_bench(bench, args.n)
        path = out / f"{bench}_think{args.suffix}.jsonl"
        done = {}
        if path.exists():
            for line in path.read_text().split("\n"):
                if line.strip():
                    r = json.loads(line); done[r["id"]] = r
        todo = [(i, it) for i, it in enumerate(items) if it["id"] not in done]
        t0 = time.perf_counter(); ntok = 0
        with path.open("a", buffering=1) as fh, ThreadPoolExecutor(args.workers) as ex:
            futs = [(it, ex.submit(one, it, i)) for i, it in todo]
            buf = []
            for k, (it, f) in enumerate(futs):
                buf.append((it, f.result()))
                if len(buf) >= 16 or k == len(futs) - 1:
                    answers = [split_think(r["text"])[1] if "</think>" in r["text"] else None for _, r in buf]
                    oks = grade_many([it for it, _ in buf], answers)
                    for (it, r), ok in zip(buf, oks):
                        row = {"id": r["id"], "ok": bool(ok), "tokens": r["tokens"], "think_tokens": r["think_tokens"],
                               "finish": r["finish"], "text": r["text"]}
                        done[row["id"]] = row; fh.write(json.dumps(row) + "\n"); ntok += row["tokens"]
                    buf = []
                    rows = list(done.values())
                    print(f"  {args.arm} {bench} {len(rows)}/{len(items)} acc={sum(r['ok'] for r in rows)/len(rows):.3f}", flush=True)
        dt = time.perf_counter() - t0
        rows = [done[it["id"]] for it in items]
        summ = {"arm": args.arm, "bench": bench, "n": len(rows), "acc": sum(r["ok"] for r in rows) / len(rows),
                "mean_tokens": sum(r["tokens"] for r in rows) / len(rows),
                "mean_think_tokens": sum(r["think_tokens"] for r in rows) / len(rows),
                "capped": sum(r["finish"] == "length" for r in rows),
                "no_answer": sum(r["finish"] != "length" and r["text"].startswith("<think>") and "</think>" not in r["text"] for r in rows),
                "agg_tok_s": (ntok / dt) if todo else None, "wall_s": dt if todo else None,
                "temperature": args.temperature, "seed": args.seed}
        print("SUMMARY", json.dumps(summ), flush=True)
        (out / f"{bench}_think{args.suffix}.summary.json").write_text(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

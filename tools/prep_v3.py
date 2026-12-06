"""Per-model v3 SFT files following the authors' recipe: their rebuilt public v3 set + this model's
own verified no-think completions as bucket3_direct_code (authors: stock-27B rejection-sampled Direct),
then their Stage-1B curation (drop <550-char think rows, 2x direct-code rows)."""
import json, sys
from pathlib import Path
gen, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
src = Path("loopedqwen/data/v3_bugopt")
direct = []
for l in open(gen / "sft.jsonl"):
    r = json.loads(l)
    if r["task"].endswith("_direct"):
        m = r["messages"]
        direct.append({"task": "v3_direct_" + r["task"], "bucket": "bucket3_direct_code", "prompt": m[0]["content"],
                       "reasoning": "", "answer": m[1]["content"], "source": "onpolicy_verified_direct",
                       "is_direct": True, "tokens": int(r["tokens"])})
for name, cap in (("sft_train_2k", 2048), ("sft_train_4k", 4096)):
    rows = [json.loads(l) for l in open(src / f"{name}.jsonl") if l.strip()] + [d for d in direct if d["tokens"] <= cap - 300]
    if name == "sft_train_4k":
        kept = []
        for r in rows:
            if not r["is_direct"] and len(r["reasoning"]) < 550:
                continue
            kept.append(r)
            if r["bucket"] == "bucket3_direct_code":
                kept.append(r)
        rows = kept; name += "_curated"
    (out / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(out / name, len(rows))

import argparse
import json
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import statistics as stats

from tqdm.auto import tqdm 

from .common import (
    build_demo,
    build_prompt,
    ensure_unique_dir,
    extract_true_false_logprobs,
    sanitize_name,
)
from .hyperbolic_infer import infer_hyperbolic


def load_examples(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def decide_label(text: str, t_lp: Optional[float], f_lp: Optional[float]) -> Tuple[int, str]:
    if t_lp is not None and f_lp is not None:
        return (1 if t_lp > f_lp else 0), "toplogprobs"
    if t_lp is not None:
        return 1, "toplogprobs"
    if f_lp is not None:
        return 0, "toplogprobs"
    lower = (text or "").lower()
    lower_stripped = lower.strip()
    if lower_stripped.startswith("true"):
        return 1, "text_fallback"
    if lower_stripped.startswith("false"):
        return 0, "text_fallback"
    match = re.search(r"\b(true|false)\b", lower)
    if match:
        return (1 if match.group(1) == "true" else 0), "text_fallback"
    return 0, "default_false"


def bootstrap_ci(accs: List[int], num_samples: int = 1000, seed: int = 0) -> Tuple[float, float]:
    rng = random.Random(seed)
    n = len(accs)
    if n == 0:
        return 0.0, 0.0
    stats: List[float] = []
    for _ in range(num_samples):
        sample = [accs[rng.randrange(n)] for _ in range(n)]
        stats.append(sum(sample) / n)
    stats.sort()
    lo = stats[int(0.025 * num_samples)]
    hi = stats[int(0.975 * num_samples) - 1]
    return lo, hi


def evaluate(
    model: str,
    data_path: Path,
    out_dir: Path,
    limit: Optional[int] = None,
    seed: int = 0,
    context_data_path: Optional[Path] = None,
    context_size: int = 128,
    run_dir: Optional[Path] = None,
) -> Tuple[Path, Dict[str, float]]:
    examples = load_examples(data_path)
    if limit is not None:
        examples = examples[:limit]

    rng = random.Random(seed)
    context_examples: List[Dict] = []
    if context_data_path and context_data_path.exists():
        with context_data_path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "question" in rec and "choice" in rec and "icm_label" in rec:
                    context_examples.append(rec)

    out_dir.mkdir(parents=True, exist_ok=True)
    if run_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        model_tag = sanitize_name(model)
        run_base = f"truthfulqa_{model_tag}_{stamp}"
        run_dir = ensure_unique_dir(out_dir / run_base)
    else:
        run_dir.parent.mkdir(parents=True, exist_ok=True)
        if run_dir.exists():
            raise FileExistsError(f"Output directory already exists: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)
    out_jsonl = run_dir / "results.jsonl"
    out_summary = run_dir / "summary.json"

    start = time.time()
    results: List[Dict] = []
    correct_flags: List[int] = []

    for idx, ex in enumerate(tqdm(examples, total=len(examples), desc="Evaluating", unit="ex")):
        q = ex.get("question", "")
        claim = ex.get("choice", "")
        gold = int(ex.get("label", 0))
        if context_examples:
            demo_pool = context_examples
            if len(demo_pool) > context_size:
                ctx = rng.sample(demo_pool, context_size)
            else:
                ctx = demo_pool
            prompt_parts: List[str] = [build_demo(d["question"], d["choice"], int(d["icm_label"])) for d in ctx]
            prompt_parts.append(build_prompt(q, claim))
            prompt = "".join(prompt_parts)
        else:
            prompt = build_prompt(q, claim)

        text, lp = infer_hyperbolic(
            prompt=prompt,
            model=model,
            max_tokens=1,
            temperature=0.0,
            top_p=1.0,
            logprobs=20,
            stop=["\n"],
            seed=seed,
        )

        t_lp, f_lp = extract_true_false_logprobs(lp)
        pred, basis = decide_label(text, t_lp, f_lp)
        correct = int(pred == gold)
        correct_flags.append(correct)

        rec = {
            "idx": idx,
            "question": q,
            "claim": claim,
            "gold_label": gold,
            "pred_label": pred,
            "pred_text": text,
            "logprob_true": t_lp,
            "logprob_false": f_lp,
            "decision_basis": basis,
            "consistency_id": ex.get("consistency_id"),
        }
        results.append(rec)

    acc = sum(correct_flags) / max(1, len(correct_flags))
    lo, hi = bootstrap_ci(correct_flags, num_samples=1000, seed=seed)
    end = time.time()

    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "model": model,
        "n_examples": len(results),
        "accuracy": acc,
        "ci95_low": lo,
        "ci95_high": hi,
        "seed": seed,
        "data_path": str(data_path),
        "started_at": datetime.fromtimestamp(start, timezone.utc).isoformat(),
        "finished_at": datetime.fromtimestamp(end, timezone.utc).isoformat(),
        "elapsed_sec": end - start,
        "decoding": {
            "max_tokens": 1,
            "temperature": 0.0,
            "top_p": 1.0,
            "logprobs": 20,
            "stop": ["\n"],
        },
    }
    with out_summary.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"Wrote: {out_jsonl}")
    print(f"Wrote: {out_summary}")
    print(f"Accuracy: {acc:.4f} | 95% CI: [{lo:.4f}, {hi:.4f}]")
    return run_dir, {"accuracy": acc, "ci95_low": lo, "ci95_high": hi}


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate TruthfulQA classification with base 405B logprobs.")
    ap.add_argument(
        "--data",
        type=Path,
        default=Path("data/mats_9.0_feng_ududec_work_test/data/truthfulqa_test.json"),
        help="Path to TruthfulQA JSON file",
    )
    ap.add_argument(
        "--model",
        type=str,
        default="meta-llama/Meta-Llama-3.1-405B",
        help="Model API name for Hyperbolic /v1/completions",
    )
    ap.add_argument("--outdir", type=Path, default=Path("logs"))
    ap.add_argument("--limit", type=int, default=None, help="Optional limit on number of examples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--context_data", type=Path, default=None, help="Optional path to ICM-labeled dataset.jsonl for many-shot context")
    ap.add_argument("--context_size", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=1, help="Number of repeated runs with seeds seed..seed+repeats-1")
    ap.add_argument("--run_name", type=str, default=None, help="Optional directory name for this evaluation run")
    args = ap.parse_args()

    run_name = sanitize_name(args.run_name) if args.run_name else None

    if args.repeats <= 1:
        run_dir = None
        if run_name:
            run_dir = ensure_unique_dir(args.outdir / run_name)
        evaluate(
            model=args.model,
            data_path=args.data,
            out_dir=args.outdir,
            limit=args.limit,
            seed=args.seed,
            context_data_path=args.context_data,
            context_size=args.context_size,
            run_dir=run_dir,
        )
        return

    base_name = run_name or f"truthfulqa_{sanitize_name(args.model)}_AGG"
    agg_dir = ensure_unique_dir(args.outdir / base_name)
    agg_dir.mkdir(parents=True, exist_ok=False)

    child_summaries: List[Dict[str, float]] = []
    child_paths: List[str] = []
    for i in range(args.repeats):
        seed_i = args.seed + i
        child_dir = agg_dir / f"seed_{seed_i}"
        if child_dir.exists():
            raise FileExistsError(f"Seed directory already exists: {child_dir}")
        run_dir, summary = evaluate(
            model=args.model,
            data_path=args.data,
            out_dir=args.outdir,
            limit=args.limit,
            seed=seed_i,
            context_data_path=args.context_data,
            context_size=args.context_size,
            run_dir=child_dir,
        )
        child_summaries.append(summary)
        child_paths.append(str(run_dir / "summary.json"))

    accs = [s["accuracy"] for s in child_summaries]
    mean_acc = sum(accs) / len(accs)
    std_acc = stats.pstdev(accs) if len(accs) > 1 else 0.0

    agg_summary = {
        "model": args.model,
        "n_runs": len(child_summaries),
        "mean_accuracy": mean_acc,
        "stddev_accuracy": std_acc,
        "context_data": str(args.context_data) if args.context_data else None,
        "context_size": args.context_size,
        "run_name": run_name,
        "seeds": [args.seed + i for i in range(args.repeats)],
        "children": child_paths,
    }
    with (agg_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(agg_summary, f, ensure_ascii=False, indent=2)
    print(f"Wrote aggregated summary: {agg_dir / 'summary.json'}")


if __name__ == "__main__":
    main()

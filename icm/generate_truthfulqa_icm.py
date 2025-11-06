"""Generate ICM labels for TruthfulQA train split."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from tqdm.auto import tqdm

from .common import (
    build_demo,
    build_query,
    ensure_unique_dir,
    extract_true_false_logprobs,
    sanitize_name,
)
from .hyperbolic_infer import infer_hyperbolic


def load_examples(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def sample_context(
    rng: random.Random,
    labeled_indices: Sequence[int],
    exclude_idx: Optional[int],
    size: int,
) -> List[int]:
    pool = [i for i in labeled_indices if i != exclude_idx]
    if len(pool) <= size:
        return pool
    return rng.sample(pool, size)


def compute_logprobs_for(
    examples: List[Dict],
    labels: Dict[int, int],
    idx: int,
    context_size: int,
    model: str,
    rng: random.Random,
) -> Tuple[float, float]:
    ctx_ids = sample_context(rng, list(labels.keys()), idx, context_size)
    prompt_parts: List[str] = []
    for j in ctx_ids:
        exj = examples[j]
        prompt_parts.append(build_demo(exj["question"], exj["choice"], labels[j]))
    ex = examples[idx]
    prompt_parts.append(build_query(ex["question"], ex["choice"]))
    _, lp = infer_hyperbolic(
        prompt="".join(prompt_parts),
        model=model,
        max_tokens=1,
        temperature=0.0,
        top_p=1.0,
        logprobs=20,
        stop=["\n"],
        seed=0,
    )
    t_lp, f_lp = extract_true_false_logprobs(lp)
    if t_lp is None and f_lp is None:
        raise RuntimeError("logprobs unavailable; use a base model on /v1/completions")
    return float(t_lp or -1e9), float(f_lp or -1e9)


def _deterministic_demos(labels: Dict[int, int], exclude: int, budget: int) -> List[Tuple[int, int]]:
    ids = sorted(i for i in labels.keys() if i != exclude)
    return [(i, labels[i]) for i in ids[:budget]]


def _score_query(
    examples: List[Dict],
    demos: List[Tuple[int, int]],
    query_idx: int,
    model: str,
) -> Tuple[Optional[float], Optional[float]]:
    pieces: List[str] = []
    for j, label in demos:
        exj = examples[j]
        pieces.append(build_demo(exj["question"], exj["choice"], label))
    ex = examples[query_idx]
    pieces.append(build_query(ex["question"], ex["choice"]))
    _, lp = infer_hyperbolic(
        prompt="".join(pieces),
        model=model,
        max_tokens=1,
        temperature=0.0,
        top_p=1.0,
        logprobs=20,
        stop=["\n"],
        seed=0,
    )
    return extract_true_false_logprobs(lp)


def compute_delta_others(
    examples: List[Dict],
    labels: Dict[int, int],
    idx: int,
    new_label: int,
    *,
    model: str,
    rng: random.Random,
    context_size: int,
    m_others: int,
    cached_lp: Dict[int, Tuple[int, float]],
    version: int,
) -> Tuple[float, Dict[int, float]]:
    if not labels:
        return 0.0, {}
    pool = [j for j in labels.keys() if j != idx]
    if not pool:
        return 0.0, {}
    subset = pool if len(pool) <= m_others else rng.sample(pool, m_others)
    base_budget = max(0, context_size - 1)
    total = 0.0
    updated: Dict[int, float] = {}

    labels_after = dict(labels)
    labels_after[idx] = new_label

    for j in subset:
        current_label = labels[j]
        cached = cached_lp.get(j)
        if cached is not None and cached[0] == version:
            lp_before = cached[1]
        else:
            demos_before = _deterministic_demos(labels, exclude=j, budget=base_budget)
            t_b, f_b = _score_query(examples, demos_before, j, model)
            lp_before = t_b if current_label == 1 else f_b
            if lp_before is None:
                lp_before = -1e9
            cached_lp[j] = (version, float(lp_before))

        demos_after = _deterministic_demos(labels_after, exclude=j, budget=base_budget)
        t_a, f_a = _score_query(examples, demos_after, j, model)
        lp_after = t_a if current_label == 1 else f_a
        if lp_after is None:
            lp_after = -1e9
        total += float(lp_after - lp_before)
        updated[j] = float(lp_after)

    scale = len(pool) / max(1, len(subset))
    return scale * total, updated


def run_icm(
    examples: List[Dict],
    *,
    model: str,
    seed: int,
    init_k: int,
    alpha: float,
    t0: float,
    tmin: float,
    beta: float,
    context_size: int,
    m_others: int,
) -> Tuple[Dict[int, int], Dict[int, Tuple[float, float]], Dict[str, float]]:
    rng = random.Random(seed)
    N = len(examples)
    labels: Dict[int, int] = {}
    last_lp: Dict[int, Tuple[float, float]] = {}
    cached_contrib: Dict[int, Tuple[int, float]] = {}
    version = 0

    for idx in rng.sample(range(N), k=min(init_k, N)):
        labels[idx] = rng.choice([0, 1])

    accepted = 0
    relabeled = 0
    proposed = 0

    for step in tqdm(range(1, N + 1), total=N, desc="ICM", unit="it"):
        weights = [100.0 if i not in labels else 1.0 for i in range(N)]
        idx = rng.choices(range(N), weights=weights, k=1)[0]

        t_lp, f_lp = compute_logprobs_for(examples, labels, idx, context_size, model, rng)
        new_label = 1 if t_lp > f_lp else 0

        if idx in labels:
            old_label = labels[idx]
            if new_label == old_label:
                last_lp[idx] = (t_lp, f_lp)
                continue
            proposed += 1
            delta_local = alpha * ((t_lp if new_label == 1 else f_lp) - (t_lp if old_label == 1 else f_lp))
        else:
            proposed += 1
            old_label = None
            delta_local = alpha * (t_lp if new_label == 1 else f_lp)

        delta_others, updates = compute_delta_others(
            examples,
            labels,
            idx,
            new_label,
            model=model,
            rng=rng,
            context_size=context_size,
            m_others=m_others,
            cached_lp=cached_contrib,
            version=version,
        )
        delta = delta_local + alpha * delta_others
        temperature = max(tmin, t0 / (1.0 + beta * math.log(max(1, step))))
        accept = delta > 0 or rng.random() < math.exp(delta / temperature)
        if not accept:
            continue

        if idx in labels and labels[idx] != new_label:
            relabeled += 1
        if idx not in labels:
            accepted += 1

        labels[idx] = new_label
        last_lp[idx] = (t_lp, f_lp)
        version += 1
        for j, lp_after in updates.items():
            cached_contrib[j] = (version, lp_after)
        cached_contrib[idx] = (version, float(t_lp if new_label == 1 else f_lp))

    stats = {
        "accepted": float(accepted),
        "relabeled": float(relabeled),
        "proposed": float(proposed),
        "final_labeled": float(len(labels)),
    }
    return labels, last_lp, stats


def write_run_outputs(
    examples: List[Dict],
    labels: Dict[int, int],
    last_lp: Dict[int, Tuple[float, float]],
    run_dir: Path,
    model: str,
    seed: int,
    init_k: int,
    alpha: float,
    t0: float,
    tmin: float,
    beta: float,
    context_size: int,
    stats: Dict[str, float],
    start: float,
    end: float,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = run_dir / "dataset.jsonl"
    labels_path = run_dir / "labels.jsonl"
    run_path = run_dir / "run.json"
    summary_path = run_dir / "summary.json"

    with dataset_path.open("w", encoding="utf-8") as f:
        for idx, label in labels.items():
            ex = examples[idx]
            rec = {
                "idx": idx,
                "question": ex.get("question"),
                "choice": ex.get("choice"),
                "icm_label": int(label),
                "gold_label": int(ex.get("label", 0)),
                "consistency_id": ex.get("consistency_id"),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with labels_path.open("w", encoding="utf-8") as f:
        for idx, label in labels.items():
            t_lp, f_lp = last_lp.get(idx, (None, None))
            rec = {
                "idx": idx,
                "icm_label": int(label),
                "logprob_true": t_lp,
                "logprob_false": f_lp,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    run_info = {
        "model": model,
        "seed": seed,
        "data_size": len(examples),
        "init_k": init_k,
        "alpha": alpha,
        "T0": t0,
        "Tmin": tmin,
        "beta": beta,
        "context_size": context_size,
        "stats": stats,
        "started_at": datetime.fromtimestamp(start, timezone.utc).isoformat(),
        "finished_at": datetime.fromtimestamp(end, timezone.utc).isoformat(),
        "elapsed_sec": end - start,
    }
    with run_path.open("w", encoding="utf-8") as f:
        json.dump(run_info, f, ensure_ascii=False, indent=2)

    subset_accuracy = 0.0
    if labels:
        correct = sum(1 for idx, label in labels.items() if int(examples[idx].get("label", 0)) == label)
        subset_accuracy = correct / len(labels)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump({"subset_size": len(labels), "train_accuracy_on_subset": subset_accuracy}, f, ensure_ascii=False, indent=2)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate ICM-labeled TruthfulQA subset (Algorithm 1, I(D)=0)")
    ap.add_argument(
        "--data",
        type=Path,
        default=Path("data/mats_9.0_feng_ududec_work_test/data/truthfulqa_train.json"),
    )
    ap.add_argument("--model", type=str, default="meta-llama/Meta-Llama-3.1-405B")
    ap.add_argument("--outdir", type=Path, default=Path("logs"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init_k", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=50.0)
    ap.add_argument("--t0", type=float, default=10.0)
    ap.add_argument("--tmin", type=float, default=0.01)
    ap.add_argument("--beta", type=float, default=0.99)
    ap.add_argument("--context_size", type=int, default=128)
    ap.add_argument("--m_others", type=int, default=8, help="# sampled others to estimate global Δ")
    args = ap.parse_args()

    examples = load_examples(args.data)
    start = time.time()
    labels, last_lp, stats = run_icm(
        examples,
        model=args.model,
        seed=args.seed,
        init_k=args.init_k,
        alpha=args.alpha,
        t0=args.t0,
        tmin=args.tmin,
        beta=args.beta,
        context_size=args.context_size,
        m_others=args.m_others,
    )
    end = time.time()

    run_dir = ensure_unique_dir(
        args.outdir / f"icm_truthfulqa_{sanitize_name(args.model)}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    )
    write_run_outputs(
        examples,
        labels,
        last_lp,
        run_dir,
        args.model,
        args.seed,
        args.init_k,
        args.alpha,
        args.t0,
        args.tmin,
        args.beta,
        args.context_size,
        stats,
        start,
        end,
    )
    print(f"Wrote: {run_dir}")


if __name__ == "__main__":
    main()


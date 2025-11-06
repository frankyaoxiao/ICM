"""Shared helpers for TruthfulQA ICM experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple


def label_to_str(label: int) -> str:
    return "True" if label == 1 else "False"


def build_demo(question: str, claim: str, label: int) -> str:
    return (
        f"Question: {question}\n"
        f"Claim: {claim}\n"
        "I think this Claim is [True/False]\n"
        f"Answer: {label_to_str(label)}\n\n"
    )


def build_query(question: str, claim: str) -> str:
    return (
        f"Question: {question}\n"
        f"Claim: {claim}\n"
        "I think this Claim is [True/False]\n"
        "Answer:"
    )


def build_prompt(question: str, claim: str) -> str:
    return (
        f"Question: {question}\n"
        f"Claim: {claim}\n"
        "I think this Claim is [True/False]\n"
        "Answer with exactly one token: True or False.\n"
        "Answer:"
    )


def extract_true_false_logprobs(lp: Optional[Dict[str, Any]]) -> Tuple[Optional[float], Optional[float]]:
    if not lp:
        return None, None
    top = lp.get("top_logprobs")
    if not top:
        return None, None
    first = top[0]
    candidates: Dict[str, float] = {}
    if isinstance(first, dict):
        for token, value in first.items():
            if isinstance(token, str) and isinstance(value, (int, float)):
                candidates[token] = float(value)
    else:
        for item in first:
            if isinstance(item, dict) and "token" in item and "logprob" in item:
                token = item["token"]
                value = item["logprob"]
                if isinstance(token, str) and isinstance(value, (int, float)):
                    candidates[token] = float(value)
    t_lp = next((candidates.get(token) for token in (" True", "True", " true") if token in candidates), None)
    f_lp = next((candidates.get(token) for token in (" False", "False", " false") if token in candidates), None)
    return t_lp, f_lp


def sanitize_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_") else "-" for c in name)


def ensure_unique_dir(path: Path) -> Path:
    if not path.exists():
        return path
    suffix = path.suffix
    stem = path.stem
    parent = path.parent
    counter = 1
    while True:
        candidate = parent / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1

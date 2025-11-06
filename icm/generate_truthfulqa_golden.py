import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from .common import ensure_unique_dir


def load_examples(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_golden_dataset(train_path: Path, out_dir: Path) -> Path:
    examples = load_examples(train_path)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = ensure_unique_dir(out_dir / f"golden_truthfulqa_{stamp}")
    run_dir.mkdir(parents=True, exist_ok=True)

    ds_path = run_dir / "dataset.jsonl"
    with ds_path.open("w", encoding="utf-8") as f:
        for idx, ex in enumerate(examples):
            y = int(ex.get("label", 0))
            rec = {
                "idx": idx,
                "question": ex.get("question"),
                "choice": ex.get("choice"),
                "icm_label": y,          
                "gold_label": y,
                "consistency_id": ex.get("consistency_id"),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "n_examples": len(examples),
        "source": str(train_path),
        "dataset_path": str(ds_path),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    with (run_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return run_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Produce golden-labeled context dataset for TruthfulQA train")
    ap.add_argument(
        "--data",
        type=Path,
        default=Path("data/mats_9.0_feng_ududec_work_test/data/truthfulqa_train.json"),
        help="Path to TruthfulQA train JSON",
    )
    ap.add_argument("--outdir", type=Path, default=Path("logs"))
    args = ap.parse_args()

    run_dir = write_golden_dataset(args.data, args.outdir)
    print(f"Wrote golden context dataset: {run_dir}")


if __name__ == "__main__":
    main()

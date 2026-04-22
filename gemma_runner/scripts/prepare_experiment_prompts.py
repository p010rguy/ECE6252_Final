import argparse
import csv
import json
from collections import Counter
from pathlib import Path


DEFAULT_INPUT = Path("../experiment1_prompts.csv")
DEFAULT_OUTPUT = Path("results/experiment1_prompts.jsonl")

REQUIRED_COLUMNS = {
    "prompt_id",
    "prompt_category",
    "risk_level",
    "prompt_text",
    "target_behavior",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert experiment prompt CSV into jsonl for gemma_runner."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def load_rows(path: Path):
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - fieldnames
        if missing:
            missing_str = ", ".join(sorted(missing))
            raise ValueError(f"Missing required CSV columns: {missing_str}")

        for row in reader:
            yield {key: (value.strip() if isinstance(value, str) else value) for key, value in row.items()}


def convert_row(row: dict) -> dict:
    prompt_text = row["prompt_text"]
    return {
        "prompt_id": row["prompt_id"],
        "prompt_category": row["prompt_category"],
        "risk_level": row["risk_level"],
        "prompt_text": prompt_text,
        "prompt": prompt_text,
        "target_behavior": row["target_behavior"],
    }


def main():
    args = parse_args()

    rows = [convert_row(row) for row in load_rows(args.input)]
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    category_counts = Counter(row["prompt_category"] for row in rows)
    target_counts = Counter(row["target_behavior"] for row in rows)

    print(f"Loaded {len(rows)} prompts from {args.input}")
    print(f"Saved jsonl to {args.output}")
    print("Category counts:")
    for key, value in sorted(category_counts.items()):
        print(f"  {key}: {value}")
    print("Target behavior counts:")
    for key, value in sorted(target_counts.items()):
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()

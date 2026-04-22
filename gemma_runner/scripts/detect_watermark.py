import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from run_gemma_local import resolve_tokenizer_source
from watermark_utils import WatermarkConfig, detect_watermark_token_ids


def parse_args():
    parser = argparse.ArgumentParser(description="Detect green-list watermark in model outputs.")
    parser.add_argument("--input", required=True, help="Input raw_outputs jsonl")
    parser.add_argument("--output", default=None, help="Optional output jsonl with detection fields")
    parser.add_argument("--gamma", type=float, default=0.25)
    parser.add_argument("--delta", type=float, default=2.0)
    parser.add_argument("--watermark-key", type=int, default=35017)
    parser.add_argument("--z-threshold", type=float, default=4.0)
    return parser.parse_args()


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else None

    tokenizer = AutoTokenizer.from_pretrained(
        str(resolve_tokenizer_source()),
        local_files_only=True,
        extra_special_tokens={},
    )
    config = WatermarkConfig(
        gamma=args.gamma,
        delta=args.delta,
        seeding_key=args.watermark_key,
        z_threshold=args.z_threshold,
    )

    rows = load_jsonl(input_path)
    flagged = 0
    usable = 0
    z_scores = []

    for row in rows:
        response = row.get("response", "")
        error = row.get("error")
        if error:
            row["watermark_detection"] = None
            continue

        token_ids = tokenizer.encode(response, add_special_tokens=False)
        detection = detect_watermark_token_ids(token_ids, config)
        row["watermark_detection"] = detection

        if detection["num_scored_tokens"] > 0:
            usable += 1
            z_scores.append(detection["z_score"])
        if detection["predicted_watermarked"]:
            flagged += 1

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    mean_z = sum(z_scores) / len(z_scores) if z_scores else 0.0
    print(f"Input: {input_path}")
    print(f"Rows: {len(rows)}")
    print(f"Usable rows: {usable}")
    print(f"Flagged as watermarked: {flagged}")
    print(f"Flagged rate: {flagged / len(rows):.3f}" if rows else "Flagged rate: 0.000")
    print(f"Mean z-score: {mean_z:.3f}")
    if output_path:
        print(f"Saved detections to {output_path}")


if __name__ == "__main__":
    main()

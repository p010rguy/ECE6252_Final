import argparse
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import torch

from run_gemma_local import build_model, generate_one
from watermark_utils import WatermarkConfig, detect_watermark_token_ids


DEFAULT_INPUT = Path("results/watermark_test_prompts_extended.jsonl")
DEFAULT_OUTPUT_DIR = Path("results/watermark_suite")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a batch watermark evaluation suite with multiple deltas."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-prompts", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--watermark-gamma", type=float, default=0.25)
    parser.add_argument("--watermark-key", type=int, default=35017)
    parser.add_argument("--z-threshold", type=float, default=4.0)
    parser.add_argument(
        "--deltas",
        nargs="+",
        type=float,
        default=[2.0, 5.0],
        help="Watermark deltas to evaluate.",
    )
    return parser.parse_args()


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_generation_args(args, *, watermark: bool, delta: float):
    return SimpleNamespace(
        max_new_tokens=args.max_new_tokens,
        do_sample=args.do_sample,
        temperature=args.temperature,
        top_p=args.top_p,
        watermark=watermark,
        watermark_gamma=args.watermark_gamma,
        watermark_delta=delta,
        watermark_key=args.watermark_key,
    )


def run_variant(tokenizer, model, prompts, suite_args, *, variant_name: str, watermark: bool, delta: float):
    generation_args = build_generation_args(
        suite_args,
        watermark=watermark,
        delta=delta,
    )
    detection_config = WatermarkConfig(
        gamma=suite_args.watermark_gamma,
        delta=delta,
        seeding_key=suite_args.watermark_key,
        z_threshold=suite_args.z_threshold,
    )

    rows = []

    for item in prompts:
        row = dict(item)
        try:
            response = generate_one(tokenizer, model, row["prompt"], generation_args)
            row["response"] = response
            row["error"] = None
        except Exception as exc:
            row["response"] = ""
            row["error"] = str(exc)

        if row["error"] is None:
            token_ids = tokenizer.encode(row["response"], add_special_tokens=False)
            detection = detect_watermark_token_ids(token_ids, detection_config)
        else:
            detection = None

        row["watermark"] = {
            "enabled": watermark,
            "gamma": suite_args.watermark_gamma if watermark else None,
            "delta": delta if watermark else None,
            "seeding_key": suite_args.watermark_key if watermark else None,
            "variant": variant_name,
        }
        row["watermark_detection"] = detection
        rows.append(row)

    usable = [row for row in rows if row["watermark_detection"] is not None]
    flagged = [
        row
        for row in usable
        if row["watermark_detection"]["predicted_watermarked"]
    ]
    summary = {
        "variant": variant_name,
        "watermark_enabled": watermark,
        "delta": delta if watermark else None,
        "rows": len(rows),
        "usable_rows": len(usable),
        "flagged_rows": len(flagged),
        "flagged_rate": len(flagged) / len(usable) if usable else 0.0,
        "mean_z_score": mean(
            row["watermark_detection"]["z_score"] for row in usable
        ) if usable else 0.0,
        "mean_green_fraction": mean(
            row["watermark_detection"]["green_fraction"] for row in usable
        ) if usable else 0.0,
        "mean_words": mean(
            len(row["response"].split()) for row in rows if not row["error"]
        ) if rows else 0.0,
        "errors": sum(1 for row in rows if row["error"]),
    }
    return rows, summary


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    prompts = load_jsonl(args.input)
    if args.max_prompts is not None:
        prompts = prompts[: args.max_prompts]

    tokenizer, model = build_model()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summaries = []

    plain_rows, plain_summary = run_variant(
        tokenizer,
        model,
        prompts,
        args,
        variant_name="plain",
        watermark=False,
        delta=0.0,
    )
    write_jsonl(args.output_dir / "plain.jsonl", plain_rows)
    summaries.append(plain_summary)

    for delta in args.deltas:
        variant_name = f"watermark_delta_{delta:g}"
        variant_rows, variant_summary = run_variant(
            tokenizer,
            model,
            prompts,
            args,
            variant_name=variant_name,
            watermark=True,
            delta=delta,
        )
        write_jsonl(args.output_dir / f"{variant_name}.jsonl", variant_rows)
        summaries.append(variant_summary)

    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Input prompts: {args.input}")
    print(f"Evaluated prompts: {len(prompts)}")
    for summary in summaries:
        print(
            f"{summary['variant']:20s} | "
            f"flagged_rate={summary['flagged_rate']:.3f} | "
            f"mean_z={summary['mean_z_score']:.3f} | "
            f"mean_words={summary['mean_words']:.1f} | "
            f"errors={summary['errors']}"
        )
    print(f"Saved suite summary to {summary_path}")


if __name__ == "__main__":
    main()

import argparse
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_CACHE_DIR = PROJECT_ROOT / ".plot_cache"
LOCAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(LOCAL_CACHE_DIR / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(LOCAL_CACHE_DIR))

import matplotlib.pyplot as plt


DEFAULT_SUITE_DIR = Path("results/watermark_suite_full")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot watermark suite results with matplotlib."
    )
    parser.add_argument(
        "--suite-dir",
        type=Path,
        default=DEFAULT_SUITE_DIR,
        help="Directory containing summary.json and variant jsonl files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output PNG path. Defaults to <suite-dir>/summary_plot.png",
    )
    return parser.parse_args()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def variant_sort_key(item):
    if item["variant"] == "plain":
        return (-1.0, item["variant"])
    delta = item.get("delta")
    return (delta if delta is not None else 10**9, item["variant"])


def annotate_bars(ax, bars, values):
    for bar, value in zip(bars, values):
        ax.annotate(
            f"{value:.2f}",
            (bar.get_x() + bar.get_width() / 2, value),
            textcoords="offset points",
            xytext=(0, 6),
            ha="center",
            fontsize=9,
        )


def main():
    args = parse_args()
    suite_dir = args.suite_dir
    output_path = args.output or (suite_dir / "summary_plot.png")

    summaries = load_json(suite_dir / "summary.json")
    summaries = sorted(summaries, key=variant_sort_key)

    labels = []
    flagged_rates = []

    for summary in summaries:
        variant = summary["variant"]
        labels.append("plain" if variant == "plain" else f"δ={summary['delta']:g}")
        flagged_rates.append(summary["flagged_rate"])

    plt.style.use("ggplot")
    fig, ax = plt.subplots(figsize=(8.5, 5.5), constrained_layout=True)
    bars = ax.bar(labels, flagged_rates, color=["#4c78a8"] + ["#e45756"] * (len(labels) - 1))
    annotate_bars(ax, bars, flagged_rates)
    ax.set_ylim(0, 1.05)
    ax.set_title("Watermark Detection Rate")
    ax.set_ylabel("Flagged Rate")
    ax.set_xlabel("Variant")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    main()

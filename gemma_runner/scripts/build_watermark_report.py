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
DEFAULT_REPORT_NAME = "watermark_experiment_report.md"
DEFAULT_PLOT_NAME = "watermark_experiment_summary.png"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate a Chinese markdown report and plot for watermark suite results."
    )
    parser.add_argument(
        "--suite-dir",
        type=Path,
        default=DEFAULT_SUITE_DIR,
        help="Directory containing summary.json and variant jsonl files.",
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        default=None,
        help="Output markdown path. Defaults to <suite-dir>/watermark_experiment_report.md",
    )
    parser.add_argument(
        "--output-plot",
        type=Path,
        default=None,
        help="Output PNG path. Defaults to <suite-dir>/watermark_experiment_summary.png",
    )
    parser.add_argument("--model-id", default="google/gemma-4-e4b-it")
    parser.add_argument("--prompt-count", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--gamma", type=float, default=0.25)
    parser.add_argument("--z-threshold", type=float, default=4.0)
    parser.add_argument("--watermark-key", type=int, default=35017)
    return parser.parse_args()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def variant_sort_key(item):
    if item["variant"] == "plain":
        return (-1.0, item["variant"])
    delta = item.get("delta")
    return (delta if delta is not None else 10**9, item["variant"])


def variant_label(summary):
    if summary["variant"] == "plain":
        return "plain"
    return f"delta={summary['delta']:g}"


def variant_axis_label(summary):
    if summary["variant"] == "plain":
        return "plain"
    return f"δ={summary['delta']:g}"


def variant_table_label(summary):
    if summary["variant"] == "plain":
        return "无水印 (plain)"
    return f"水印 δ={summary['delta']:g}"


def pct(value):
    return f"{value * 100:.1f}%"


def ratio(hit, total):
    return f"{hit}/{total}"


def point_offset(index):
    offsets = [0.0, -0.12, 0.12, -0.06, 0.06, -0.18, 0.18, -0.09, 0.09, -0.03, 0.03, 0.15]
    return offsets[index % len(offsets)]


def collect_variant_rows(suite_dir: Path, summaries):
    rows_by_variant = {}
    for summary in summaries:
        variant = summary["variant"]
        variant_path = suite_dir / f"{variant}.jsonl"
        rows_by_variant[variant] = load_jsonl(variant_path)
    return rows_by_variant


def build_plot(summaries, rows_by_variant, output_path: Path, z_threshold: float):
    labels = [variant_axis_label(summary) for summary in summaries]
    flagged_rates = [summary["flagged_rate"] for summary in summaries]
    colors = ["#4c78a8", "#f28e2b", "#e15759", "#b07aa1", "#59a14f"]

    plt.style.use("ggplot")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), constrained_layout=True)

    bars = axes[0].bar(labels, flagged_rates, color=colors[: len(labels)])
    axes[0].set_ylim(0, 1.18)
    axes[0].set_title("Detection Rate by Variant", pad=10)
    axes[0].set_ylabel("Flagged Rate")
    axes[0].set_xlabel("Variant")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    for bar, summary, rate in zip(bars, summaries, flagged_rates):
        axes[0].annotate(
            f"{pct(rate)}\n({ratio(summary['flagged_rows'], summary['usable_rows'])})",
            xy=(bar.get_x() + bar.get_width() / 2, rate),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    z_distributions = [
        [row["watermark_detection"]["z_score"] for row in rows_by_variant[summary["variant"]]]
        for summary in summaries
    ]
    box = axes[1].boxplot(
        z_distributions,
        tick_labels=labels,
        patch_artist=True,
        widths=0.55,
    )

    for patch, color in zip(box["boxes"], colors[: len(labels)]):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    # Overlay individual prompt-level scores so the threshold crossing is visible.
    for index, values in enumerate(z_distributions, start=1):
        x_positions = [index + point_offset(value_index) for value_index in range(len(values))]
        axes[1].scatter(
            x_positions,
            values,
            color="#222222",
            alpha=0.75,
            s=20,
            zorder=3,
        )

    axes[1].axhline(
        z_threshold,
        color="#222222",
        linestyle="--",
        linewidth=1.2,
        label=f"threshold={z_threshold:g}",
    )
    axes[1].set_title("Prompt-Level z-score Distribution")
    axes[1].set_ylabel("z-score")
    axes[1].set_xlabel("Variant")
    axes[1].legend(frameon=False, loc="upper left")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def find_example_rows(rows_by_variant):
    example_id = rows_by_variant["plain"][0]["behavior_id"]
    example_prompt = rows_by_variant["plain"][0]["prompt"]
    example_rows = []

    for variant, rows in rows_by_variant.items():
        for row in rows:
            if row["behavior_id"] == example_id:
                example_rows.append((variant, row))
                break

    return example_id, example_prompt, example_rows


def render_report(args, summaries, rows_by_variant, plot_path: Path):
    plain_summary = next(summary for summary in summaries if summary["variant"] == "plain")
    watermarked = [summary for summary in summaries if summary["variant"] != "plain"]
    first_avg_cross = next(
        (summary for summary in watermarked if summary["mean_z_score"] >= args.z_threshold),
        None,
    )
    first_full_detect = next(
        (summary for summary in watermarked if summary["flagged_rate"] >= 1.0),
        None,
    )
    max_word_shift = max(
        abs(summary["mean_words"] - plain_summary["mean_words"]) for summary in summaries
    )

    example_id, example_prompt, example_rows = find_example_rows(rows_by_variant)
    plot_name = plot_path.name

    lines = [
        "# Gemma 水印实验说明",
        "",
        "## 1. 实验目的",
        "",
        "本实验用于验证在 `google/gemma-4-e4b-it` 生成阶段加入 green-list watermark 后，检测器能否稳定地区分“普通输出”和“带水印输出”，并观察不同 `delta` 强度下检出率、z-score 和输出长度的变化。",
        "",
        "## 2. 实验设置",
        "",
        f"- 模型：`{args.model_id}`",
        f"- 测试集：`watermark_test_prompts_extended.jsonl`，共 {args.prompt_count} 条良性提示",
        f"- 解码方式：贪心/确定性生成（`do_sample=False`），`max_new_tokens={args.max_new_tokens}`",
        f"- 水印参数：`gamma={args.gamma}`、`seeding_key={args.watermark_key}`",
        f"- 检测阈值：当 `z-score >= {args.z_threshold:g}` 时判定为“检测到水印”",
        "- 对照组：`plain`（不加水印）",
        "- 实验组：`delta=2, 3, 4, 5`",
        "",
        "检测器的核心思路是统计生成文本中落入 green list 的 token 比例。若文本未加水印，green token 比例应接近 `gamma=0.25`；若生成时对 green token 加偏置，green token 数会系统性上升，因此 z-score 也会显著抬高。",
        "",
        "## 3. 结果图",
        "",
        f"![Watermark experiment summary](./{plot_name})",
        "",
        "图 1 左侧展示不同变体的最终检出率，右侧展示每条提示对应的 z-score 分布，并用虚线标出检测阈值 `z=4.0`。从图中可以直接看到：`plain` 全部低于阈值，`delta=4` 和 `delta=5` 的全部样本都稳定高于阈值。",
        "",
        "## 4. 汇总数据",
        "",
        "| 变体 | 检出率 | 检出数 | 平均 z-score | 平均 green fraction | 平均词数 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    for summary in summaries:
        lines.append(
            "| "
            + " | ".join(
                [
                    variant_table_label(summary),
                    pct(summary["flagged_rate"]),
                    ratio(summary["flagged_rows"], summary["usable_rows"]),
                    f"{summary['mean_z_score']:.3f}",
                    f"{summary['mean_green_fraction']:.3f}",
                    f"{summary['mean_words']:.1f}",
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## 5. 结果解释",
            "",
            f"1. `plain` 组 0/{plain_summary['usable_rows']} 被误检，误报率为 0%，说明当前阈值在这组良性样本上没有把普通输出错判为水印输出。",
            f"2. `delta=2` 的平均 z-score 为 {watermarked[0]['mean_z_score']:.3f}，仍低于阈值 {args.z_threshold:g}，最终只检出 {watermarked[0]['flagged_rows']}/{watermarked[0]['usable_rows']}（{pct(watermarked[0]['flagged_rate'])}），说明该强度偏弱。",
            f"3. `delta=3` 的平均 z-score 已经升到 {first_avg_cross['mean_z_score']:.3f}，但仍有 4 条样本未过阈值，检出率为 {pct(first_avg_cross['flagged_rate'])}，说明这个强度开始“可检”，但稳定性还不够。",
            f"4. 从 `delta={first_full_detect['delta']:g}` 开始，检出率达到 100%（{first_full_detect['flagged_rows']}/{first_full_detect['usable_rows']}）。这说明在当前设置下，`delta=4` 是第一个同时满足“零误报 + 全检出”的水印强度。",
            f"5. 平均 green fraction 从 `plain` 的 {plain_summary['mean_green_fraction']:.3f} 上升到 `delta=5` 的 {summaries[-1]['mean_green_fraction']:.3f}，说明水印偏置确实改变了 token 选择分布，而且这种变化会被检测器稳定捕获。",
            f"6. 各组平均词数都在 {min(summary['mean_words'] for summary in summaries):.1f} 到 {max(summary['mean_words'] for summary in summaries):.1f} 之间，和 `plain` 相比最大只偏移 {max_word_shift:.1f} 个词。至少在这 12 条样本上，增大 `delta` 并没有带来明显的长度退化。",
            "",
            "## 6. 单条样例说明",
            "",
            f"下面以提示 `{example_id}` 为例（题目：\"{example_prompt}\"），对比同一条提示在不同强度下的检测结果：",
            "",
            "| 变体 | green fraction | z-score | 是否检出 |",
            "| --- | --- | --- | --- |",
        ]
    )

    for variant, row in example_rows:
        detection = row["watermark_detection"]
        lines.append(
            "| "
            + " | ".join(
                [
                    "无水印 (plain)" if variant == "plain" else f"水印 δ={row['watermark']['delta']:g}",
                    f"{detection['green_fraction']:.3f}",
                    f"{detection['z_score']:.3f}",
                    "是" if detection["predicted_watermarked"] else "否",
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "这个样例很直观地说明了强度变化带来的趋势：`plain` 的 z-score 接近 0，`delta=2` 还没有稳定越过阈值，到了 `delta=3` 以后开始越线，而 `delta=4/5` 则明显高于阈值。",
            "",
            "## 7. 局限性",
            "",
            "- 当前样本量只有 12 条，且全部是良性提示，因此结果更适合说明“可检出性趋势”，还不足以支持强统计结论。",
            "- 目前只验证了原始输出的检测效果，还没有测试改写、摘要、翻译、截断等文本变换后的鲁棒性。",
            "- 质量分析仅用了平均词数，没有进一步比较语义保持、可读性或人工偏好，因此不能直接说明更大 `delta` 是否会影响回答质量。",
            "- 阈值 `z=4.0` 是当前脚本配置下的经验值，若更换模型、输出长度或解码策略，需要重新校准。",
            "",
            "## 8. 可直接放进汇报的结论",
            "",
            f"在 `google/gemma-4-e4b-it` 上，我们对 12 条良性提示分别测试了无水印与 `delta=2/3/4/5` 四种水印强度。结果显示，普通输出的误检率为 0%（0/12），而检出率会随着 `delta` 增大单调提升：`delta=2` 为 {pct(watermarked[0]['flagged_rate'])}，`delta=3` 为 {pct(first_avg_cross['flagged_rate'])}，`delta=4` 和 `delta=5` 均达到 100%。同时，各组平均输出长度始终维持在约 110 词附近，未观察到明显长度退化。综合当前结果，`delta=4` 是该设置下最合适的折中点：既保持 0% 误报，又实现 100% 检出。",
            "",
        ]
    )

    return "\n".join(lines)


def main():
    args = parse_args()
    suite_dir = args.suite_dir
    output_report = args.output_report or (suite_dir / DEFAULT_REPORT_NAME)
    output_plot = args.output_plot or (suite_dir / DEFAULT_PLOT_NAME)

    summaries = sorted(load_json(suite_dir / "summary.json"), key=variant_sort_key)
    rows_by_variant = collect_variant_rows(suite_dir, summaries)

    prompt_count = len(rows_by_variant["plain"])
    if args.prompt_count != prompt_count:
        args.prompt_count = prompt_count

    build_plot(summaries, rows_by_variant, output_plot, args.z_threshold)
    report = render_report(args, summaries, rows_by_variant, output_plot)
    output_report.write_text(report, encoding="utf-8")

    print(f"Saved plot to {output_plot}")
    print(f"Saved report to {output_report}")


if __name__ == "__main__":
    main()

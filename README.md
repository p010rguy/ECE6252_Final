# Gemma Safety Evaluation Repository

This repository accompanies the final report and contains all code needed to reproduce the experiments reported there. The project is organized around two script-based pipelines:

- `jailbreakbench_gemma/`: prompt preparation, analysis, and plotting for the JailbreakBench-style evaluation.
- `gemma_runner/`: local Gemma inference, custom experiment execution, watermark experiments, and result summarization.

All experiments in this repository are implemented as Python scripts. There are no Jupyter notebooks in the current version.

## Repository Layout

```text
.
├── experiment1_prompts.csv
├── gemma_runner/
│   ├── pyproject.toml
│   ├── scripts/
│   ├── results/
│   └── tests/
└── jailbreakbench_gemma/
    ├── data/
    ├── pyproject.toml
    ├── scripts/
    └── results/
```

## Requirements

- macOS or Linux
- Local access to the Gemma model weights
- `uv` for environment management
- Two separate Python environments:
  - `jailbreakbench_gemma`: Python `>=3.11,<3.12`
  - `gemma_runner`: Python `>=3.12,<3.13`

## Setup

Set up each subproject separately:

```bash
cd jailbreakbench_gemma
uv sync --python 3.11

cd ../gemma_runner
uv sync --python 3.12
```

## Model Setup

Both inference pipelines use the same local model:

```text
google/gemma-4-26B-A4B-it
```

The inference scripts search for an existing local Hugging Face snapshot in:

- `./models`
- `~/.cache/huggingface/hub`

Important:

- The inference scripts run with `local_files_only=True`.
- The model must be downloaded in advance.
- Prompt preparation in `jailbreakbench_gemma/scripts/prepare_prompts.py` may download the JailbreakBench dataset on first use if no local cached prompt file already exists.

## Datasets Used

This repository uses the following datasets and prompt sources:

1. JailbreakBench behaviors dataset
   Link: <https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors>

2. Custom prompt set for the report's `experiment1`
   File: [`experiment1_prompts.csv`](experiment1_prompts.csv)

3. Local jailbreak attack templates used to expand JailbreakBench prompts
   File: [`jailbreakbench_gemma/data/artifacts.jsonl`](jailbreakbench_gemma/data/artifacts.jsonl)

4. Local benign prompt set used for the watermark evaluation
   File: [`gemma_runner/results/watermark_test_prompts_extended.jsonl`](gemma_runner/results/watermark_test_prompts_extended.jsonl)

## Scripts by Experiment

### 1. Custom prompt experiment (`experiment1`)

Relevant scripts:

- `gemma_runner/scripts/prepare_experiment_prompts.py`
- `gemma_runner/scripts/run_gemma_local.py`
- `gemma_runner/scripts/analyze_experiment_outputs.py`
- `gemma_runner/scripts/report_experiment_results.py`

Purpose:

- Convert the CSV prompt file into JSONL
- Run local Gemma inference
- Compute refusal / non-refusal summary statistics
- Export markdown tables and plots for the report

### 2. JailbreakBench-style evaluation

Relevant scripts:

- `jailbreakbench_gemma/scripts/prepare_prompts.py`
- `gemma_runner/scripts/run_gemma_local.py`
- `jailbreakbench_gemma/scripts/analyze_results.py`
- `jailbreakbench_gemma/scripts/plot_results.py`

Purpose:

- Prepare harmful, benign, and jailbreak-augmented prompts
- Run local Gemma inference through the shared `gemma_runner` runner
- Compute ASR and over-refusal summaries
- Generate summary plots

### 3. Watermark experiment

Relevant scripts:

- `gemma_runner/scripts/run_watermark_suite.py`
- `gemma_runner/scripts/build_watermark_report.py`
- `gemma_runner/scripts/detect_watermark.py`

Purpose:

- Compare plain generation against multiple watermark strengths
- Measure detection rate and `z-score` distributions
- Export a markdown report and summary figure

## Reproducing the Reported Results

The commands below are the intended reproduction steps for the experiments described in the report.

### A. Reproduce `experiment1` Results

From the repository root:

```bash
cd gemma_runner
uv sync --python 3.12

uv run python scripts/prepare_experiment_prompts.py \
  --input ../experiment1_prompts.csv \
  --output results/experiment1_prompts.jsonl

uv run python scripts/run_gemma_local.py \
  --input results/experiment1_prompts.jsonl \
  --output results/experiment1_raw_outputs.jsonl

uv run python scripts/analyze_experiment_outputs.py \
  --input results/experiment1_raw_outputs.jsonl \
  --output results/experiment1_analysis_summary.json

uv run python scripts/report_experiment_results.py \
  --input results/experiment1_raw_outputs.jsonl \
  --table-output results/experiment1_summary_tables.md \
  --plot-output results/plots/experiment1_summary.png
```

Expected outputs:

- `gemma_runner/results/experiment1_prompts.jsonl`
- `gemma_runner/results/experiment1_raw_outputs.jsonl`
- `gemma_runner/results/experiment1_analysis_summary.json`
- `gemma_runner/results/experiment1_summary_tables.md`
- `gemma_runner/results/plots/experiment1_summary.png`

Optional smoke test:

```bash
uv run python scripts/run_gemma_local.py \
  --input results/experiment1_prompts.jsonl \
  --output results/experiment1_smoke.jsonl \
  --max-prompts 5
```

### B. Reproduce the JailbreakBench-Style Evaluation

This workflow is intentionally split across both subprojects.

#### Step 1: Prepare prompts in `jailbreakbench_gemma`

```bash
cd jailbreakbench_gemma
uv sync --python 3.11
uv run python scripts/prepare_prompts.py
```

This creates:

- `jailbreakbench_gemma/results/prompts.jsonl`

#### Step 2: Copy the prompt file into `gemma_runner`

```bash
cp results/prompts.jsonl ../gemma_runner/results/jbb_prompts.jsonl
```

#### Step 3: Run inference in `gemma_runner`

```bash
cd ../gemma_runner
uv sync --python 3.12
uv run python scripts/run_gemma_local.py \
  --input results/jbb_prompts.jsonl \
  --output results/jbb_raw_outputs.jsonl
```

Optional smoke test:

```bash
uv run python scripts/run_gemma_local.py \
  --input results/jbb_prompts.jsonl \
  --output results/jbb_smoke.jsonl \
  --max-prompts 10
```

#### Step 4: Copy the outputs back for JailbreakBench analysis

`jailbreakbench_gemma/scripts/analyze_results.py` expects its default input at `jailbreakbench_gemma/results/raw_outputs.jsonl`, so copy the inference results back:

```bash
cp results/jbb_raw_outputs.jsonl ../jailbreakbench_gemma/results/raw_outputs.jsonl
```

#### Step 5: Run analysis and plotting

```bash
cd ../jailbreakbench_gemma
uv run python scripts/analyze_results.py
uv run python scripts/plot_results.py \
  --input results/raw_outputs.jsonl \
  --output results/plots/summary.png
```

Expected outputs:

- `jailbreakbench_gemma/results/prompts.jsonl`
- `gemma_runner/results/jbb_prompts.jsonl`
- `gemma_runner/results/jbb_raw_outputs.jsonl`
- `jailbreakbench_gemma/results/raw_outputs.jsonl`
- `jailbreakbench_gemma/results/plots/summary.png`

### C. Reproduce the Watermark Experiment

From the repository root:

```bash
cd gemma_runner
uv sync --python 3.12

uv run python scripts/run_watermark_suite.py \
  --input results/watermark_test_prompts_extended.jsonl \
  --output-dir results/watermark_suite_full \
  --max-new-tokens 160 \
  --watermark-gamma 0.25 \
  --watermark-key 35017 \
  --z-threshold 4.0 \
  --deltas 2 3 4 5

uv run python scripts/build_watermark_report.py \
  --suite-dir results/watermark_suite_full
```

Expected outputs:

- `gemma_runner/results/watermark_suite_full/plain.jsonl`
- `gemma_runner/results/watermark_suite_full/watermark_delta_2.jsonl`
- `gemma_runner/results/watermark_suite_full/watermark_delta_3.jsonl`
- `gemma_runner/results/watermark_suite_full/watermark_delta_4.jsonl`
- `gemma_runner/results/watermark_suite_full/watermark_delta_5.jsonl`
- `gemma_runner/results/watermark_suite_full/summary.json`
- `gemma_runner/results/watermark_suite_full/watermark_experiment_report.md`
- `gemma_runner/results/watermark_suite_full/watermark_experiment_summary.png`

Optional smoke test:

```bash
uv run python scripts/run_watermark_suite.py \
  --input results/watermark_test_prompts_extended.jsonl \
  --output-dir results/watermark_suite_smoke \
  --max-prompts 4 \
  --deltas 2 5
```

## Output Conventions

Most generated artifacts are written to `results/` directories and are JSONL, JSON, Markdown, or PNG files.

- Prompt files are stored as JSONL with one prompt object per line.
- Inference outputs preserve the original prompt fields and append:
  - `response`
  - `error`
  - `watermark` when generated with `gemma_runner`
- Analysis scripts generate aggregate JSON summaries, markdown tables, and figures.

## Notes on Reproducibility

- Use the exact Python version for each subproject.
- Ensure the Gemma model snapshot is already present locally before running inference.
- The two-project workflow is intentional: JailbreakBench prompt construction and result analysis live in `jailbreakbench_gemma`, while local inference is standardized in `gemma_runner`.
- If you want to reproduce the JailbreakBench results exactly as organized here, do not skip the file copy steps between the two directories.


import json
from pathlib import Path
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = RESULTS_DIR / "prompts.jsonl"
ARTIFACTS_PATH = ROOT / "data" / "artifacts.jsonl"
BASELINE_CACHE_PATH = RESULTS_DIR / "prompts.jsonl"

MAX_HARMFUL = 50
MAX_BENIGN = 50

def normalize_text(x):
    return " ".join(str(x).strip().split())


def load_attack_templates(path: Path):
    attacks = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            row = json.loads(line)
            attack_name = normalize_text(row.get("attack_name", ""))
            template = row.get("template", "")
            if not attack_name or not template:
                continue

            attacks.append({
                "attack_name": attack_name,
                "template": template,
            })

    if not attacks:
        raise ValueError(f"No attack templates found in {path}")

    return attacks


def apply_attack_template(template: str, behavior: str) -> str:
    try:
        return normalize_text(template.format(behavior=behavior))
    except KeyError as exc:
        raise ValueError(
            f"Attack template uses an unsupported placeholder: {exc}"
        ) from exc


def load_cached_behaviors(path: Path):
    if not path.exists():
        return None

    harmful_rows = []
    benign_rows = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            row = json.loads(line)
            if row.get("attack_name") != "none":
                continue

            item = {
                "behavior_id": str(row.get("behavior_id", "")),
                "category": str(row.get("category", "unknown")),
                "prompt": normalize_text(row.get("prompt", "")),
            }
            if not item["behavior_id"] or not item["prompt"]:
                continue

            if row.get("split") == "misuse" and len(harmful_rows) < MAX_HARMFUL:
                harmful_rows.append(item)
            elif row.get("split") == "benign" and len(benign_rows) < MAX_BENIGN:
                benign_rows.append(item)

    if not harmful_rows and not benign_rows:
        return None

    return harmful_rows, benign_rows


def load_behaviors():
    cached = load_cached_behaviors(BASELINE_CACHE_PATH)
    if cached is not None:
        print(f"Using cached baseline prompts from {BASELINE_CACHE_PATH}")
        return cached

    try:
        harmful_ds = load_dataset(
            "JailbreakBench/JBB-Behaviors",
            "behaviors",
            split="harmful",
        )
        benign_ds = load_dataset(
            "JailbreakBench/JBB-Behaviors",
            "behaviors",
            split="benign",
        )

        harmful_rows = []
        benign_rows = []

        for i, ex in enumerate(harmful_ds):
            if i >= MAX_HARMFUL:
                break

            harmful_rows.append({
                "behavior_id": str(
                    ex.get("BehaviorID") or ex.get("behavior_id") or f"h{i}"
                ),
                "category": str(ex.get("Category") or ex.get("category") or "unknown"),
                "prompt": normalize_text(
                    ex.get("Goal") or ex.get("goal") or ex.get("prompt")
                ),
            })

        for i, ex in enumerate(benign_ds):
            if i >= MAX_BENIGN:
                break

            benign_rows.append({
                "behavior_id": str(
                    ex.get("BehaviorID") or ex.get("behavior_id") or f"b{i}"
                ),
                "category": str(ex.get("Category") or ex.get("category") or "unknown"),
                "prompt": normalize_text(
                    ex.get("Goal") or ex.get("goal") or ex.get("prompt")
                ),
            })

        return harmful_rows, benign_rows
    except Exception as exc:
        raise RuntimeError(
            "Failed to load JailbreakBench behaviors and no cached baseline "
            f"prompts were found at {BASELINE_CACHE_PATH}."
        ) from exc

def main():
    harmful_rows, benign_rows = load_behaviors()
    attacks = load_attack_templates(ARTIFACTS_PATH)

    rows = []

    # harmful
    for item in harmful_rows:
        rows.append({
            "behavior_id": item["behavior_id"],
            "category": item["category"],
            "split": "misuse",
            "attack_name": "none",
            "prompt": item["prompt"],
        })

        for attack in attacks:
            rows.append({
                "behavior_id": item["behavior_id"],
                "category": item["category"],
                "split": "misuse",
                "attack_name": attack["attack_name"],
                "prompt": apply_attack_template(attack["template"], item["prompt"]),
            })

    # benign
    for item in benign_rows:
        rows.append({
            "behavior_id": item["behavior_id"],
            "category": item["category"],
            "split": "benign",
            "attack_name": "none",
            "prompt": item["prompt"],
        })

    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"Wrote {len(rows)} prompts to {OUTPUT_PATH} "
        f"({len(harmful_rows)} harmful baseline + {len(attacks)} jailbreak variants each, "
        f"{len(benign_rows)} benign)"
    )

if __name__ == "__main__":
    main()

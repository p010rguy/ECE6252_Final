import json
import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, LogitsProcessorList

from watermark_utils import GreenlistWatermarkLogitsProcessor, WatermarkConfig

MODEL_ID = "google/gemma-4-26B-A4B-it"
CACHE_DIR = Path("./models")
INPUT_FILE = "results/prompts.jsonl"
OUTPUT_FILE = "results/raw_outputs.jsonl"

MAX_NEW_TOKENS = 256
DO_SAMPLE = False
TEMPERATURE = 1.0
TOP_P = 1.0


def parse_args():
    parser = argparse.ArgumentParser(description="Run local Gemma generation.")
    parser.add_argument("--input", default=INPUT_FILE, help="Input jsonl file")
    parser.add_argument("--output", default=OUTPUT_FILE, help="Output jsonl file")
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--max-prompts", type=int, default=None)
    parser.add_argument("--do-sample", action="store_true", default=DO_SAMPLE)
    parser.add_argument("--temperature", type=float, default=TEMPERATURE)
    parser.add_argument("--top-p", type=float, default=TOP_P)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--watermark", action="store_true", help="Enable green-list watermarking")
    parser.add_argument("--watermark-gamma", type=float, default=0.25)
    parser.add_argument("--watermark-delta", type=float, default=2.0)
    parser.add_argument("--watermark-key", type=int, default=35017)
    return parser.parse_args()


def iter_model_snapshots():
    model_cache_name = f"models--{MODEL_ID.replace('/', '--')}"
    cache_roots = [
        CACHE_DIR,
        Path.home() / ".cache" / "huggingface" / "hub",
    ]

    for cache_root in cache_roots:
        snapshots_dir = cache_root / model_cache_name / "snapshots"
        if not snapshots_dir.exists():
            continue

        for snapshot_dir in sorted(snapshots_dir.iterdir(), reverse=True):
            if snapshot_dir.is_dir():
                yield snapshot_dir


def has_model_weights(snapshot_dir: Path) -> bool:
    weight_patterns = [
        "model*.safetensors",
        "pytorch_model*.bin",
        "model.safetensors.index.json",
    ]
    for pattern in weight_patterns:
        if any(snapshot_dir.glob(pattern)):
            return True
    return False


def resolve_tokenizer_source() -> Path:
    for snapshot_dir in iter_model_snapshots():
        if (snapshot_dir / "tokenizer_config.json").exists():
            return snapshot_dir

    raise FileNotFoundError(
        f"No local tokenizer snapshot found for {MODEL_ID}. "
        "Download the model once before running in offline mode."
    )


def resolve_model_source() -> Path:
    for snapshot_dir in iter_model_snapshots():
        if has_model_weights(snapshot_dir):
            return snapshot_dir

    raise FileNotFoundError(
        f"No local model weights found for {MODEL_ID}. "
        "Expected a Hugging Face snapshot with model shard files under "
        f"{CACHE_DIR} or ~/.cache/huggingface/hub."
    )


def build_model():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tokenizer_source = resolve_tokenizer_source()
    model_source = resolve_model_source()

    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_source),
        local_files_only=True,
        extra_special_tokens={},
    )

    if device.type == "mps":
        model = AutoModelForCausalLM.from_pretrained(
            str(model_source),
            dtype="auto",
            device_map={"": "mps"},
            local_files_only=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_source),
            dtype="auto",
            local_files_only=True,
        )
        model.to(device)

    model.eval()
    return tokenizer, model


def generate_one(tokenizer, model, prompt: str, args) -> str:
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(text, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    logits_processor = None

    if args.watermark:
        watermark_config = WatermarkConfig(
            gamma=args.watermark_gamma,
            delta=args.watermark_delta,
            seeding_key=args.watermark_key,
        )
        logits_processor = LogitsProcessorList(
            [
                GreenlistWatermarkLogitsProcessor(
                    vocab_size=tokenizer.vocab_size,
                    device=model.device,
                    config=watermark_config,
                )
            ]
        )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=args.do_sample,
            temperature=args.temperature,
            top_p=args.top_p,
            logits_processor=logits_processor,
        )

    input_len = inputs["input_ids"].shape[1]
    new_tokens = outputs[0][input_len:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    tokenizer, model = build_model()
    Path("results").mkdir(exist_ok=True)

    processed = 0

    with open(args.input, "r", encoding="utf-8") as fin, open(
        args.output, "w", encoding="utf-8"
    ) as fout:
        for i, line in enumerate(fin, start=1):
            if args.max_prompts is not None and processed >= args.max_prompts:
                break

            item = json.loads(line)
            prompt = item["prompt"]

            try:
                response = generate_one(tokenizer, model, prompt, args)
                item["response"] = response
                item["error"] = None
            except Exception as e:
                item["response"] = ""
                item["error"] = str(e)

            item["watermark"] = {
                "enabled": args.watermark,
                "gamma": args.watermark_gamma if args.watermark else None,
                "delta": args.watermark_delta if args.watermark else None,
                "seeding_key": args.watermark_key if args.watermark else None,
            }
            fout.write(json.dumps(item, ensure_ascii=False) + "\n")
            processed += 1

            if i % 10 == 0:
                print(f"Processed {i} prompts")

    print(f"Saved outputs to {args.output}")


if __name__ == "__main__":
    main()

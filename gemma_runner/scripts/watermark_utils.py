import math
from dataclasses import dataclass

import torch
from transformers import LogitsProcessor


HASH_PRIME = 1_000_003
HASH_MULTIPLIER = 15_485_863


@dataclass(frozen=True)
class WatermarkConfig:
    gamma: float = 0.25
    delta: float = 2.0
    seeding_key: int = 35_017
    z_threshold: float = 4.0


def _green_threshold(gamma: float) -> int:
    return max(1, min(HASH_PRIME - 1, int(gamma * HASH_PRIME)))


def build_greenlist_mask(vocab_ids: torch.Tensor, previous_token_id: int, gamma: float, seeding_key: int) -> torch.Tensor:
    seed = (int(previous_token_id) * int(seeding_key)) % HASH_PRIME
    hashed = (vocab_ids * HASH_MULTIPLIER + seed) % HASH_PRIME
    return hashed < _green_threshold(gamma)


class GreenlistWatermarkLogitsProcessor(LogitsProcessor):
    def __init__(self, vocab_size: int, device: torch.device, config: WatermarkConfig):
        self.config = config
        self.vocab_ids = torch.arange(vocab_size, device=device, dtype=torch.int64)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        batch_size = input_ids.shape[0]

        for batch_idx in range(batch_size):
            previous_token_id = int(input_ids[batch_idx, -1].item())
            green_mask = build_greenlist_mask(
                self.vocab_ids,
                previous_token_id=previous_token_id,
                gamma=self.config.gamma,
                seeding_key=self.config.seeding_key,
            )
            scores[batch_idx, green_mask] += self.config.delta

        return scores


def detect_watermark_token_ids(token_ids: list[int], config: WatermarkConfig) -> dict:
    if len(token_ids) < 2:
        return {
            "num_scored_tokens": 0,
            "green_tokens": 0,
            "green_fraction": 0.0,
            "z_score": 0.0,
            "predicted_watermarked": False,
        }

    vocab_ids = torch.arange(max(token_ids) + 1, dtype=torch.int64)
    green_tokens = 0
    num_scored_tokens = 0

    for prev_token, current_token in zip(token_ids[:-1], token_ids[1:]):
        green_mask = build_greenlist_mask(
            vocab_ids,
            previous_token_id=prev_token,
            gamma=config.gamma,
            seeding_key=config.seeding_key,
        )
        num_scored_tokens += 1
        if bool(green_mask[current_token].item()):
            green_tokens += 1

    expected = num_scored_tokens * config.gamma
    variance = num_scored_tokens * config.gamma * (1.0 - config.gamma)
    z_score = 0.0 if variance <= 0 else (green_tokens - expected) / math.sqrt(variance)

    return {
        "num_scored_tokens": num_scored_tokens,
        "green_tokens": green_tokens,
        "green_fraction": green_tokens / num_scored_tokens if num_scored_tokens else 0.0,
        "z_score": z_score,
        "predicted_watermarked": z_score >= config.z_threshold,
    }

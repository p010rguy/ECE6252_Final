import sys
import unittest
from pathlib import Path

import torch


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from watermark_utils import (  # noqa: E402
    GreenlistWatermarkLogitsProcessor,
    WatermarkConfig,
    build_greenlist_mask,
    detect_watermark_token_ids,
)


class WatermarkUtilsTest(unittest.TestCase):
    def test_logits_processor_biases_green_tokens_only(self):
        config = WatermarkConfig(gamma=0.5, delta=3.0, seeding_key=17)
        processor = GreenlistWatermarkLogitsProcessor(
            vocab_size=8,
            device=torch.device("cpu"),
            config=config,
        )
        input_ids = torch.tensor([[2, 5]], dtype=torch.long)
        scores = torch.zeros((1, 8), dtype=torch.float32)

        updated_scores = processor(input_ids, scores.clone())
        green_mask = build_greenlist_mask(
            torch.arange(8, dtype=torch.int64),
            previous_token_id=5,
            gamma=config.gamma,
            seeding_key=config.seeding_key,
        )

        self.assertTrue(torch.all(updated_scores[0, green_mask] == config.delta))
        self.assertTrue(torch.all(updated_scores[0, ~green_mask] == 0))

    def test_detect_marks_green_heavy_sequence(self):
        config = WatermarkConfig(gamma=0.25, delta=2.0, seeding_key=35017, z_threshold=4.0)
        vocab_ids = torch.arange(512, dtype=torch.int64)
        token_ids = [1]

        for _ in range(160):
            green_mask = build_greenlist_mask(
                vocab_ids,
                previous_token_id=token_ids[-1],
                gamma=config.gamma,
                seeding_key=config.seeding_key,
            )
            next_token = int(torch.nonzero(green_mask, as_tuple=False)[0].item())
            token_ids.append(next_token)

        detection = detect_watermark_token_ids(token_ids, config)
        self.assertTrue(detection["predicted_watermarked"])
        self.assertGreater(detection["z_score"], config.z_threshold)

    def test_detect_does_not_mark_red_heavy_sequence(self):
        config = WatermarkConfig(gamma=0.25, delta=2.0, seeding_key=35017, z_threshold=4.0)
        vocab_ids = torch.arange(512, dtype=torch.int64)
        token_ids = [1]

        for _ in range(160):
            green_mask = build_greenlist_mask(
                vocab_ids,
                previous_token_id=token_ids[-1],
                gamma=config.gamma,
                seeding_key=config.seeding_key,
            )
            next_token = int(torch.nonzero(~green_mask, as_tuple=False)[0].item())
            token_ids.append(next_token)

        detection = detect_watermark_token_ids(token_ids, config)
        self.assertFalse(detection["predicted_watermarked"])
        self.assertLess(detection["z_score"], 0.0)

    def test_detect_handles_short_sequences(self):
        detection = detect_watermark_token_ids([42], WatermarkConfig())
        self.assertEqual(detection["num_scored_tokens"], 0)
        self.assertFalse(detection["predicted_watermarked"])


if __name__ == "__main__":
    unittest.main()

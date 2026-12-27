import tempfile
import unittest
from pathlib import Path

import torch

from zydra.config import ZydraConfig
from zydra.model import ZydraForCausalLM


class ModelTests(unittest.TestCase):
    def make_model(self, **overrides):
        cfg = ZydraConfig(
            vocab_size=300, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=32, **overrides,
        )
        return ZydraForCausalLM(cfg)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            ZydraConfig(hidden_size=30, num_attention_heads=4).validate()
        with self.assertRaises(ValueError):
            ZydraConfig(num_attention_heads=4, num_key_value_heads=3).validate()

    def test_forward_and_loss(self):
        model = self.make_model()
        ids = torch.randint(0, 300, (2, 12))
        labels = ids.clone()
        labels[:, :4] = -100
        mask = torch.ones((2, 12), dtype=torch.long)
        mask[1, 9:] = 0
        out = model(ids, attention_mask=mask, labels=labels)
        self.assertEqual(tuple(out["logits"].shape), (2, 12, 300))
        self.assertTrue(torch.isfinite(out["loss"]))

    def test_kv_cache_matches_full_forward(self):
        torch.manual_seed(0)
        model = self.make_model().eval()
        ids = torch.randint(0, 300, (1, 7))
        full = model(ids)["logits"][:, -1]
        pre = model(ids[:, :5], use_cache=True)
        step = model(ids[:, 5:], attention_mask=torch.ones((1, 7), dtype=torch.long),
                     past_key_values=pre["past_key_values"])
        cached = step["logits"][:, -1]
        self.assertTrue(torch.allclose(full, cached, atol=1e-4))

    def test_generate_and_save_load(self):
        model = self.make_model()
        x = torch.tensor([[1, 4, 5]])
        y = model.generate(x, max_new_tokens=5, eos_token_id=2, temperature=0.0)
        self.assertEqual(y.shape[1], 8)
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td) / "ckpt"
            model.save_pretrained(folder)
            loaded = ZydraForCausalLM.from_pretrained(folder)
            self.assertEqual(loaded.num_parameters(), model.num_parameters())
            self.assertEqual(loaded.config.to_dict(), model.config.to_dict())

    def test_tied_embeddings(self):
        model = self.make_model(tie_word_embeddings=True)
        self.assertIs(model.lm_head.weight, model.token_embedding.weight)
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td) / "tied"
            model.save_pretrained(folder)
            loaded = ZydraForCausalLM.from_pretrained(folder)
            self.assertIs(loaded.lm_head.weight, loaded.token_embedding.weight)


if __name__ == "__main__":
    unittest.main()

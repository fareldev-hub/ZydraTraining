import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class PipelineTests(unittest.TestCase):
    def test_end_to_end_tiny(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            raw = base / "raw.jsonl"
            rows = []
            for i in range(60):
                rows.append({
                    "conversation_id": f"conv-{i}",
                    "language": "id",
                    "category": "sapaan",
                    "messages": [
                        {"role": "user", "content": f"halo zydra, aku {i}"},
                        {"role": "assistant", "content": f"Halo! Senang bertemu denganmu, nomor {i}."},
                    ],
                })
            raw.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
            model_dir = base / "ckpt"
            common = [
                sys.executable, "-m", "zydra",
                "--data-repo", "", "--data", str(raw),
                "--validation-fraction", "0.1",
                "--vocab-size", "300", "--block-size", "64",
                "--layers", "2", "--hidden-size", "32", "--intermediate-size", "64",
                "--heads", "4", "--kv-heads", "2",
                "--max-conversations", "60", "--tokenizer-samples", "60",
                "--model-dir", str(model_dir), "--data-work-dir", str(base / "work"),
                "--batch-size", "4", "--gradient-accumulation-steps", "1",
                "--max-steps", "3", "--no-sample", "--num-workers", "0",
            ]
            res = subprocess.run(common + ["train"], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertTrue((model_dir / "model.pt").exists())
            self.assertTrue((model_dir / "config.json").exists())
            self.assertTrue((model_dir / "tokenizer.json").exists())
            self.assertTrue((model_dir / "train_state.pt").exists())
            self.assertTrue((base / "ckpt-best" / "metrics.json").exists())

            ev = subprocess.run(
                common + ["eval"], cwd=ROOT, capture_output=True, text=True
            )
            self.assertEqual(ev.returncode, 0, ev.stdout + ev.stderr)
            self.assertIn("[EVAL]", ev.stdout)

            chat = subprocess.run(
                [sys.executable, "chat.py", "--model", str(model_dir),
                 "--prompt", "halo zydra", "--max-new-tokens", "5"],
                cwd=ROOT, capture_output=True, text=True
            )
            self.assertEqual(chat.returncode, 0, chat.stdout + chat.stderr)
            self.assertIn('"response"', chat.stdout)


if __name__ == "__main__":
    unittest.main()

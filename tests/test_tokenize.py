import json
import tempfile
import unittest
from pathlib import Path

from zydra.config import TrainConfig
from zydra.data.parsers import Conversation
from zydra.data.tokenize import SPECIAL_TOKENS, encode_conversation, train_tokenizer


class TokenizerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        src = self.dir / "raw.jsonl"
        records = []
        for i in range(30):
            records.append({
                "messages": [
                    {"role": "user", "content": f"halo zydra pertanyaan nomor {i}"},
                    {"role": "assistant", "content": f"Halo, saya Zydra. Jawaban untuk nomor {i} adalah {i + 5}."},
                ]
            })
        src.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")
        self.tok = train_tokenizer(src, 300, self.dir / "tokenizer", max_samples=30)

    def tearDown(self):
        self.tmp.cleanup()

    def test_special_tokens(self):
        for token in SPECIAL_TOKENS:
            self.assertEqual(self.tok.convert_tokens_to_ids(token), SPECIAL_TOKENS.index(token))
        self.assertLessEqual(len(self.tok), 310)

    def test_window_labels_only_on_assistant(self):
        pairs = [(f"pertanyaan {i} tentang zydra", f"jawaban {i} dari zydra experiment")
                 for i in range(8)]
        conv = Conversation(pairs=pairs, conversation_id="conv-1", source_file="t.jsonl")
        windows = list(encode_conversation(conv, self.tok, block_size=48, overlap_ratio=0.5))
        self.assertGreater(len(windows), 1)
        u = self.tok.convert_tokens_to_ids("[USER]")
        a = self.tok.convert_tokens_to_ids("[ASSISTANT]")
        for ids, labels in windows:
            self.assertEqual(len(ids), 48)
            self.assertEqual(len(labels), 48)
            for tid, lab in zip(ids, labels):
                if tid in (self.tok.bos_token_id, u, a, self.tok.pad_token_id):
                    self.assertEqual(lab, -100)
                if lab != -100:
                    self.assertEqual(tid, lab)
        all_supervised = []
        start = 0
        expected = sum(len(self.tok.encode(ans, add_special_tokens=False)) + 1 for _, ans in pairs)
        for ids, labels in windows:
            raw_len = sum(1 for x in ids if x != self.tok.pad_token_id)
            all_supervised.extend(labels[:raw_len])
            start = raw_len
        self.assertEqual(sum(1 for x in all_supervised if x != -100), expected)


if __name__ == "__main__":
    unittest.main()

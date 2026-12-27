import json
import tempfile
import unittest
from pathlib import Path

from zydra.data.parsers import iter_conversations, parse_flat, parse_messages, parse_txt, split_conversation
from zydra.data.sources import DataSource


class ParserTests(unittest.TestCase):
    def test_messages_format(self):
        row = {
            "id": 3,
            "conversation_id": "zydra-sapaan-3",
            "language": "id",
            "category": "sapaan",
            "messages": [
                {"role": "user", "content": "halo kak"},
                {"role": "assistant", "content": "Halo! Ada yang bisa saya bantu?"},
                {"role": "user", "content": "apa kabar"},
                {"role": "assistant", "content": "Baik, terima kasih."},
            ],
        }
        pairs = parse_messages(row)
        self.assertEqual(len(pairs), 2)
        self.assertEqual(pairs[0], ("halo kak", "Halo! Ada yang bisa saya bantu?"))
        self.assertEqual(pairs[1], ("apa kabar", "Baik, terima kasih."))

    def test_flat_formats(self):
        self.assertEqual(parse_flat({"instruction": "Q", "output": "A"}), [("Q", "A")])
        self.assertEqual(parse_flat({"prompt": "Q", "response": "A"}), [("Q", "A")])
        self.assertEqual(parse_flat({"question": "Q", "answer": "A"}), [("Q", "A")])
        self.assertEqual(parse_flat({"text": "Q\nA"}), [("Q", "A")])
        self.assertEqual(parse_flat({"text": "\ufffd"}), [])

    def test_txt_format(self):
        text = "user: halo\nassistant: hai\nhuman: apa kabar\nbot: baik"
        self.assertEqual(parse_txt(text), [("halo", "hai"), ("apa kabar", "baik")])

    def test_stream_filters_and_split(self):
        rows = [
            {"conversation_id": "a", "language": "id", "category": "sapaan",
             "messages": [{"role": "user", "content": "hai"}, {"role": "assistant", "content": "halo"}]},
            {"conversation_id": "b", "language": "en", "category": "sapaan_en",
             "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]},
            {"conversation_id": "c", "language": "id", "category": "memory",
             "messages": [{"role": "user", "content": "nama aku Budi"},
                          {"role": "assistant", "content": "Baik, Budi."}]},
        ]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "sample.jsonl"
            p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
            src = DataSource("sample.jsonl", p, p.stat().st_size, "local")
            all_convs = list(iter_conversations([src]))
            self.assertEqual(len(all_convs), 3)
            id_only = list(iter_conversations([src], languages=["id"]))
            self.assertEqual(len(id_only), 2)
            capped = list(iter_conversations([src], max_pairs=1))
            self.assertEqual(len(capped), 1)
            self.assertEqual(split_conversation(all_convs[0], 0.02, 1337), split_conversation(all_convs[0], 0.02, 1337))


if __name__ == "__main__":
    unittest.main()

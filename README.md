<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0F172A,50:2563EB,100:06B6D4&height=220&section=header&text=ZYDRA%20TRAINING&fontSize=50&fontColor=ffffff&fontAlignY=38&desc=From%20Scratch%20Indonesian%20Language%20Model&descAlignY=58&descSize=16" width="100%" alt="Zydra Training Banner" />

<br>

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Mode](https://img.shields.io/badge/Training-From%20Scratch-06B6D4?style=for-the-badge)
![Dataset](https://img.shields.io/badge/Dataset-fareld3v--hub%2Fzydra-2563EB?style=for-the-badge)
![Lisensi](https://img.shields.io/badge/License-Apache%202.0-D22128?style=for-the-badge&logo=apache&logoColor=white)

</div>

---

## Tentang Model

**Zydra** adalah model bahasa kausal kecil yang dibangun dan dilatih **sepenuhnya dari bobot awal (from scratch)**. Proyek ini **bukan fine-tuning**: tidak memuat Llama, GPT, Qwen, atau model pralatih lainnya. Arsitektur, tokenizer, pipeline data, trainer, dan inference semuanya ada di paket `zydra/`.

| Komponen | Detail |
| --- | --- |
| Arsitektur | Decoder-only Transformer: RMSNorm, RoPE, Grouped-Query Attention, SwiGLU, KV cache |
| Tokenizer | ByteLevel BPE yang dilatih sendiri dari korpus (`[UNK] [BOS] [EOS] [PAD] [USER] [ASSISTANT]`) |
| Format latih | `[BOS] [USER] <prompt> [ASSISTANT] <jawaban> [EOS]` — loss hanya pada jawaban assistant |
| Optimisasi | AdamW, warmup + cosine decay, gradient accumulation, clipping, AMP bf16/fp16 di CUDA |
| Dataset | [`fareld3v-hub/zydra`](https://huggingface.co/datasets/fareld3v-hub/zydra) — 4 file JSONL (~3 GB), termasuk `memory/zydra-memory.jsonl`, ~2,36 juta percakapan / ~9,90 juta pasangan (id & en) |
| Checkpoint | `config.json`, `model.pt`, tokenizer, optimizer/scheduler, `train_state.pt`, `train_log.jsonl` |

Preset arsitektur di `configs/`:

| Preset | Context | Layers | Hidden | Heads / KV | Kegunaan |
| --- | --- | --- | --- | --- | --- |
| `tiny` | 192 | 2 | 128 | 4 / 2 | Smoke test cepat di CPU |
| `small` | 512 | 8 | 512 | 8 / 2 | Training utama (~22 juta parameter) |
| `base` | 1024 | 16 | 768 | 12 / 4 | Eksperimen skala lebih besar |

> Model dari nol membutuhkan banyak data dan komputasi. Hasil pada latihan singkat belum tentu menghasilkan jawaban koheren.

---

## Struktur Proyek

```text
zydra/              model, config, trainer, evaluate, inference, cli, utils
zydra/data/         sources (HF/lokal), parsers (messages/flat/txt), tokenize, prepare
configs/            tiny.json, small.json, base.json
tests/              unit test + test end-to-end
train.py, chat.py   wrapper kompatibilitas CLI lama
run.sh              orkestrasi install / prepare / train / eval / chat
```

---

## Instalasi

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## Cara Menjalankan

Chat terminal setelah checkpoint tersedia:

```bash
python chat.py --model output/zydra-tiny
python chat.py --model output/zydra-v2-full --temperature 0.7 --top-p 0.95
```

Satu prompt tanpa mode interaktif:

```bash
python chat.py --model output/zydra-tiny --prompt "Halo Zydra, siapa kamu?" --max-new-tokens 64
```

Perintah di dalam chat: `/reset`, `/temperature <angka>`, `/tokens <angka>`, `keluar` / `/exit`.

Lewat skrip orkestrasi:

```bash
PRESET=tiny PHASE=chat MODEL=output/zydra-tiny ./run.sh
```

---

## Cara Melatih

**Smoke test dari awal (paling cepat, CPU):**

```bash
python -m zydra --preset tiny train
```

Perintah itu otomatis mengunduh `fareld3v-hub/zydra`, menormalisasi 2.000 percakapan, melatih tokenizer BPE, membangun cache token, dan menjalankan 20 step training ke `output/zydra-tiny`.

**Training penuh / sesuai konfigurasi:**

```bash
python -m zydra download
python -m zydra prepare --vocab-size 16384 --validation-fraction 0.02
python -m zydra train --config configs/small.json --max-steps 50000
```

**Lanjutkan checkpoint atau buat model baru:**

```bash
python -m zydra --model-dir output/zydra-v2-full --resume --max-steps 100000 train
python -m zydra --model-dir output/zydra-experiment --preset small --fresh train
```

**Opsi yang sering dipakai:** `--data-repo "" --data <file.jsonl>` (data lokal), `--include "memory/*"`, `--languages id`, `--max-conversations`, `--max-steps`, `--epochs`, `--batch-size`, `--gradient-accumulation-steps`, `--learning-rate`, `--block-size`, `--resume`, `--fresh`.

Wrapper lama tetap bekerja:

```bash
python train.py --preset tiny
python train.py --data-repo "" --data datasheet/data.jsonl --epochs 5
PRESET=tiny PHASE=all ./run.sh
```

Hasil disimpan di `output/<nama>` (checkpoint terbaru) dan `output/<nama>-best` (validation loss terbaik), dengan metrik di `train_log.jsonl` dan `metrics.json`.

---

## Cara Menguji Model

**1. Tes otomatis (parser, tokenizer, arsitektur, KV cache, alur end-to-end):**

```bash
python -m unittest discover -s tests -v
```

**2. Evaluasi checkpoint pada validation split:**

```bash
python -m zydra eval --model output/zydra-tiny
```

Menampilkan `loss`, `perplexity`, `token_accuracy`, dan contoh generasi. Untuk prompt uji sendiri:

```bash
python -m zydra eval --model output/zydra-tiny --probe-file prompts.txt
```

**3. Uji manual lewat chat:**

```bash
python chat.py --model output/zydra-tiny --prompt "7 + 8 berapa?" --max-new-tokens 32
```

**Alur lengkap sekali jalan:**

```bash
python -m unittest discover -s tests -v
python -m zydra --preset tiny train
python -m zydra --preset tiny --model-dir output/zydra-tiny eval
python chat.py --model output/zydra-tiny
```

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:06B6D4,50:2563EB,100:0F172A&height=120&section=footer" width="100%" alt="Zydra Footer" />

**Zydra Training** · Apache License 2.0 · Dataset oleh Farel Alfareza

</div>

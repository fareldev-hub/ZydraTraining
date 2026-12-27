
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from torch.utils.data import DataLoader

from zydra.config import PRESETS, TrainConfig, apply_preset, load_config_json
from zydra.data.prepare import prepare_corpus
from zydra.data.sources import report_sources, resolve_data_files
from zydra.data.tokenize import get_tokenized_splits, train_tokenizer
from zydra.evaluate import evaluate_loss, load_probe_prompts, print_probes, probe_generations
from zydra.model import ZydraForCausalLM
from zydra.trainer import Trainer
from zydra.utils import get_device, set_seed, setup_logging, human_bytes

LOG = logging.getLogger("zydra")


def add_data_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("Sumber & normalisasi data")
    g.add_argument("--data-repo", default="fareld3v-hub/zydra",
                   help="Repo dataset Hugging Face (default: fareld3v-hub/zydra)")
    g.add_argument("--data-revision", default="main")
    g.add_argument("--data-subdir", default="",
                   help="Subfolder di repo; kosong = seluruh repo termasuk subfolder seperti memory/")
    g.add_argument("--data-dir", type=Path, default=Path("datasheet"),
                   help="Folder lokal bila --data-repo ''")
    g.add_argument("--data", dest="data_files", type=Path, nargs="+",
                   help="Satu atau beberapa file lokal .jsonl/.txt (override repo)")
    g.add_argument("--include", nargs="+", default=["*.jsonl", "*.txt"])
    g.add_argument("--exclude", nargs="+", default=[])
    g.add_argument("--cache-dir", type=Path, default=None, help="Cache HF lokal")
    g.add_argument("--max-conversations", type=int, default=0)
    g.add_argument("--max-samples", type=int, default=0, help="Alias --max-conversations")
    g.add_argument("--max-pairs", type=int, default=0, help="Batas total pasangan user/assistant")
    g.add_argument("--validation-fraction", type=float, default=0.02)
    g.add_argument("--languages", nargs="+", default=[], help="Filter bahasa, mis. id en")
    g.add_argument("--categories", nargs="+", default=[], help="Filter kategori")
    g.add_argument("--no-dedup", action="store_true")
    g.add_argument("--data-work-dir", type=Path, default=Path("data/processed"))


def add_model_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("Arsitektur & tokenizer (dari awal)")
    g.add_argument("--vocab-size", type=int, default=8192)
    g.add_argument("--tokenizer-samples", type=int, default=200_000)
    g.add_argument("--block-size", type=int, default=512)
    g.add_argument("--layers", type=int, default=8)
    g.add_argument("--hidden-size", type=int, default=512)
    g.add_argument("--intermediate-size", type=int, default=1408)
    g.add_argument("--heads", type=int, default=8)
    g.add_argument("--kv-heads", type=int, default=2)
    g.add_argument("--attention-dropout", type=float, default=0.0)
    g.add_argument("--residual-dropout", type=float, default=0.0)
    g.add_argument("--tie-word-embeddings", action="store_true")
    g.add_argument("--model-dir", type=Path, default=Path("output/zydra-v2-full"))


def add_train_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("Training & checkpoint")
    g.add_argument("--epochs", type=int, default=3)
    g.add_argument("--max-steps", type=int, default=0, help="Hentikan setelah N optimizer step")
    g.add_argument("--batch-size", type=int, default=8)
    g.add_argument("--gradient-accumulation-steps", type=int, default=4)
    g.add_argument("--learning-rate", type=float, default=3e-4)
    g.add_argument("--min-lr-ratio", type=float, default=0.05)
    g.add_argument("--warmup-steps", type=int, default=100)
    g.add_argument("--weight-decay", type=float, default=0.1)
    g.add_argument("--grad-clip", type=float, default=1.0)
    g.add_argument("--no-amp", action="store_true")
    g.add_argument("--amp-dtype", choices=["bf16", "fp16"], default="bf16")
    g.add_argument("--num-workers", type=int, default=2)
    g.add_argument("--log-every", type=int, default=25)
    g.add_argument("--save-every-steps", type=int, default=0)
    g.add_argument("--eval-every-steps", type=int, default=0)
    g.add_argument("--rebuild-cache", action="store_true")
    g.add_argument("--shard-size", type=int, default=4096)
    g.add_argument("--overlap-ratio", type=float, default=0.5)
    g.add_argument("--max-windows-per-conversation", type=int, default=32)
    g.add_argument("--resume", action="store_true")
    g.add_argument("--fresh", action="store_true")
    g.add_argument("--no-sample", action="store_true")
    g.add_argument("--seed", type=int, default=1337)
    g.add_argument("--probe-file", type=Path, default=None)


def build_config(args, preset: str | None = None) -> TrainConfig:
    cfg = TrainConfig()
    preset_name = preset or getattr(args, "preset", None)
    if preset_name:
        try:
            apply_preset(preset_name, cfg)
        except KeyError as exc:
            raise SystemExit(str(exc)) from exc
    if getattr(args, "config_path", None):
        cfg = load_config_json(args.config_path, cfg)
    known = set(TrainConfig.__dataclass_fields__)
    for key, value in vars(args).items():
        if key in {"config_path", "preset", "command", "func", "no_tokenizer", "no_amp"}:
            continue
        if key in known and value is not None and value is not False:
            setattr(cfg, key, value)
    if getattr(args, "no_amp", False):
        cfg.amp = False
    if getattr(args, "no_dedup", False):
        cfg.dedup = False
    if cfg.max_samples and not cfg.max_conversations:
        cfg.max_conversations = cfg.max_samples
    cfg.validate()
    return cfg


def cmd_download(args) -> int:
    cfg = build_config(args, args.preset)
    from zydra.data.sources import download_dataset
    download_dataset(cfg)
    return 0


def cmd_prepare(args) -> int:
    cfg = build_config(args, args.preset)
    prepare_corpus(cfg, with_tokenizer=not getattr(args, "no_tokenizer", False))
    return 0


def cmd_train(args) -> int:
    cfg = build_config(args, args.preset)
    set_seed(cfg.seed)
    work = cfg.data_work_dir
    train_jsonl, val_jsonl = work / "train.jsonl", work / "val.jsonl"

    if not train_jsonl.exists() or not val_jsonl.exists() or getattr(args, "rebuild_cache", False):
        print("[TRAIN] Corpus normalisasi belum ada atau rebuild diminta -> prepare otomatis.")
        prepare_corpus(cfg, with_tokenizer=False)

    model_exists = (cfg.model_dir / "config.json").exists() and (cfg.model_dir / "model.pt").exists()
    if cfg.resume and not model_exists:
        raise SystemExit(f"Checkpoint untuk resume tidak ditemukan: {cfg.model_dir}")
    if getattr(args, "fresh", False) and cfg.model_dir.exists() and any(cfg.model_dir.iterdir()):
        raise SystemExit("Folder model sudah berisi file. Gunakan --model-dir baru untuk --fresh.")
    if cfg.fresh and cfg.resume:
        raise SystemExit("--resume dan --fresh tidak boleh dipakai bersamaan.")

    if model_exists:
        from transformers import PreTrainedTokenizerFast
        tokenizer = PreTrainedTokenizerFast.from_pretrained(str(cfg.model_dir))
        model = ZydraForCausalLM.from_pretrained(cfg.model_dir)
        cfg.block_size = model.config.max_position_embeddings
        print(f"[MODEL] Melanjutkan checkpoint: {cfg.model_dir} (context={cfg.block_size})")
    else:
        tokenizer = train_tokenizer(train_jsonl, cfg.vocab_size, cfg.model_dir,
                                    max_samples=cfg.tokenizer_samples)
        model_cfg = cfg.model_config(
            vocab_size=len(tokenizer), bos=tokenizer.bos_token_id,
            eos=tokenizer.eos_token_id, pad=tokenizer.pad_token_id,
        )
        model = ZydraForCausalLM(model_cfg)
        print(f"[MODEL] Inisialisasi dari bobot acak: {model_cfg.to_dict()}")

    print(f"[ARCH] Zydra | layers={model.config.num_hidden_layers} "
          f"hidden={model.config.hidden_size} heads={model.config.num_attention_heads} "
          f"kv={model.config.num_key_value_heads} vocab={model.config.vocab_size} "
          f"context={model.config.max_position_embeddings} "
          f"params={model.num_parameters():,}")

    train_corpus, val_corpus = get_tokenized_splits(work, tokenizer, cfg)
    if len(train_corpus) == 0 or len(val_corpus) == 0:
        raise SystemExit("Corpus token kosong. Periksa block-size dan data.")

    trainer = Trainer(cfg, tokenizer, model, train_corpus, val_corpus,
                      get_device(), probe_prompts=load_probe_prompts(getattr(args, "probe_file", None)))
    if cfg.resume or (model_exists and not getattr(args, "fresh", False)):
        trainer.load_checkpoint()
    trainer.train()
    return 0


def cmd_eval(args) -> int:
    cfg = build_config(args, args.preset)
    set_seed(cfg.seed)
    from transformers import PreTrainedTokenizerFast
    from zydra.data.tokenize import get_tokenized_splits
    from zydra.inference import load_model

    model_dir = Path(args.model) if getattr(args, "model", None) else cfg.model_dir
    device = get_device()
    model, tokenizer = load_model(model_dir, device)
    cfg.block_size = model.config.max_position_embeddings
    _, val_corpus = get_tokenized_splits(cfg.data_work_dir, tokenizer, cfg)
    loader = DataLoader(val_corpus, batch_size=max(cfg.batch_size, 4), shuffle=False)
    metrics = evaluate_loss(model, loader, device)
    print("[EVAL]", json.dumps({k: round(v, 5) if isinstance(v, float) else v
                                for k, v in metrics.items()}))
    prompts = load_probe_prompts(getattr(args, "probe_file", None))
    if prompts and not getattr(args, "no_sample", False):
        print_probes(probe_generations(model, tokenizer, device, prompts,
                                       max_new_tokens=args.max_new_tokens,
                                       temperature=args.temperature))
    return 0


def cmd_chat(args) -> int:
    from zydra.inference import main as chat_main
    return chat_main(args.chat_args)


def cmd_inspect(args) -> int:
    cfg = build_config(args, args.preset)
    stats_path = cfg.data_work_dir / "stats.json"
    if stats_path.exists():
        print(json.dumps(json.loads(stats_path.read_text(encoding="utf-8")),
                         indent=2, ensure_ascii=False))
    else:
        print("[INSPECT] stats.json belum ada; menampilkan sumber dataset.")
        report_sources(resolve_data_files(cfg, download=False))
    return 0


def _suppress_defaults(parser: argparse.ArgumentParser) -> None:
    for action in parser._actions:
        if action.dest not in {"help", "command", "func", "preset", "config_path"}:
            action.default = argparse.SUPPRESS


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="zydra", description="Pelatihan AI mandiri Zydra (from scratch)")
    p.add_argument("--config", dest="config_path", type=Path, default=None)
    p.add_argument("--preset", choices=list(PRESETS), default=None)
    add_data_args(p)
    add_model_args(p)
    add_train_args(p)
    _suppress_defaults(p)
    sub = p.add_subparsers(dest="command", required=True)

    pd = sub.add_parser("download", help="Unduh/cache dataset HF (semua file + subfolder)")
    add_data_args(pd)
    _suppress_defaults(pd)
    pd.set_defaults(func=cmd_download)

    pp = sub.add_parser("prepare", help="Normalisasi, dedup, split, dan latih tokenizer BPE")
    add_data_args(pp)
    add_model_args(pp)
    pp.add_argument("--no-tokenizer", action="store_true")
    _suppress_defaults(pp)
    pp.set_defaults(func=cmd_prepare)

    pt = sub.add_parser("train", help="Latih model Zydra dari bobot awal / lanjutkan checkpoint")
    add_data_args(pt)
    add_model_args(pt)
    add_train_args(pt)
    _suppress_defaults(pt)
    pt.set_defaults(func=cmd_train)

    pe = sub.add_parser("eval", help="Evaluasi checkpoint pada validation split")
    add_data_args(pe)
    add_train_args(pe)
    _suppress_defaults(pe)
    pe.add_argument("--model", type=Path, default=None, help="Override --model-dir untuk evaluasi")
    pe.add_argument("--max-new-tokens", type=int, default=64)
    pe.add_argument("--temperature", type=float, default=0.0)
    pe.set_defaults(func=cmd_eval)

    pc = sub.add_parser("chat", help="Chat terminal / satu prompt")
    pc.add_argument("chat_args", nargs=argparse.REMAINDER)
    pc.set_defaults(func=cmd_chat)

    pi = sub.add_parser("inspect", help="Statistik corpus yang sudah disiapkan")
    add_data_args(pi)
    _suppress_defaults(pi)
    pi.set_defaults(func=cmd_inspect)
    return p


def main(argv: list[str] | None = None) -> int:
    setup_logging(logging.INFO)
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())


from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from zydra.cli import main as zydra_main


def main() -> int:
    p = argparse.ArgumentParser(description="Wrapper kompatibilitas training Zydra from-scratch")
    p.add_argument("--data", type=Path, nargs="+", default=None)
    p.add_argument("--data-repo", default=None)
    p.add_argument("--data-subdir", default=None)
    p.add_argument("--data-revision", default=None)
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--prepare-data-only", action="store_true")
    p.add_argument("--prepared-output", type=Path, default=None)
    p.add_argument("--model-dir", type=Path, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--export-gguf", action="store_true")
    p.add_argument("--vocab-size", type=int, default=None)
    p.add_argument("--block-size", type=int, default=None)
    p.add_argument("--layers", type=int, default=None)
    p.add_argument("--hidden-size", type=int, default=None)
    p.add_argument("--heads", type=int, default=None)
    p.add_argument("--kv-heads", type=int, default=None)
    p.add_argument("--intermediate-size", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--gradient-accumulation-steps", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--learning-rate", type=float, default=None)
    p.add_argument("--weight-decay", type=float, default=None)
    p.add_argument("--validation-fraction", type=float, default=None)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no-sample", action="store_true")
    p.add_argument("--preset", default=None)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    args = p.parse_args()

    if args.export_gguf:
        raise SystemExit(
            "GGUF belum didukung: arsitektur native Zydra memerlukan converter khusus di llama.cpp. "
            "Gunakan checkpoint native (config.json + model.pt + tokenizer)."
        )

    work = Path("data/processed")
    argv = ["--preset", args.preset] if args.preset else []
    if args.config:
        argv += ["--config", str(args.config)]
    argv.append("prepare" if args.prepare_data_only else "train")
    mapping = {
        "data": "--data", "data_repo": "--data-repo", "data_subdir": "--data-subdir",
        "data_revision": "--data-revision", "data_dir": "--data-dir",
        "model_dir": "--model-dir", "vocab_size": "--vocab-size",
        "block_size": "--block-size", "layers": "--layers",
        "hidden_size": "--hidden-size", "heads": "--heads", "kv_heads": "--kv-heads",
        "intermediate_size": "--intermediate-size", "batch_size": "--batch-size",
        "gradient_accumulation_steps": "--gradient-accumulation-steps",
        "epochs": "--epochs", "learning_rate": "--learning-rate",
        "weight_decay": "--weight-decay", "validation_fraction": "--validation-fraction",
        "max_samples": "--max-samples", "seed": "--seed", "max_steps": "--max-steps",
    }
    for attr, flag in mapping.items():
        value = getattr(args, attr)
        if value is None:
            continue
        if isinstance(value, list):
            argv += [flag] + [str(x) for x in value]
        elif isinstance(value, Path):
            argv += [flag, str(value)]
        elif isinstance(value, bool):
            if value:
                argv.append(flag)
        else:
            argv += [flag, str(value)]
    for flag, attr in (("--resume", "resume"), ("--fresh", "fresh"), ("--no-sample", "no_sample")):
        if getattr(args, attr):
            argv.append(flag)

    code = zydra_main(argv)
    if code:
        return code

    if args.prepare_data_only:
        dest = args.prepared_output or Path("data/chat_train_plain.jsonl")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", encoding="utf-8") as out:
            for split in ("train.jsonl", "val.jsonl"):
                src = work / split
                if src.exists():
                    with src.open("r", encoding="utf-8") as inp:
                        shutil.copyfileobj(inp, out)
        print(f"[PREPARED] {dest} ({dest.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

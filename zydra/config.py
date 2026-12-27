
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Dict


@dataclass
class ZydraConfig:
    model_type: str = "zydra"
    vocab_size: int = 8192
    hidden_size: int = 512
    intermediate_size: int = 1408
    num_hidden_layers: int = 8
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    max_position_embeddings: int = 512
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    attention_dropout: float = 0.0
    residual_dropout: float = 0.0
    tie_word_embeddings: bool = False
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int = 3

    SPECIAL_TOKENS: ClassVar[tuple[str, ...]] = (
        "[UNK]", "[BOS]", "[EOS]", "[PAD]", "[USER]", "[ASSISTANT]"
    )

    def validate(self) -> None:
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size harus habis dibagi num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads harus habis dibagi num_key_value_heads")
        head_dim = self.hidden_size // self.num_attention_heads
        if head_dim % 2:
            raise ValueError("head_dim harus genap untuk RoPE")
        if self.num_hidden_layers < 1 or self.max_position_embeddings < 8:
            raise ValueError("num_hidden_layers >= 1 dan max_position_embeddings >= 8")
        if self.vocab_size < 262:
            raise ValueError("vocab_size minimal 262 (256 byte + 6 token spesial)")
        if not (0.0 <= self.attention_dropout < 1.0 and 0.0 <= self.residual_dropout < 1.0):
            raise ValueError("dropout harus di [0, 1)")

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @classmethod
    def load(cls, path: Path | str) -> "ZydraConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        fields = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in raw.items() if k in fields})

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrainConfig:
    data_repo: str = "fareld3v-hub/zydra"
    data_revision: str = "main"
    data_subdir: str = ""
    data_dir: Path = field(default_factory=lambda: Path("datasheet"))
    data_files: list[Path] = field(default_factory=list)
    include: list[str] = field(default_factory=lambda: ["*.jsonl", "*.txt"])
    exclude: list[str] = field(default_factory=lambda: [])
    cache_dir: Path | None = None

    max_conversations: int = 0
    max_pairs: int = 0
    max_samples: int = 0
    validation_fraction: float = 0.02
    languages: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    dedup: bool = True
    seed: int = 1337

    vocab_size: int = 8192
    tokenizer_samples: int = 200_000

    block_size: int = 512
    shard_size: int = 4096
    overlap_ratio: float = 0.5
    max_windows_per_conversation: int = 32
    rebuild_cache: bool = False

    hidden_size: int = 512
    intermediate_size: int = 1408
    layers: int = 8
    heads: int = 8
    kv_heads: int = 2
    attention_dropout: float = 0.0
    residual_dropout: float = 0.0
    tie_word_embeddings: bool = False

    epochs: int = 3
    max_steps: int = 0
    batch_size: int = 8
    gradient_accumulation_steps: int = 4
    learning_rate: float = 3e-4
    min_lr_ratio: float = 0.05
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    betas: tuple[float, float] = (0.9, 0.95)
    amp: bool = True
    amp_dtype: str = "bf16"
    num_workers: int = 2
    log_every: int = 25
    save_every_steps: int = 0
    eval_every_steps: int = 0
    sample_every_epoch: bool = True
    no_sample: bool = False

    model_dir: Path = field(default_factory=lambda: Path("output/zydra-v2-full"))
    data_work_dir: Path = field(default_factory=lambda: Path("data/processed"))
    resume: bool = False
    fresh: bool = False

    def to_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        for key, value in list(raw.items()):
            if isinstance(value, Path):
                raw[key] = str(value)
        return raw

    def validate(self) -> None:
        if not 0.0 <= self.validation_fraction < 1.0:
            raise ValueError("validation_fraction harus di [0, 1)")
        if self.epochs < 1 or self.batch_size < 1 or self.gradient_accumulation_steps < 1:
            raise ValueError("epochs, batch_size, gradient_accumulation_steps harus >= 1")
        if self.block_size < 8 or self.vocab_size < 262:
            raise ValueError("block_size >= 8 dan vocab_size >= 262")
        if not 0.0 <= self.overlap_ratio < 0.9:
            raise ValueError("overlap_ratio harus di [0, 0.9)")
        if self.amp_dtype not in {"bf16", "fp16"}:
            raise ValueError("amp_dtype harus bf16 atau fp16")
        if self.resume and self.fresh:
            raise ValueError("--resume dan --fresh tidak boleh dipakai bersamaan")

    def model_config(self, vocab_size: int | None = None, bos: int = 1, eos: int = 2, pad: int = 3) -> ZydraConfig:
        return ZydraConfig(
            vocab_size=vocab_size or self.vocab_size,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            num_hidden_layers=self.layers,
            num_attention_heads=self.heads,
            num_key_value_heads=self.kv_heads,
            max_position_embeddings=self.block_size,
            attention_dropout=self.attention_dropout,
            residual_dropout=self.residual_dropout,
            tie_word_embeddings=self.tie_word_embeddings,
            bos_token_id=bos,
            eos_token_id=eos,
            pad_token_id=pad,
        )


PRESETS: Dict[str, Dict[str, Any]] = {
    "tiny": {
        "vocab_size": 2048,
        "block_size": 192,
        "layers": 2,
        "hidden_size": 128,
        "intermediate_size": 384,
        "heads": 4,
        "kv_heads": 2,
        "batch_size": 4,
        "gradient_accumulation_steps": 2,
        "learning_rate": 5e-4,
        "warmup_steps": 10,
        "epochs": 1,
        "max_steps": 20,
        "max_conversations": 2000,
        "tokenizer_samples": 2000,
        "no_sample": True,
    },
    "small": {},
    "base": {
        "vocab_size": 16384,
        "block_size": 1024,
        "layers": 16,
        "hidden_size": 768,
        "intermediate_size": 2048,
        "heads": 12,
        "kv_heads": 4,
        "batch_size": 8,
        "gradient_accumulation_steps": 8,
        "learning_rate": 2e-4,
        "warmup_steps": 500,
        "epochs": 2,
    },
}


def apply_preset(name: str, target: TrainConfig) -> TrainConfig:
    if name not in PRESETS:
        raise KeyError(f"Preset tidak dikenal: {name}. Pilihan: {', '.join(PRESETS)}")
    for key, value in PRESETS[name].items():
        if hasattr(target, key):
            setattr(target, key, value)
    return target


def load_config_json(path: Path | str, target: TrainConfig) -> TrainConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if "model" in raw and isinstance(raw["model"], dict):
        for key, value in raw["model"].items():
            attr = {"num_hidden_layers": "layers", "num_attention_heads": "heads",
                    "num_key_value_heads": "kv_heads"}.get(key, key)
            if hasattr(target, attr):
                setattr(target, attr, value)
        raw = {k: v for k, v in raw.items() if k != "model"}
    for key, value in raw.items():
        if not hasattr(target, key):
            raise ValueError(f"Kunci konfigurasi tidak dikenal: {key}")
        if key in {"data_dir", "model_dir", "data_work_dir", "cache_dir"} and value is not None:
            value = Path(value)
        setattr(target, key, value)
    return target


from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from zydra.config import ZydraConfig
from zydra.utils import ensure_dir


class ZydraRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight).to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class ZydraRoPE(nn.Module):
    def __init__(self, head_dim: int, theta: float) -> None:
        super().__init__()
        inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, length: int, device: torch.device, dtype: torch.dtype, offset: int = 0):
        pos = torch.arange(offset, offset + length, device=device, dtype=torch.float32)
        freq = torch.outer(pos, self.inv_freq.to(device))
        emb = torch.cat((freq, freq), dim=-1)
        return emb.cos().to(dtype)[None, None], emb.sin().to(dtype)[None, None]


class ZydraAttention(nn.Module):
    def __init__(self, cfg: ZydraConfig) -> None:
        super().__init__()
        self.heads = cfg.num_attention_heads
        self.kv_heads = cfg.num_key_value_heads
        self.dim = cfg.head_dim
        self.dropout = cfg.attention_dropout
        self.q = nn.Linear(cfg.hidden_size, self.heads * self.dim, bias=False)
        self.k = nn.Linear(cfg.hidden_size, self.kv_heads * self.dim, bias=False)
        self.v = nn.Linear(cfg.hidden_size, self.kv_heads * self.dim, bias=False)
        self.o = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False)
        self.rope = ZydraRoPE(self.dim, cfg.rope_theta)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        b, t, _ = x.shape
        past_len = past_kv[0].shape[2] if past_kv is not None else 0
        total = past_len + t

        q = self.q(x).view(b, t, self.heads, self.dim).transpose(1, 2)
        k = self.k(x).view(b, t, self.kv_heads, self.dim).transpose(1, 2)
        v = self.v(x).view(b, t, self.kv_heads, self.dim).transpose(1, 2)

        cos, sin = self.rope(t, x.device, q.dtype, offset=past_len)
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        present = (k, v) if use_cache else None

        repeat = self.heads // self.kv_heads
        if repeat > 1:
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)

        if attention_mask is not None:
            key_mask = attention_mask.to(device=x.device, dtype=torch.bool)
            if key_mask.ndim != 2 or key_mask.shape[1] != total:
                raise ValueError(f"attention_mask harus berbentuk {(b, total)}, got {tuple(key_mask.shape)}")
            causal = torch.ones((t, total), device=x.device, dtype=torch.bool).tril(diagonal=total - t)
            attn_mask = causal[None, None] & key_mask[:, None, None, :]
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                               dropout_p=self.dropout if self.training else 0.0)
        elif hasattr(F, "scaled_dot_product_attention"):
            y = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout if self.training else 0.0,
                is_causal=(total == t and not self.training),
            )
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.dim)
            causal = torch.ones((t, total), device=x.device, dtype=torch.bool).tril(diagonal=total - t)
            scores = scores.masked_fill(~causal[None, None], torch.finfo(scores.dtype).min)
            probs = torch.softmax(scores.float(), dim=-1).to(scores.dtype)
            y = F.dropout(probs, p=self.dropout if self.training else 0.0,
                          training=self.training) @ v

        out = self.o(y.transpose(1, 2).contiguous().view(b, t, -1))
        return out, present


class ZydraSwiGLU(nn.Module):
    def __init__(self, cfg: ZydraConfig) -> None:
        super().__init__()
        self.gate = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class ZydraBlock(nn.Module):
    def __init__(self, cfg: ZydraConfig) -> None:
        super().__init__()
        self.norm1 = ZydraRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.attn = ZydraAttention(cfg)
        self.norm2 = ZydraRMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = ZydraSwiGLU(cfg)
        self.dropout = nn.Dropout(cfg.residual_dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_kv: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        attn_out, present = self.attn(self.norm1(x), attention_mask, past_kv, use_cache)
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.mlp(self.norm2(x)))
        return x, present


class ZydraForCausalLM(nn.Module):
    def __init__(self, config: ZydraConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.blocks = nn.ModuleList([ZydraBlock(config) for _ in range(config.num_hidden_layers)])
        self.final_norm = ZydraRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.token_embedding.weight
        residual_out = {m for blk in self.blocks for m in (blk.attn.o, blk.mlp.down)}
        self.apply(lambda m: self._init_weights(m, residual_out))

    def _init_weights(self, module: nn.Module, residual_out: set) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module in residual_out:
                module.weight.data.mul_(1.0 / math.sqrt(2.0 * self.config.num_hidden_layers))
            elif isinstance(module, nn.Embedding):
                module.weight.data.mul_(math.sqrt(self.config.hidden_size))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        past_key_values: Optional[list] = None,
        use_cache: bool = False,
    ) -> dict:
        x = self.token_embedding(input_ids)
        presents: list = []
        for i, block in enumerate(self.blocks):
            past = past_key_values[i] if past_key_values is not None else None
            x, present = block(x, attention_mask, past, use_cache)
            if use_cache:
                presents.append(present)
        logits = self.lm_head(self.final_norm(x))
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1].contiguous().view(-1, logits.size(-1))
            shift_labels = labels[:, 1:].contiguous().view(-1)
            loss = F.cross_entropy(shift_logits.float(), shift_labels, ignore_index=-100)
        return {"loss": loss, "logits": logits, "past_key_values": presents if use_cache else None}

    @staticmethod
    def _sample(logits: torch.Tensor, temperature: float, top_k: int,
                top_p: float, repetition_penalty: float, generated: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        if repetition_penalty != 1.0 and generated.numel():
            for b in range(logits.size(0)):
                prev = generated[b].unique()
                scores = logits[b, prev]
                logits[b, prev] = torch.where(scores > 0, scores / repetition_penalty,
                                              scores * repetition_penalty)
        if temperature <= 0:
            return logits.argmax(dim=-1, keepdim=True)
        logits = logits / temperature
        if top_k > 0:
            k = min(top_k, logits.size(-1))
            cutoff = torch.topk(logits, k, dim=-1).values[:, -1:]
            logits = logits.masked_fill(logits < cutoff, torch.finfo(logits.dtype).min)
        if 0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
            probs = torch.softmax(sorted_logits, dim=-1)
            cumulative = probs.cumsum(dim=-1)
            remove = cumulative > top_p
            remove[:, 0] = False
            sorted_logits = sorted_logits.masked_fill(remove, torch.finfo(logits.dtype).min)
            logits = torch.full_like(logits, torch.finfo(logits.dtype).min)
            logits.scatter_(1, sorted_idx, sorted_logits)
        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        eos_token_id: int,
        pad_token_id: int | None = None,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 0.95,
        repetition_penalty: float = 1.0,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.eval()
        ids = input_ids.clone()
        b, prompt_len = ids.shape
        past = None
        mask = attention_mask.clone() if attention_mask is not None else torch.ones_like(ids)

        for _ in range(max_new_tokens):
            out = self(ids if past is None else ids[:, -1:],
                       attention_mask=mask, past_key_values=past, use_cache=True)
            past = out["past_key_values"]
            next_tok = self._sample(out["logits"][:, -1], temperature, top_k, top_p,
                                    repetition_penalty, ids)
            ids = torch.cat((ids, next_tok), dim=1)
            mask = torch.cat((mask, torch.ones((b, 1), device=ids.device, dtype=mask.dtype)), dim=1)
            if bool(torch.all(next_tok == eos_token_id)):
                break
        return ids

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save_pretrained(self, folder: Path | str) -> None:
        folder = Path(folder)
        ensure_dir(folder)
        self.config.save(folder / "config.json")
        old = folder / "model.pt"
        if old.exists():
            old.unlink()
        torch.save(self.state_dict(), old)
        (folder / "generation_config.json").write_text(json.dumps({
            "bos_token_id": self.config.bos_token_id,
            "eos_token_id": self.config.eos_token_id,
            "pad_token_id": self.config.pad_token_id,
        }, indent=2), encoding="utf-8")

    @classmethod
    def from_pretrained(cls, folder: Path | str, map_location: str = "cpu") -> "ZydraForCausalLM":
        folder = Path(folder)
        config = ZydraConfig.load(folder / "config.json")
        model = cls(config)
        state = torch.load(folder / "model.pt", map_location=map_location, weights_only=True)
        model.load_state_dict(state, strict=True)
        return model

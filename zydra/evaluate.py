
from __future__ import annotations

import logging
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from zydra.utils import Timer

LOG = logging.getLogger(__name__)


@torch.inference_mode()
def evaluate_loss(
    model,
    loader: DataLoader,
    device: torch.device,
    amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, float]:
    model.eval()
    total_loss, total_tokens, total_correct, batches = 0.0, 0, 0, 0
    timer = Timer()
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, dtype=amp_dtype,
                            enabled=amp and device.type in {"cuda", "cpu"}):
            logits = model(input_ids=batch["input_ids"],
                           attention_mask=batch["attention_mask"])["logits"]
        labels = batch["labels"][:, 1:].contiguous()
        pred = logits[:, :-1].contiguous().argmax(dim=-1)
        valid = labels != -100
        n = int(valid.sum().item())
        if n == 0:
            continue
        loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].float().reshape(-1, logits.size(-1)),
            labels.reshape(-1), ignore_index=-100, reduction="sum"
        )
        total_loss += float(loss.item())
        total_correct += int((pred[valid] == labels[valid]).sum().item())
        total_tokens += n
        batches += 1
    loss = total_loss / max(1, total_tokens)
    return {
        "loss": loss,
        "perplexity": math.exp(min(loss, 20.0)),
        "token_accuracy": total_correct / max(1, total_tokens),
        "target_tokens": total_tokens,
        "batches": batches,
        "seconds": timer.elapsed(),
    }


def load_probe_prompts(path: Path | None) -> list[str]:
    if path is None or not path.exists():
        return [
            "Halo Zydra, siapa kamu?",
            "Apa yang bisa kamu lakukan?",
            "7 + 8 berapa?",
        ]
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")]


def probe_generations(
    model,
    tokenizer,
    device: torch.device,
    prompts: list[str],
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_p: float = 0.95,
) -> list[tuple[str, str]]:
    from zydra.inference import build_prompt, decode_response

    out = []
    for prompt in prompts:
        ids = build_prompt(tokenizer, [], prompt, model.config.max_position_embeddings)
        x = ids.to(device)
        gen = model.generate(
            x, max_new_tokens=max_new_tokens, eos_token_id=tokenizer.eos_token_id,
            temperature=temperature, top_p=top_p, repetition_penalty=1.15,
        )
        out.append((prompt, decode_response(tokenizer, gen[0, x.shape[1]:])))
    return out


def print_probes(results: list[tuple[str, str]]) -> None:
    print("[PROBE] Contoh generasi:")
    for q, a in results:
        print(f"  Q: {q[:100]}")
        print(f"  A: {(a or '(kosong)')[:240]}")

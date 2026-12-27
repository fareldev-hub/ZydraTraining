
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch
from transformers import PreTrainedTokenizerFast

from zydra.model import ZydraForCausalLM
from zydra.utils import get_device, setup_logging

LOG = logging.getLogger(__name__)


def special_id(tokenizer, token: str) -> int:
    idx = tokenizer.convert_tokens_to_ids(token)
    if idx is None or idx == tokenizer.unk_token_id:
        raise ValueError(f"Token spesial {token} tidak ada di tokenizer")
    return idx


def build_prompt(
    tokenizer,
    history: list[dict[str, str]],
    user_text: str,
    context_limit: int,
    max_new_tokens: int = 192,
) -> torch.Tensor:
    bos = tokenizer.bos_token_id
    eos = tokenizer.eos_token_id
    u = special_id(tokenizer, "[USER]")
    a = special_id(tokenizer, "[ASSISTANT]")
    budget = max(16, context_limit - max_new_tokens)
    pieces: list[int] = []

    def turn(q: str, ans: str | None) -> list[int]:
        part = [u] + tokenizer.encode(q, add_special_tokens=False)
        if ans is not None:
            part += [a] + tokenizer.encode(ans, add_special_tokens=False) + [eos]
        return part

    recent: list[list[int]] = []
    for item in reversed(history):
        seg = turn(item["user"], item["assistant"])
        if sum(len(x) for x in recent) + len(seg) + 2 > budget:
            break
        recent.append(seg)
    for seg in reversed(recent):
        pieces.extend(seg)
    pieces.extend(turn(user_text, None) + [a])
    if len(pieces) + 1 > budget:
        pieces = pieces[-(budget - 1):]
    return torch.tensor([[bos] + pieces], dtype=torch.long)


def decode_response(tokenizer, token_ids: torch.Tensor) -> str:
    ids = token_ids.tolist()
    eos = tokenizer.eos_token_id
    if eos in ids:
        ids = ids[:ids.index(eos)]
    for special in ("[USER]", "[ASSISTANT]", "[PAD]", "[BOS]"):
        sid = tokenizer.convert_tokens_to_ids(special)
        if sid is not None and sid in ids:
            ids = ids[:ids.index(sid)]
    return tokenizer.decode(ids, skip_special_tokens=True).replace("\ufffd", "").strip()


def load_model(model_dir: Path, device: torch.device) -> tuple[ZydraForCausalLM, PreTrainedTokenizerFast]:
    model_dir = Path(model_dir)
    if not (model_dir / "config.json").exists() or not (model_dir / "model.pt").exists():
        raise SystemExit(f"Checkpoint Zydra tidak lengkap di {model_dir} (butuh config.json + model.pt).")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(model_dir))
    model = ZydraForCausalLM.from_pretrained(model_dir, map_location="cpu").to(device)
    model.eval()
    return model, tokenizer


def generate_reply(
    model,
    tokenizer,
    history: list[dict[str, str]],
    user_text: str,
    device: torch.device,
    max_new_tokens: int = 192,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 0,
    repetition_penalty: float = 1.15,
) -> str:
    input_ids = build_prompt(tokenizer, history, user_text,
                             model.config.max_position_embeddings, max_new_tokens).to(device)
    out = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
    )
    return decode_response(tokenizer, out[0, input_ids.shape[1]:])


def chat_loop(args) -> None:
    setup_logging(logging.WARNING)
    device = get_device()
    model, tokenizer = load_model(Path(args.model), device)
    ctx = model.config.max_position_embeddings
    print(f"[Zydra] model={args.model} | device={device} | context={ctx} "
          f"| params={model.num_parameters():,}")
    print("Perintah: /reset, /exit, /quit, /temperature <angka>, /tokens <angka>")
    print("Ketik pesan lalu Enter.\n")

    history: list[dict[str, str]] = []
    temperature, max_new_tokens = args.temperature, args.max_new_tokens
    while True:
        try:
            user_text = input("Kamu> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text:
            continue
        low = user_text.lower()
        if low in {"keluar", "/exit", "/quit"}:
            break
        if low == "/reset":
            history = []
            print("Zydra> Riwayat dihapus.")
            continue
        if low.startswith("/temperature "):
            try:
                temperature = max(0.0, float(user_text.split(None, 1)[1]))
                print(f"Zydra> temperature={temperature}")
            except ValueError:
                print("Zydra> Nilai temperature tidak valid.")
            continue
        if low.startswith("/tokens "):
            try:
                max_new_tokens = max(1, min(ctx - 16, int(user_text.split(None, 1)[1])))
                print(f"Zydra> max_new_tokens={max_new_tokens}")
            except ValueError:
                print("Zydra> Nilai tokens tidak valid.")
            continue

        reply = generate_reply(
            model, tokenizer, history, user_text, device,
            max_new_tokens=min(max_new_tokens, ctx - 16),
            temperature=temperature, top_p=args.top_p, top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
        )
        print(f"Zydra> {reply or '(tidak ada teks dihasilkan)'}")
        history.append({"user": user_text, "assistant": reply})


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Chat terminal dengan model native Zydra.")
    p.add_argument("--model", type=Path, default=Path("output/zydra-v2-full"))
    p.add_argument("--prompt", type=str, default=None, help="Satu prompt saja lalu keluar (non-interaktif)")
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=0)
    p.add_argument("--repetition-penalty", type=float, default=1.15)
    args = p.parse_args(argv)
    if args.prompt is not None:
        setup_logging(logging.WARNING)
        device = get_device()
        model, tokenizer = load_model(args.model, device)
        reply = generate_reply(model, tokenizer, [], args.prompt, device,
                               max_new_tokens=args.max_new_tokens,
                               temperature=args.temperature, top_p=args.top_p,
                               top_k=args.top_k, repetition_penalty=args.repetition_penalty)
        print(json.dumps({"prompt": args.prompt, "response": reply}, ensure_ascii=False))
        return 0
    chat_loop(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

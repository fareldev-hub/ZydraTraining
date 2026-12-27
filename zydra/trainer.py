
from __future__ import annotations

import json
import logging
import math
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from zydra.config import TrainConfig
from zydra.data.tokenize import TokenizedCorpus
from zydra.evaluate import evaluate_loss, print_probes, probe_generations
from zydra.model import ZydraForCausalLM
from zydra.utils import Timer, ensure_dir, set_seed

LOG = logging.getLogger(__name__)


def _lr_lambda(step: int, warmup: int, total: int, min_ratio: float):
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    if total <= warmup:
        return 1.0
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _param_groups(model: torch.nn.Module, weight_decay: float):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name.lower() or "embedding" in name.lower():
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


class Trainer:
    def __init__(
        self,
        cfg: TrainConfig,
        tokenizer,
        model: ZydraForCausalLM,
        train_corpus: TokenizedCorpus,
        val_corpus: TokenizedCorpus,
        device: torch.device,
        probe_prompts: list[str] | None = None,
    ) -> None:
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.model = model.to(device)
        self.device = device
        self.model_dir = ensure_dir(cfg.model_dir)
        self.best_dir = self.model_dir.parent / f"{self.model_dir.name}-best"
        self.log_path = self.model_dir / "train_log.jsonl"
        self.probe_prompts = probe_prompts or []

        self.amp_enabled = cfg.amp and device.type == "cuda"
        self.amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bf16" else torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled and self.amp_dtype == torch.float16)

        self.train_loader = DataLoader(
            train_corpus, batch_size=cfg.batch_size, shuffle=True,
            num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
            drop_last=False, persistent_workers=cfg.num_workers > 0,
        )
        self.val_loader = DataLoader(
            val_corpus, batch_size=max(cfg.batch_size, 4), shuffle=False,
            num_workers=min(cfg.num_workers, 2), pin_memory=device.type == "cuda",
        )
        self.optimizer = torch.optim.AdamW(
            _param_groups(self.model, cfg.weight_decay),
            lr=cfg.learning_rate, betas=cfg.betas, eps=1e-8,
        )
        self.steps_per_epoch = math.ceil(len(self.train_loader) / cfg.gradient_accumulation_steps)
        self.total_steps = cfg.max_steps or (self.steps_per_epoch * cfg.epochs)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambda s: _lr_lambda(s, min(cfg.warmup_steps, max(1, self.total_steps // 2)),
                                           self.total_steps, cfg.min_lr_ratio),
        )
        self.start_epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")
        self.best_step = 0

    def _log(self, payload: dict) -> None:
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def save_checkpoint(self, epoch: int, step: int) -> None:
        self.model.save_pretrained(self.model_dir)
        self.tokenizer.save_pretrained(str(self.model_dir))
        torch.save(self.optimizer.state_dict(), self.model_dir / "optimizer.pt")
        torch.save(self.scheduler.state_dict(), self.model_dir / "scheduler.pt")
        torch.save(self.scaler.state_dict(), self.model_dir / "scaler.pt")
        state = {
            "epoch": epoch,
            "step": step,
            "best_val_loss": self.best_val_loss,
            "best_step": self.best_step,
            "python_rng": random.getstate(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "cfg": json.dumps(self.cfg.to_dict(), default=str),
        }
        torch.save(state, self.model_dir / "train_state.pt")

    def load_checkpoint(self) -> None:
        state_path = self.model_dir / "train_state.pt"
        if not state_path.exists():
            LOG.warning("train_state.pt tidak ditemukan; bobot dimuat dengan optimizer baru.")
            return
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        try:
            self.optimizer.load_state_dict(
                torch.load(self.model_dir / "optimizer.pt", map_location=self.device, weights_only=True)
            )
            self.scheduler.load_state_dict(
                torch.load(self.model_dir / "scheduler.pt", map_location=self.device, weights_only=True)
            )
            if (self.model_dir / "scaler.pt").exists():
                self.scaler.load_state_dict(
                    torch.load(self.model_dir / "scaler.pt", map_location=self.device, weights_only=True)
                )
        except Exception as exc:
            LOG.warning("State optimizer/scheduler tidak dipulihkan: %s", exc)
        self.start_epoch = int(state.get("epoch", 0))
        self.global_step = int(state.get("step", 0))
        self.best_val_loss = float(state.get("best_val_loss", float("inf")))
        self.best_step = int(state.get("best_step", 0))
        if "python_rng" in state:
            random.setstate(state["python_rng"])
        if "torch_rng" in state:
            torch.set_rng_state(state["torch_rng"])
        if torch.cuda.is_available() and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        LOG.info("Resume dari epoch=%d, step=%d, best_val_loss=%.4f",
                 self.start_epoch + 1, self.global_step, self.best_val_loss)

    def evaluate(self) -> dict[str, float]:
        return evaluate_loss(self.model, self.val_loader, self.device,
                             amp=self.amp_enabled, amp_dtype=self.amp_dtype)

    def _maybe_save_best(self, metrics: dict[str, float], epoch: int) -> None:
        if metrics["loss"] >= self.best_val_loss:
            return
        self.best_val_loss = metrics["loss"]
        self.best_step = self.global_step
        ensure_dir(self.best_dir)
        self.model.save_pretrained(self.best_dir)
        self.tokenizer.save_pretrained(str(self.best_dir))
        (self.best_dir / "metrics.json").write_text(json.dumps({
            "epoch": epoch, "step": self.global_step, "validation_loss": self.best_val_loss,
            "perplexity": metrics["perplexity"], "token_accuracy": metrics["token_accuracy"],
        }, indent=2), encoding="utf-8")
        print(f"[BEST] val_loss={self.best_val_loss:.4f} ppl={metrics['perplexity']:.2f} "
              f"acc={metrics['token_accuracy']:.3f} -> {self.best_dir}")

    def train(self) -> None:
        cfg = self.cfg
        print(f"[TRAIN] device={self.device} amp={self.amp_enabled}({cfg.amp_dtype}) "
              f"params={self.model.num_parameters():,} "
              f"train_examples={len(self.train_loader.dataset):,} val_examples={len(self.val_loader.dataset):,}")
        print(f"[TRAIN] batch={cfg.batch_size} accum={cfg.gradient_accumulation_steps} "
              f"effective={cfg.batch_size * cfg.gradient_accumulation_steps} "
              f"steps/epoch={self.steps_per_epoch} total_steps={self.total_steps}")
        timer = Timer()
        if self.start_epoch >= cfg.epochs or (cfg.max_steps and self.global_step >= cfg.max_steps):
            print(f"[RESUME] Target tercapai (epoch={self.start_epoch}, step={self.global_step}). "
                  "Naikkan --epochs atau --max-steps untuk melanjutkan.")
            return
        stop = False
        epoch = self.start_epoch
        while epoch < cfg.epochs and not stop:
            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)
            n_batches = len(self.train_loader)
            running_loss, running_n, grad_norm = 0.0, 0, 0.0
            epoch_loss, epoch_n = 0.0, 0
            for i, batch in enumerate(self.train_loader):
                batch = {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
                with torch.autocast(device_type=self.device.type, dtype=self.amp_dtype,
                                    enabled=self.amp_enabled):
                    loss = self.model(**batch)["loss"]
                group_start = (i // cfg.gradient_accumulation_steps) * cfg.gradient_accumulation_steps
                group_n = min(cfg.gradient_accumulation_steps, n_batches - group_start)
                scaled = loss / group_n
                self.scaler.scale(scaled).backward()
                lval = float(loss.item())
                running_loss += lval
                running_n += 1
                epoch_loss += lval
                epoch_n += 1
                if (i + 1) % cfg.gradient_accumulation_steps == 0 or i + 1 == n_batches:
                    self.scaler.unscale_(self.optimizer)
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip))
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1
                    lr = self.scheduler.get_last_lr()[0]
                    if self.global_step % cfg.log_every == 0 or self.global_step == 1:
                        avg = running_loss / max(1, running_n)
                        row = {"epoch": epoch + 1, "step": self.global_step,
                               "train_loss": round(avg, 5), "lr": lr,
                               "grad_norm": round(grad_norm, 4),
                               "elapsed": round(timer.elapsed(), 1)}
                        self._log(row)
                        print(f"Epoch {epoch+1}/{cfg.epochs} step {self.global_step}/{self.total_steps} "
                              f"loss={avg:.4f} lr={lr:.2e} gnorm={grad_norm:.2f} "
                              f"t={timer.elapsed():.0f}s", flush=True)
                        running_loss, running_n = 0.0, 0
                    if cfg.eval_every_steps and self.global_step % cfg.eval_every_steps == 0:
                        m = self.evaluate()
                        self._maybe_save_best(m, epoch + 1)
                        self.model.train()
                    if cfg.save_every_steps and self.global_step % cfg.save_every_steps == 0:
                        self.save_checkpoint(epoch + 1, self.global_step)
                        print(f"[SAVE] checkpoint step={self.global_step} -> {self.model_dir}")
                    if cfg.max_steps and self.global_step >= cfg.max_steps:
                        stop = True
                        break
            metrics = self.evaluate()
            self._maybe_save_best(metrics, epoch + 1)
            epoch_train_loss = epoch_loss / max(1, epoch_n)
            print(f"[EPOCH {epoch+1}] train_loss={epoch_train_loss:.4f} "
                  f"val_loss={metrics['loss']:.4f} ppl={metrics['perplexity']:.2f} "
                  f"acc={metrics['token_accuracy']:.3f} "
                  f"gap={metrics['loss'] - epoch_train_loss:+.4f}")
            self._log({"epoch": epoch + 1, "step": self.global_step,
                       "val_loss": metrics["loss"], "perplexity": metrics["perplexity"],
                       "token_accuracy": metrics["token_accuracy"]})
            if self.probe_prompts and cfg.sample_every_epoch and not cfg.no_sample:
                print_probes(probe_generations(self.model, self.tokenizer, self.device,
                                               self.probe_prompts, max_new_tokens=64))
            self.save_checkpoint(epoch + 1, self.global_step)
            print(f"[SAVE] latest={self.model_dir} best={self.best_dir}")
            epoch += 1

        print(f"[DONE] step={self.global_step} best_val_loss={self.best_val_loss:.4f} "
              f"waktu={timer.elapsed():.0f}s")

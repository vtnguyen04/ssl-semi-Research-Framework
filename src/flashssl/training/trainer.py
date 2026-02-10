"""Core Trainer with AMP, gradient accumulation, DDP support, and callbacks."""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from flashssl.core.config import ExperimentConfig
from flashssl.core.reproducibility import setup_reproducibility
from flashssl.methods.base import BaseMethod
from flashssl.training.callbacks import MetricTracker, TQDMProgressCallback

logger = logging.getLogger(__name__)


class Trainer:
    """High-performance training loop with AMP, gradient accumulation, and callbacks.

    Args:
        method: The SSL/Semi-SL method to train.
        config: Experiment configuration.
        callbacks: List of training callbacks.
    """

    def __init__(
        self,
        method: BaseMethod,
        config: ExperimentConfig,
        callbacks: list[Any] | None = None,
    ) -> None:
        self.method = method
        self.config = config
        default_cb: list[Any] = [TQDMProgressCallback(config.training.epochs)]
        self.callbacks: list[Any] = callbacks or default_cb
        self.current_epoch = 0
        self.global_step = 0
        self._current_loader_len: int | None = None

        # Resolve device
        if config.device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(config.device)

        self.method = self.method.to(self.device)

        # AMP scaler
        self.use_amp = config.perf.use_amp and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        # Optimizer & scheduler (created on fit)
        self.optimizer: torch.optim.Optimizer | None = None
        self.scheduler: torch.optim.lr_scheduler.LRScheduler | None = None

        # Reproducibility
        setup_reproducibility(config.seed, config.perf.deterministic)

        # Optional torch.compile
        if config.perf.use_compile:
            logger.info(f"Compiling model with mode={config.perf.compile_mode}")
            self.method = torch.compile(self.method, mode=config.perf.compile_mode)  # type: ignore[assignment]

    def _build_optimizer(self) -> torch.optim.Optimizer:
        cfg = self.config.training
        params = self.method.parameters()
        if cfg.optimizer == "adam":
            return torch.optim.Adam(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        elif cfg.optimizer == "adamw":
            return torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        elif cfg.optimizer == "sgd":
            return torch.optim.SGD(
                params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay, momentum=0.9
            )
        else:
            raise ValueError(f"Unknown optimizer: {cfg.optimizer}")

    def _build_scheduler(
        self, optimizer: torch.optim.Optimizer, steps_per_epoch: int
    ) -> torch.optim.lr_scheduler.LRScheduler | None:
        cfg = self.config.training
        total_steps = cfg.epochs * steps_per_epoch
        warmup_steps = cfg.warmup_epochs * steps_per_epoch

        if cfg.scheduler == "cosine":
            main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=total_steps - warmup_steps
            )
            if warmup_steps > 0:
                warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
                    optimizer, start_factor=0.01, total_iters=warmup_steps
                )
                return torch.optim.lr_scheduler.SequentialLR(
                    optimizer,
                    schedulers=[warmup_scheduler, main_scheduler],
                    milestones=[warmup_steps],
                )
            return main_scheduler
        elif cfg.scheduler == "none":
            return None
        else:
            raise ValueError(f"Unknown scheduler: {cfg.scheduler}")

    def _move_batch_to_device(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Move batch tensors to the training device."""
        result: dict[str, Any] = {}
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                result[key] = value.to(self.device, non_blocking=True)
            elif isinstance(value, list) and len(value) > 0 and isinstance(value[0], torch.Tensor):
                result[key] = [v.to(self.device, non_blocking=True) for v in value]
            else:
                result[key] = value
        return result

    def _fire_callbacks(self, event: str, **kwargs: Any) -> None:
        for cb in self.callbacks:
            handler = getattr(cb, event, None)
            if handler is not None:
                handler(**kwargs)

    def fit(self, train_loader: DataLoader[Any]) -> dict[str, float]:
        """Run the full training loop.

        Args:
            train_loader: DataLoader providing training batches.

        Returns:
            Final epoch metrics.
        """
        cfg = self.config.training
        accum_steps = cfg.gradient_accumulation_steps

        # Build optimizer and scheduler
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler(self.optimizer, len(train_loader))

        self._fire_callbacks("on_train_start", trainer=self)

        final_metrics: dict[str, float] = {}

        for epoch in range(self.current_epoch, cfg.epochs):
            self.current_epoch = epoch
            self.method.train()
            tracker = MetricTracker()

            self._fire_callbacks("on_epoch_start", trainer=self, epoch=epoch)

            self.optimizer.zero_grad(set_to_none=True)

            self._current_loader_len = len(train_loader)

            for batch_idx, batch in enumerate(train_loader):
                batch = self._move_batch_to_device(batch)

                self._fire_callbacks("on_batch_start", trainer=self, batch_idx=batch_idx)

                # Forward with AMP
                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    outputs = self.method.training_step(batch)
                    loss = outputs["loss"] / accum_steps

                # Backward
                self.scaler.scale(loss).backward()

                # Optimizer step (with gradient accumulation)
                if (batch_idx + 1) % accum_steps == 0:
                    if cfg.max_grad_norm > 0:
                        self.scaler.unscale_(self.optimizer)
                        nn.utils.clip_grad_norm_(self.method.parameters(), cfg.max_grad_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad(set_to_none=True)

                    if self.scheduler is not None:
                        self.scheduler.step()

                raw_loss = outputs["loss"].item()
                tracker.update("loss", raw_loss)
                self.global_step += 1

                self._fire_callbacks(
                    "on_batch_end",
                    trainer=self,
                    batch_idx=batch_idx,
                    loss=raw_loss,
                    metrics={
                        k: v.item() for k, v in outputs.items() if isinstance(v, torch.Tensor)
                    },
                )

            final_metrics = tracker.compute()
            self._fire_callbacks("on_epoch_end", trainer=self, epoch=epoch, metrics=final_metrics)

        self._fire_callbacks("on_train_end", trainer=self)
        return final_metrics

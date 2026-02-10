"""Training callbacks: rich progress, smart checkpointing, metric tracking.

Uses ``rich`` for colored terminal output and ``tqdm.auto`` for Jupyter
notebook compatibility.
"""

from __future__ import annotations

import logging
import math
import os
import platform
import time
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import torch
from rich.console import Console
from rich.table import Table
from rich.text import Text
from rich.theme import Theme
from tqdm.auto import tqdm

logger = logging.getLogger(__name__)

# ─── Theme ───────────────────────────────────────────────────

_THEME = Theme(
    {
        "banner": "bold cyan",
        "header": "bold white",
        "key": "dim white",
        "val": "bold green",
        "sep": "dim cyan",
        "loss": "bold yellow",
        "lr": "magenta",
        "time": "blue",
        "best": "bold green",
        "improved": "bold green",
        "ckpt": "dim white",
        "done": "bold cyan",
    }
)

_console = Console(theme=_THEME, highlight=False)

_BANNER = r"""[banner]
  _____ _           _     ____ ____  _
 |  ___| | __ _ ___| |__ / ___/ ___|| |
 | |_  | |/ _` / __| '_ \___ \___ \| |
 |  _| | | (_| \__ \ | | |___) |__) | |___
 |_|   |_|\__,_|___/_| |_|____/____/|_____|[/banner]
"""


@runtime_checkable
class Callback(Protocol):
    """Hook into training loop events."""

    def on_train_start(self, trainer: Any) -> None: ...
    def on_train_end(self, trainer: Any) -> None: ...
    def on_epoch_start(self, trainer: Any, epoch: int) -> None: ...
    def on_epoch_end(self, trainer: Any, epoch: int, metrics: dict[str, float]) -> None: ...
    def on_batch_start(self, trainer: Any, batch_idx: int) -> None: ...
    def on_batch_end(
        self, trainer: Any, batch_idx: int, loss: float, metrics: dict[str, float]
    ) -> None: ...


# ─── TQDM + Rich Progress Callback ──────────────────────────


class TQDMProgressCallback:
    """Professional progress display using rich + tqdm.

    Features:
      - Colored ASCII banner on start
      - Rich table with experiment configuration
      - Per-batch tqdm bar with live metrics
      - Colored epoch summary lines
      - Rich summary table on completion
      - Jupyter-compatible via ``tqdm.auto``

    Args:
        total_epochs: Total number of training epochs.
    """

    _BAR_FMT = (
        "  [{bar:30}] {n_fmt}/{total_fmt}  "
        "{elapsed}<{remaining}  {postfix}"
    )

    def __init__(self, total_epochs: int = 100) -> None:
        self._total_epochs = total_epochs

        self._batch_bar: tqdm[int] | None = None
        self._epoch_start: float = 0.0
        self._train_start: float = 0.0
        self._batch_start: float = 0.0
        self._running_loss: float = 0.0
        self._running_count: int = 0
        self._best_loss: float = math.inf
        self._best_epoch: int = 0

    # ── lifecycle ──────────────────────────────────────────

    def on_train_start(self, trainer: Any) -> None:
        self._total_epochs = trainer.config.training.epochs
        self._train_start = time.perf_counter()

        cfg = trainer.config
        device = str(getattr(trainer, "device", "unknown"))
        amp = "on" if getattr(trainer, "use_amp", False) else "off"

        _console.print(_BANNER)

        info = Table(
            show_header=False,
            box=None,
            padding=(0, 2),
            pad_edge=True,
        )
        info.add_column("key", style="key", justify="right", min_width=14)
        info.add_column("val", style="val")
        info.add_row("Experiment", cfg.name)
        info.add_row("Method", cfg.training.method)
        info.add_row("Encoder", cfg.model.encoder)
        info.add_row("Dataset", cfg.data.dataset)
        info.add_row("Batch size", str(cfg.data.batch_size))
        info.add_row("Epochs", str(cfg.training.epochs))
        info.add_row("Device", device)
        info.add_row("AMP", amp)
        info.add_row("Platform", platform.node())

        _console.print(info)
        _console.rule(style="sep")
        _console.print()

    def on_train_end(self, trainer: Any) -> None:
        total_time = time.perf_counter() - self._train_start
        mins, secs = divmod(total_time, 60)

        _console.print()
        _console.rule("[done]TRAINING COMPLETE[/done]", style="sep")

        summary = Table(
            show_header=False,
            box=None,
            padding=(0, 2),
            pad_edge=True,
        )
        summary.add_column("key", style="key", justify="right", min_width=14)
        summary.add_column("val", style="val")
        summary.add_row("Total time", f"{int(mins)}m {secs:.1f}s")
        summary.add_row("Epochs", str(self._total_epochs))
        summary.add_row(
            "Best loss",
            f"{self._best_loss:.4f}  [dim](epoch {self._best_epoch + 1})[/dim]",
        )
        _console.print(summary)
        _console.rule(style="sep")

    # ── epoch ──────────────────────────────────────────────

    def on_epoch_start(self, trainer: Any, epoch: int) -> None:
        self._epoch_start = time.perf_counter()
        self._running_loss = 0.0
        self._running_count = 0

        total_batches = getattr(trainer, "_current_loader_len", None)
        self._batch_bar = tqdm(
            total=total_batches,
            desc=f"  Epoch {epoch + 1:>3d}/{self._total_epochs}",
            unit="step",
            bar_format=self._BAR_FMT,
            dynamic_ncols=True,
            leave=False,
        )

    def on_epoch_end(
        self, trainer: Any, epoch: int, metrics: dict[str, float]
    ) -> None:
        if self._batch_bar is not None:
            self._batch_bar.close()

        elapsed = time.perf_counter() - self._epoch_start
        avg_loss = metrics.get("loss", 0.0)
        lr = _get_lr(trainer)

        # Track best
        improved = ""
        if avg_loss < self._best_loss:
            self._best_loss = avg_loss
            self._best_epoch = epoch
            improved = "  [improved]*[/improved]"

        extra = {k: v for k, v in metrics.items() if k != "loss"}
        extra_parts = "".join(
            f"  [key]{k}:[/key] [val]{v:.4f}[/val]" for k, v in extra.items()
        )

        line = Text.from_markup(
            f"  [header]Epoch {epoch + 1:>3d}/{self._total_epochs}[/header]"
            f"  [sep]│[/sep]  [key]loss:[/key] [loss]{avg_loss:.4f}[/loss]"
            f"  [sep]│[/sep]  [key]lr:[/key] [lr]{lr:.2e}[/lr]"
            f"  [sep]│[/sep]  [time]{elapsed:>5.1f}s[/time]"
            f"{extra_parts}{improved}"
        )
        _console.print(line)

    # ── batch ──────────────────────────────────────────────

    def on_batch_start(self, trainer: Any, batch_idx: int) -> None:
        self._batch_start = time.perf_counter()

    def on_batch_end(
        self,
        trainer: Any,
        batch_idx: int,
        loss: float,
        metrics: dict[str, float],
    ) -> None:
        self._running_loss += loss
        self._running_count += 1
        avg = self._running_loss / self._running_count

        lr = _get_lr(trainer)
        batch_ms = (time.perf_counter() - self._batch_start) * 1000
        bs = getattr(trainer.config.data, "batch_size", 0)
        throughput = bs / (batch_ms / 1000) if batch_ms > 0 else 0

        if self._batch_bar is not None:
            self._batch_bar.set_postfix_str(
                f"loss: {loss:.4f}  avg: {avg:.4f}  "
                f"lr: {lr:.2e}  {throughput:,.0f} img/s"
            )
            self._batch_bar.update(1)


# ─── Smart Checkpoint Callback ───────────────────────────────


class SmartCheckpointCallback:
    """Saves only ``best`` and ``last`` checkpoints.

    Tracks a monitored metric and overwrites ``best.pt`` only when
    it improves. ``last.pt`` is overwritten every epoch.

    Args:
        save_dir: Directory for checkpoint files.
        monitor: Metric name to monitor for best model.
        mode: ``'min'`` or ``'max'``.
        save_last: Whether to save last checkpoint every epoch.
        verbose: Whether to print save messages.
    """

    def __init__(
        self,
        save_dir: str = "./checkpoints",
        monitor: str = "loss",
        mode: str = "min",
        save_last: bool = True,
        verbose: bool = True,
    ) -> None:
        self.save_dir = save_dir
        self.monitor = monitor
        self.mode = mode
        self.save_last = save_last
        self.verbose = verbose

        self._best_value: float = math.inf if mode == "min" else -math.inf
        self._best_epoch: int = -1

    def _is_improvement(self, value: float) -> bool:
        if self.mode == "min":
            return value < self._best_value
        return value > self._best_value

    def on_train_start(self, trainer: Any) -> None:
        os.makedirs(self.save_dir, exist_ok=True)

    def on_train_end(self, trainer: Any) -> None:
        if self.verbose:
            _console.print(
                f"  [ckpt]Checkpoints saved to {self.save_dir}/[/ckpt]"
            )
            _console.print(
                f"  [ckpt]Best: epoch {self._best_epoch + 1}  "
                f"{self.monitor}={self._best_value:.4f}[/ckpt]"
            )

    def on_epoch_start(self, trainer: Any, epoch: int) -> None:
        pass

    def on_epoch_end(
        self, trainer: Any, epoch: int, metrics: dict[str, float]
    ) -> None:
        state = self._build_state(trainer, epoch, metrics)

        if self.save_last:
            self._save(state, "last")

        current = metrics.get(self.monitor)
        if current is not None and self._is_improvement(current):
            prev = self._best_value
            self._best_value = current
            self._best_epoch = epoch
            self._save(state, "best")
            if self.verbose:
                _console.print(
                    f"  [best]>> best {self.monitor}: "
                    f"{prev:.4f} -> {current:.4f}[/best]"
                )

    def on_batch_start(self, trainer: Any, batch_idx: int) -> None:
        pass

    def on_batch_end(
        self,
        trainer: Any,
        batch_idx: int,
        loss: float,
        metrics: dict[str, float],
    ) -> None:
        pass

    def _build_state(
        self,
        trainer: Any,
        epoch: int,
        metrics: dict[str, float],
    ) -> dict[str, Any]:
        state: dict[str, Any] = {
            "epoch": epoch,
            "global_step": getattr(trainer, "global_step", 0),
            "metrics": metrics,
            "config": trainer.config,
        }
        method = getattr(trainer, "method", None)
        if method is not None and hasattr(method, "state_dict"):
            state["model"] = method.state_dict()
        opt = getattr(trainer, "optimizer", None)
        if opt is not None and hasattr(opt, "state_dict"):
            state["optimizer"] = opt.state_dict()
        sched = getattr(trainer, "scheduler", None)
        if sched is not None and hasattr(sched, "state_dict"):
            state["scheduler"] = sched.state_dict()
        scaler = getattr(trainer, "scaler", None)
        if scaler is not None and hasattr(scaler, "state_dict"):
            state["scaler"] = scaler.state_dict()
        state["best_value"] = self._best_value
        state["best_epoch"] = self._best_epoch
        return state

    def _save(self, state: dict[str, Any], tag: str) -> None:
        path = os.path.join(self.save_dir, f"{tag}.pt")
        torch.save(state, path)

    @staticmethod
    def load_checkpoint(
        path: str, trainer: Any, strict: bool = True
    ) -> dict[str, float]:
        """Load a checkpoint and restore trainer state.

        Args:
            path: Path to checkpoint file.
            trainer: Trainer to restore state into.
            strict: Whether to enforce strict model loading.

        Returns:
            The metrics dict from the checkpoint.
        """
        ckpt = torch.load(path, map_location="cpu", weights_only=False)

        if "model" in ckpt and hasattr(trainer, "method"):
            trainer.method.load_state_dict(ckpt["model"], strict=strict)
        if "optimizer" in ckpt and hasattr(trainer, "optimizer"):
            trainer.optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt and trainer.scheduler is not None:
            trainer.scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt and hasattr(trainer, "scaler"):
            trainer.scaler.load_state_dict(ckpt["scaler"])

        trainer.current_epoch = ckpt.get("epoch", 0) + 1
        trainer.global_step = ckpt.get("global_step", 0)

        logger.info(
            f"Resumed from checkpoint: {path} "
            f"(epoch {ckpt.get('epoch', '?')}, "
            f"step {ckpt.get('global_step', '?')})"
        )
        return ckpt.get("metrics", {})


# ─── Metric Tracker ──────────────────────────────────────────


@dataclass
class MetricTracker:
    """Tracks running averages of training metrics."""

    _sums: dict[str, float] = field(default_factory=dict)
    _counts: dict[str, int] = field(default_factory=dict)

    def update(self, key: str, value: float, n: int = 1) -> None:
        self._sums[key] = self._sums.get(key, 0.0) + value * n
        self._counts[key] = self._counts.get(key, 0) + n

    def compute(self) -> dict[str, float]:
        return {k: self._sums[k] / self._counts[k] for k in self._sums}

    def reset(self) -> None:
        self._sums.clear()
        self._counts.clear()


# ─── Legacy LoggingCallback ──────────────────────────────────


class LoggingCallback:
    """Plain-text logging callback for headless servers and CI.

    Args:
        log_every_n_steps: Log frequency in steps.
    """

    def __init__(self, log_every_n_steps: int = 10) -> None:
        self.log_every = log_every_n_steps
        self._epoch_start_time: float = 0.0

    def on_train_start(self, trainer: Any) -> None:
        logger.info("Training started")

    def on_train_end(self, trainer: Any) -> None:
        logger.info("Training finished")

    def on_epoch_start(self, trainer: Any, epoch: int) -> None:
        self._epoch_start_time = time.time()

    def on_epoch_end(
        self, trainer: Any, epoch: int, metrics: dict[str, float]
    ) -> None:
        elapsed = time.time() - self._epoch_start_time
        metrics_str = " | ".join(f"{k}: {v:.4f}" for k, v in metrics.items())
        logger.info(f"Epoch {epoch} | {elapsed:.1f}s | {metrics_str}")

    def on_batch_start(self, trainer: Any, batch_idx: int) -> None:
        pass

    def on_batch_end(
        self,
        trainer: Any,
        batch_idx: int,
        loss: float,
        metrics: dict[str, float],
    ) -> None:
        if (batch_idx + 1) % self.log_every == 0:
            lr = _get_lr(trainer)
            logger.info(
                f"  Step {batch_idx + 1} | loss: {loss:.4f} | lr: {lr:.6f}"
            )


# ─── Helpers ─────────────────────────────────────────────────


def _get_lr(trainer: Any) -> float:
    """Safely extract current learning rate from trainer."""
    opt = getattr(trainer, "optimizer", None)
    if opt is not None and hasattr(opt, "param_groups"):
        return opt.param_groups[0].get("lr", 0.0)
    return 0.0

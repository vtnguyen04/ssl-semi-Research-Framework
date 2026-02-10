"""Benchmarking utilities for measuring training throughput."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class BenchmarkResult:
    """Benchmark measurement result."""

    samples_per_second: float
    batches_per_second: float
    avg_batch_time_ms: float
    total_time_seconds: float
    total_samples: int
    device: str


def benchmark_forward(
    model: nn.Module,
    input_shape: tuple[int, ...],
    batch_size: int = 64,
    num_warmup: int = 10,
    num_iterations: int = 100,
    device: str = "cpu",
) -> BenchmarkResult:
    """Benchmark model forward pass throughput.

    Args:
        model: Model to benchmark.
        input_shape: Shape of a single input (C, H, W).
        batch_size: Batch size for benchmarking.
        num_warmup: Warmup iterations (not measured).
        num_iterations: Measured iterations.
        device: Device to benchmark on.

    Returns:
        BenchmarkResult with throughput metrics.
    """
    dev = torch.device(device)
    model = model.to(dev)
    model.eval()

    dummy_input = torch.randn(batch_size, *input_shape, device=dev)

    # Warmup
    with torch.no_grad():
        for _ in range(num_warmup):
            model(dummy_input)

    if dev.type == "cuda":
        torch.cuda.synchronize()

    # Benchmark
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(num_iterations):
            model(dummy_input)

    if dev.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start
    total_samples = batch_size * num_iterations

    return BenchmarkResult(
        samples_per_second=total_samples / elapsed,
        batches_per_second=num_iterations / elapsed,
        avg_batch_time_ms=(elapsed / num_iterations) * 1000,
        total_time_seconds=elapsed,
        total_samples=total_samples,
        device=device,
    )

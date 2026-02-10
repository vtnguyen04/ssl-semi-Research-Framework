"""Benchmark script for measuring encoder throughput."""

from __future__ import annotations

import argparse
import logging

# Register plugins
import flashssl.models.encoders.resnet  # noqa: F401
import flashssl.models.encoders.vit  # noqa: F401
from flashssl.core.registry import get, list_plugins
from flashssl.perf.benchmark import benchmark_forward


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger = logging.getLogger(__name__)

    parser = argparse.ArgumentParser(description="FlashSSL Encoder Benchmark")
    parser.add_argument("--encoder", type=str, default=None, help="Encoder name to benchmark")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--image-size", type=int, default=32, help="Image size")
    parser.add_argument("--iterations", type=int, default=100, help="Number of iterations")
    parser.add_argument("--device", type=str, default="cpu", help="Device")
    args = parser.parse_args()

    # Determine which encoders to benchmark
    available = list_plugins("encoder").get("encoder", [])
    encoders_to_test = [args.encoder] if args.encoder else available

    logger.info("=" * 60)
    logger.info("FlashSSL Encoder Benchmark")
    logger.info(f"  Image size: {args.image_size}x{args.image_size}")
    logger.info(f"  Batch size: {args.batch_size}")
    logger.info(f"  Iterations: {args.iterations}")
    logger.info(f"  Device: {args.device}")
    logger.info("=" * 60)

    for name in encoders_to_test:
        try:
            encoder_cls = get("encoder", name)
            encoder = encoder_cls()
            result = benchmark_forward(
                model=encoder,
                input_shape=(3, args.image_size, args.image_size),
                batch_size=args.batch_size,
                num_iterations=args.iterations,
                device=args.device,
            )
            logger.info(f"\n  {name}:")
            logger.info(f"    Throughput: {result.samples_per_second:.0f} samples/sec")
            logger.info(f"    Avg batch: {result.avg_batch_time_ms:.2f} ms")
            logger.info(f"    Total: {result.total_time_seconds:.2f} s")
        except Exception as e:
            logger.warning(f"  {name}: FAILED ({e})")

    logger.info("\n" + "=" * 60)


if __name__ == "__main__":
    main()

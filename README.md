# FlashSSL

High-performance Self-Supervised & Semi-Supervised Learning framework for multimodal research.

## Features

- **Plugin-based architecture** — add new algorithms, losses, augmentations without modifying core
- **Performance-first** — AMP, prefetching, pinned memory, `torch.compile`, gradient accumulation
- **Multimodal ready** — image, text, audio, video modality abstractions
- **Research ergonomics** — structured configs, reproducibility, callbacks, easy ablations

## Quick Start

```bash
# Install
uv sync

# Run tests
uv run pytest tests/ -v

# Lint
uv run ruff check src/ tests/

# Train SimCLR on CIFAR-10
uv run python scripts/train.py --config configs/simclr_cifar10.yaml
```

## License

MIT

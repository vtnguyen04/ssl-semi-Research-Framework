# FlashSSL

Self-Supervised & Semi-Supervised Learning framework for multimodal research.

## Features

- **Plugin-based architecture** — add new algorithms, losses, augmentations without modifying core.
- **Performance-first** — Mixed Precision (AMP), prefetching, `torch.compile`, gradient accumulation.
- **Multimodal ready** — built-in support for Image, Text, and Cross-modal (CLIP) tasks.
- **Research ergonomics** — structured YAML configs, reproducibility, and flexible callbacks.

## Quick Start

### Installation
```bash
# Clone and install dependencies
git clone https://github.com/your-repo/flashssl.git
cd flashssl
uv sync
```

### Run Training
```bash
# Train SimCLR on CIFAR-10
uv run python scripts/train.py --config configs/simclr_cifar10.yaml

# Override parameters from CLI
uv run python scripts/train.py --config configs/simclr_cifar10.yaml --epochs 200 --batch-size 512
```

## Detailed Usage

### CLI Arguments
| Argument | Description |
| :--- | :--- |
| `--config` | Path to the YAML configuration file (Required). |
| `--epochs` | Override the number of training epochs. |
| `--batch-size` | Override the batch size. |
| `--device` | Set training device (e.g., `cuda:0`, `cpu`, `auto`). |

### Configuration
Configs are structured into logical blocks. See `configs/simclr_cifar10.yaml` for an example:
- `data`: Dataset name, size, augmentation type, and loaders.
- `model`: Backbone encoder and projection head settings.
- `training`: Optimizer, scheduler, learning rate, and checkpoints.
- `perf`: Performance flags (AMP, `torch.compile`).

## Extending the Framework

FlashSSL uses a **Registry System** making it easy to plug in custom components.

### 1. Add a New Algorithm (Method)
Create a file in `src/flashssl/methods/` and use the `@register` decorator:
```python
from flashssl.core.registry import register
from flashssl.methods.base import BaseMethod

@register("method", "my_ssl_algorithm")
class MyAlgorithm(BaseMethod):
    def training_step(self, batch):
        # Your custom logic here
        return {"loss": loss}
```

### 2. Add a Custom Dataset
Register your dataset adapter in `src/flashssl/data/adapters/`:
```python
@register("dataset", "my_custom_data")
class MyDataAdapter:
    def get_dataset(self, split, transform=None):
        # Return a torch.utils.data.Dataset
        pass
```

### 3. Custom Augmentations
Register new pipelines in `src/flashssl/data/augmentations/`:
```python
@register("augmentation", "my_aug")
class MyAug(nn.Module):
    def forward(self, x):
        return [transform(x) for _ in range(self.num_views)]
```

## Available Plugins

- **Methods**: `simclr`, `byol`, `dino`, `ibot`, `clip`, `fixmatch`.
- **Encoders**: `resnet18`, `vit_tiny`, `vit_small`, `vit_base`.
- **Datasets**: `cifar10` (more coming soon).

## License

MIT
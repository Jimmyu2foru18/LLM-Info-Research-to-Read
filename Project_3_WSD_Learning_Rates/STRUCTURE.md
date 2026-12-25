# Project 3: Structured Markdown Skeleton

This document defines the file structure, code skeleton, and content placeholders for implementing Project 3: Benchmark WSD vs. Cosine Learning Rates.

## Directory Structure

```
project-3/
├── wsd_scheduler.py         # WSD learning rate scheduler (warmup → stable → decay)
├── cosine_scheduler.py      # Cosine decay learning rate scheduler (baseline)
├── train_wsd.py             # Main training script (Hugging Face transformers + CLI)
├── sweep_configs.yaml       # 2 schedules × 3 seeds × 2 model configs = 12 runs
├── requirements.txt         # Python dependencies
├── data/
│   └── wikitext-2/          # Downloaded WikiText-2 dataset (gitignored)
├── results/
│   ├── wsd_small_42/
│   │   ├── checkpoints/
│   │   ├── logs/
│   │   └── metrics.json
│   ├── wsd_small_123/
│   ├── wsd_small_456/
│   ├── wsd_medium_42/
│   ├── wsd_medium_123/
│   ├── wsd_medium_456/
│   ├── cosine_small_42/
│   ├── cosine_small_123/
│   ├── cosine_small_456/
│   ├── cosine_medium_42/
│   ├── cosine_medium_123/
│   ├── cosine_medium_456/
│   └── summary.json         # Aggregated results across all 12 runs
├── plots/
│   ├── loss_curves.png
│   ├── lr_curves.png
│   └── perplexity_comparison.png
├── REPORT.md                # Final schedule comparison report
└── .gitignore
```

---

## File: `requirements.txt`

```text
torch
transformers
datasets
pyyaml
matplotlib
numpy
tqdm
```

---

## File: `sweep_configs.yaml`

```yaml
# Project 3: WSD vs. Cosine Learning Rate Benchmark Configuration
# Based on Paper 6: UNDERSTANDING WARMUP-STABLE-DECAY LEARNING RATES (Wang et al., 2024)

dataset:
  name: "wikitext-2"
  block_size: 128

schedules:
  - name: "wsd"
    type: "wsd"
    description: "Warmup → Stable (constant high LR) → Decay"
  - name: "cosine"
    type: "cosine"
    description: "Cosine decay with warmup"

model_configs:
  - name: "small"
    model_type: "gpt2"
    config_overrides:
      n_layer: 4
      n_head: 4
      n_embd: 256
    approx_params: 1000000

  - name: "medium"
    model_type: "gpt2"
    config_overrides:
      n_layer: 8
      n_head: 8
      n_embd: 512
    approx_params: 5000000

seeds:
  - 42
  - 123
  - 456

training:
  batch_size: 32
  max_steps: 5000
  warmup_steps: 250  # 5% of total steps
  peak_learning_rate: 0.001
  min_learning_rate: 0.0001
  device: "cpu"  # or "cuda" if GPU available

# WSD-specific parameters
wsd:
  stable_phase_fraction: 0.90  # 90% of steps in stable phase
  decay_phase_fraction: 0.10   # 10% of steps in decay phase

# Cosine-specific parameters
cosine:
  decay_fraction: 0.95  # 95% of steps in cosine decay (after warmup)
```

---

## File: `wsd_scheduler.py` (Code Skeleton)

```python
"""
wsd_scheduler.py
Warmup-Stable-Decay (WSD) learning rate scheduler.

Based on Paper 6: UNDERSTANDING WARMUP-STABLE-DECAY LEARNING RATES
(Wang et al., 2024, arXiv:2410.05192)

The WSD schedule has three phases:
1. Warmup: Linear increase from 0 to peak LR
2. Stable: Constant peak LR (can continue indefinitely)
3. Decay: Rapid LR decay to min LR
"""

import math
from torch.optim.lr_scheduler import _LRScheduler


class WSDScheduler(_LRScheduler):
    """
    Warmup-Stable-Decay learning rate scheduler.
    
    Args:
        optimizer: Wrapped optimizer.
        warmup_steps: Number of warmup steps.
        stable_steps: Number of stable (constant LR) steps.
        decay_steps: Number of decay steps.
        peak_lr: Peak learning rate (after warmup).
        min_lr: Minimum learning rate (after decay).
        last_epoch: The index of the last epoch.
    """
    def __init__(self, optimizer, warmup_steps, stable_steps, decay_steps,
                 peak_lr, min_lr=0.0, last_epoch=-1):
        self.warmup_steps = warmup_steps
        self.stable_steps = stable_steps
        self.decay_steps = decay_steps
        self.peak_lr = peak_lr
        self.min_lr = min_lr
        self.total_steps = warmup_steps + stable_steps + decay_steps
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = self.last_epoch

        # Phase 1: Warmup
        if step < self.warmup_steps:
            return [self.peak_lr * step / self.warmup_steps for _ in self.base_lrs]

        # Phase 2: Stable (constant peak LR)
        elif step < self.warmup_steps + self.stable_steps:
            return [self.peak_lr for _ in self.base_lrs]

        # Phase 3: Decay
        else:
            decay_progress = (step - self.warmup_steps - self.stable_steps) / self.decay_steps
            decay_progress = min(decay_progress, 1.0)
            # Linear decay from peak to min
            lr = self.peak_lr + (self.min_lr - self.peak_lr) * decay_progress
            return [lr for _ in self.base_lrs]


def get_wsd_scheduler(optimizer, total_steps, peak_lr, min_lr=0.0,
                      warmup_fraction=0.05, stable_fraction=0.90, decay_fraction=0.10):
    """
    Factory function to create a WSD scheduler.
    
    Args:
        optimizer: Wrapped optimizer.
        total_steps: Total number of training steps.
        peak_lr: Peak learning rate.
        min_lr: Minimum learning rate.
        warmup_fraction: Fraction of steps for warmup.
        stable_fraction: Fraction of steps for stable phase.
        decay_fraction: Fraction of steps for decay phase.
    
    Returns:
        WSDScheduler instance.
    """
    warmup_steps = int(total_steps * warmup_fraction)
    stable_steps = int(total_steps * stable_fraction)
    decay_steps = total_steps - warmup_steps - stable_steps

    return WSDScheduler(
        optimizer=optimizer,
        warmup_steps=warmup_steps,
        stable_steps=stable_steps,
        decay_steps=decay_steps,
        peak_lr=peak_lr,
        min_lr=min_lr,
    )
```

---

## File: `cosine_scheduler.py` (Code Skeleton)

```python
"""
cosine_scheduler.py
Cosine decay learning rate scheduler with warmup.

Baseline for comparison with WSD schedule in Project 3.
"""

import math
from torch.optim.lr_scheduler import _LRScheduler


class CosineScheduler(_LRScheduler):
    """
    Cosine decay learning rate scheduler with linear warmup.
    
    Args:
        optimizer: Wrapped optimizer.
        warmup_steps: Number of warmup steps.
        total_steps: Total number of training steps.
        peak_lr: Peak learning rate (after warmup).
        min_lr: Minimum learning rate (after decay).
        last_epoch: The index of the last epoch.
    """
    def __init__(self, optimizer, warmup_steps, total_steps,
                 peak_lr, min_lr=0.0, last_epoch=-1):
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.peak_lr = peak_lr
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = self.last_epoch

        # Phase 1: Warmup
        if step < self.warmup_steps:
            return [self.peak_lr * step / self.warmup_steps for _ in self.base_lrs]

        # Phase 2: Cosine decay
        else:
            decay_progress = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            decay_progress = min(decay_progress, 1.0)
            # Cosine annealing from peak to min
            lr = self.min_lr + (self.peak_lr - self.min_lr) * 0.5 * (
                1.0 + math.cos(math.pi * decay_progress)
            )
            return [lr for _ in self.base_lrs]


def get_cosine_scheduler(optimizer, total_steps, peak_lr, min_lr=0.0,
                         warmup_fraction=0.05):
    """
    Factory function to create a cosine decay scheduler.
    
    Args:
        optimizer: Wrapped optimizer.
        total_steps: Total number of training steps.
        peak_lr: Peak learning rate.
        min_lr: Minimum learning rate.
        warmup_fraction: Fraction of steps for warmup.
    
    Returns:
        CosineScheduler instance.
    """
    warmup_steps = int(total_steps * warmup_fraction)

    return CosineScheduler(
        optimizer=optimizer,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        peak_lr=peak_lr,
        min_lr=min_lr,
    )
```

---

## File: `train_wsd.py` (Code Skeleton)

```python
"""
train_wsd.py
Train a language model with WSD or cosine learning rate schedule (Project 3).

Usage:
    python train_wsd.py --config sweep_configs.yaml --schedule wsd --model small --seed 42
    python train_wsd.py --config sweep_configs.yaml --schedule cosine --model medium --seed 123
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import yaml
from tqdm import tqdm

# Import schedulers
from wsd_scheduler import WSDScheduler, get_wsd_scheduler
from cosine_scheduler import CosineScheduler, get_cosine_scheduler


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def load_wikitext2(tokenizer, block_size, split="train"):
    """Load and tokenize WikiText-2 dataset."""
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    texts = [example["text"] for example in dataset if example["text"].strip()]

    # Tokenize all texts
    encodings = tokenizer(
        texts,
        truncation=True,
        max_length=block_size,
        padding="max_length",
        return_tensors="pt",
    )

    input_ids = encodings["input_ids"]
    labels = input_ids.clone()

    return torch.utils.data.TensorDataset(input_ids, labels)


def create_data_loaders(tokenizer, block_size, batch_size, train_split=0.9):
    """Create train and validation data loaders."""
    full_dataset = load_wikitext2(tokenizer, block_size, split="train")

    train_size = int(train_split * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_subset, val_subset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def evaluate(model, val_loader, device, max_batches=100):
    """Evaluate model on validation set."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for i, (input_ids, labels) in enumerate(val_loader):
            if i >= max_batches:
                break
            input_ids = input_ids.to(device)
            labels = labels.to(device)

            outputs = model(input_ids, labels=labels)
            loss = outputs.loss
            total_loss += loss.item() * input_ids.numel()
            total_tokens += input_ids.numel()

    model.train()
    avg_loss = total_loss / max(total_tokens, 1)
    perplexity = math.exp(avg_loss) if avg_loss < 100 else float('inf')

    return avg_loss, perplexity


def train_model(config, schedule_config, model_config, seed, output_dir):
    """Train a single model configuration with a given schedule."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device(config["training"]["device"])
    block_size = config["dataset"]["block_size"]
    batch_size = config["training"]["batch_size"]
    max_steps = config["training"]["max_steps"]
    peak_lr = config["training"]["peak_learning_rate"]
    min_lr = config["training"]["min_learning_rate"]
    warmup_steps = config["training"]["warmup_steps"]

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    model_config_obj = AutoConfig.from_pretrained(
        model_config["model_type"],
        **model_config["config_overrides"]
    )
    model = AutoModelForCausalLM.from_config(model_config_obj).to(device)

    print(f"Model {model_config['name']}: {sum(p.numel() for p in model.parameters()):,} parameters")

    # Create data loaders
    train_loader, val_loader = create_data_loaders(tokenizer, block_size, batch_size)

    # Create optimizer and scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak_lr)

    schedule_type = schedule_config["type"]
    if schedule_type == "wsd":
        scheduler = get_wsd_scheduler(
            optimizer=optimizer,
            total_steps=max_steps,
            peak_lr=peak_lr,
            min_lr=min_lr,
            warmup_fraction=config["wsd"]["stable_phase_fraction"] if "stable_phase_fraction" in config["wsd"] else 0.05,
            stable_fraction=config["wsd"]["stable_phase_fraction"],
            decay_fraction=config["wsd"]["decay_phase_fraction"],
        )
    elif schedule_type == "cosine":
        scheduler = get_cosine_scheduler(
            optimizer=optimizer,
            total_steps=max_steps,
            peak_lr=peak_lr,
            min_lr=min_lr,
            warmup_fraction=config["cosine"]["decay_fraction"] if "decay_fraction" in config["cosine"] else 0.05,
        )
    else:
        print(f"Unknown schedule type: {schedule_type}")
        sys.exit(1)

    # Training loop
    model.train()
    step = 0
    history = {"train_loss": [], "val_loss": [], "val_perplexity": [], "lr": [], "steps": []}

    start_time = time.time()

    train_iter = iter(train_loader)

    while step < max_steps:
        try:
            input_ids, labels = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            input_ids, labels = next(train_iter)

        input_ids = input_ids.to(device)
        labels = labels.to(device)

        outputs = model(input_ids, labels=labels)
        loss = outputs.loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()

        step += 1

        if step % 100 == 0:
            val_loss, val_perplexity = evaluate(model, val_loader, device)
            current_lr = scheduler.get_last_lr()[0]
            history["train_loss"].append(loss.item())
            history["val_loss"].append(val_loss)
            history["val_perplexity"].append(val_perplexity)
            history["lr"].append(current_lr)
            history["steps"].append(step)
            print(f"Step {step}, train_loss {loss.item():.4f}, "
                  f"val_loss {val_loss:.4f}, val_ppl {val_perplexity:.2f}, lr {current_lr:.6f}")

    # Final evaluation
    final_val_loss, final_val_perplexity = evaluate(model, val_loader, device, max_batches=200)
    elapsed = time.time() - start_time

    # Save results
    run_dir = Path(output_dir) / f"{schedule_type}_{model_config['name']}_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(run_dir / "checkpoint")
    tokenizer.save_pretrained(run_dir / "checkpoint")

    with open(run_dir / "metrics.json", "w") as f:
        json.dump({
            "schedule": schedule_type,
            "model": model_config["name"],
            "seed": seed,
            "params": sum(p.numel() for p in model.parameters()),
            "max_steps": max_steps,
            "final_val_loss": final_val_loss,
            "final_val_perplexity": final_val_perplexity,
            "elapsed_seconds": elapsed,
        }, f, indent=2)

    with open(run_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"Run complete: {schedule_type} @ {model_config['name']} seed {seed}")
    print(f"  Final val_loss: {final_val_loss:.4f}")
    print(f"  Final val_perplexity: {final_val_perplexity:.2f}")
    print(f"  Elapsed: {elapsed:.1f}s")

    return {
        "schedule": schedule_type,
        "model": model_config["name"],
        "seed": seed,
        "final_val_loss": final_val_loss,
        "final_val_perplexity": final_val_perplexity,
        "elapsed_seconds": elapsed,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train WSD vs. cosine experiment")
    parser.add_argument("--config", type=str, default="sweep_configs.yaml",
                        help="Path to sweep config YAML")
    parser.add_argument("--schedule", type=str, required=True,
                        help="Schedule: wsd or cosine")
    parser.add_argument("--model", type=str, required=True,
                        help="Model config: small or medium")
    parser.add_argument("--seed", type=int, required=True,
                        help="Random seed")
    parser.add_argument("--output", type=str, default="results",
                        help="Output directory for results")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Find schedule config
    schedule_configs = {s["name"]: s for s in config["schedules"]}
    if args.schedule not in schedule_configs:
        print(f"Unknown schedule: {args.schedule}. Available: {list(schedule_configs.keys())}")
        sys.exit(1)

    # Find model config
    model_configs = {m["name"]: m for m in config["model_configs"]}
    if args.model not in model_configs:
        print(f"Unknown model: {args.model}. Available: {list(model_configs.keys())}")
        sys.exit(1)

    train_model(config, schedule_configs[args.schedule], model_configs[args.model], args.seed, args.output)


if __name__ == "__main__":
    main()
```

---

## File: `REPORT.md` (Template)

```markdown
# Project 3 Report: WSD vs. Cosine Learning Rate Benchmark

## Experiment Setup
- **Dataset:** WikiText-2 (~2M words)
- **Framework:** PyTorch, Hugging Face `transformers` (GPT-2 style)
- **Compute:** CPU / low-VRAM GPU
- **Schedules:** 2 (WSD, cosine decay)
- **Model configs:** 2 (small ~1M, medium ~5M parameters)
- **Seeds:** 3 (42, 123, 456)
- **Total runs:** 12
- **Max steps:** 5,000 per run

## Results Summary

| Schedule | Model | Seed | Final Val Loss | Final Val Perplexity | Elapsed (s) |
|----------|-------|------|----------------|---------------------|-------------|
| WSD | Small | 42 |  |  |  |
| WSD | Small | 123 |  |  |  |
| WSD | Small | 456 |  |  |  |
| WSD | Medium | 42 |  |  |  |
| WSD | Medium | 123 |  |  |  |
| WSD | Medium | 456 |  |  |  |
| Cosine | Small | 42 |  |  |  |
| Cosine | Small | 123 |  |  |  |
| Cosine | Small | 456 |  |  |  |
| Cosine | Medium | 42 |  |  |  |
| Cosine | Medium | 123 |  |  |  |
| Cosine | Medium | 456 |  |  |  |

## WSD vs. Cosine Analysis

**Question:** Does WSD outperform cosine decay at the same compute budget?

**Finding:** [Insert conclusion]

**Stability analysis:** [Insert observations on loss oscillations during stable vs. decay phases]

**Final perplexity comparison:** [Insert comparison of mean perplexity across seeds]

## River Valley Landscape Observations

Paper 6 hypothesizes a river valley loss landscape where:
- Stable phase: high LR causes oscillations but fast progress along the river
- Decay phase: low LR reduces oscillations, reveals true progress

**Observation:** [Insert whether your results show the expected WSD loss curve pattern]

## WSD-S Variant (Optional)

[If implemented: results of WSD-S variant, comparison with WSD and cosine]

## Plots

- `plots/loss_curves.png` — Validation loss vs. steps for WSD vs. cosine
- `plots/lr_curves.png` — Learning rate vs. steps for WSD vs. cosine
- `plots/perplexity_comparison.png` — Final perplexity comparison by schedule and model

## Conclusion

[Insert summary of whether WSD provides advantages over cosine decay at small scale, and implications for larger training runs]
```

---

## File: `.gitignore`

```
data/
results/
plots/
__pycache__/
*.pyc
.env
.DS_Store
```

---

## Execution Checklist

- [ ] Create `project-3/` directory
- [ ] Write `requirements.txt` and install dependencies
- [ ] Write `sweep_configs.yaml` with 2 schedules × 3 seeds × 2 model configs
- [ ] Write `wsd_scheduler.py` (Warmup → Stable → Decay)
- [ ] Write `cosine_scheduler.py` (Cosine decay baseline)
- [ ] Write `train_wsd.py` (Hugging Face `transformers` model + training loop + CLI)
- [ ] Download WikiText-2 and validate data pipeline
- [ ] Run smoke test: 1 configuration (wsd, small, seed 42)
- [ ] Fix any bugs, verify checkpoint saving and logging
- [ ] Run remaining 11 configurations
- [ ] Collect results into `results/summary.json`
- [ ] Generate plots in `plots/`
- [ ] Write `REPORT.md` with schedule comparison and analysis
- [ ] Optional: Implement WSD-S variant
- [ ] Review against success criteria

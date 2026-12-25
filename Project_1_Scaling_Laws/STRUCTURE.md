# Project 1: Structured Markdown Skeleton

This document defines the file structure, code skeleton, and content placeholders for implementing Project 1: Verify Scaling Laws with Small Models.

## Directory Structure

```
project-1/
├── train_scale.py          # Main training script (nanoGPT-style transformer)
├── sweep_configs.yaml      # Model configs × token budgets (8 runs)
├── requirements.txt        # Python dependencies
├── data/
│   └── wikitext-2/         # Downloaded dataset (gitignored)
├── results/
│   ├── run_XS_50k/
│   │   ├── checkpoints/
│   │   ├── logs/
│   │   └── metrics.json
│   ├── run_XS_200k/
│   ├── run_S_50k/
│   ├── run_S_200k/
│   ├── run_M_50k/
│   ├── run_M_200k/
│   ├── run_L_50k/
│   └── run_L_200k/
│   └── summary.json        # Aggregated results across all runs
├── plots/
│   ├── loss_vs_compute.png
│   ├── loss_vs_model_size.png
│   └── loss_vs_tokens.png
├── REPORT.md               # Final findings report
└── .gitignore
```

---

## File: `requirements.txt`

```text
torch
datasets
tokenizers
pyyaml
matplotlib
numpy
tqdm
```

---

## File: `sweep_configs.yaml`

```yaml
# Project 1: Scaling Law Sweep Configuration
# Based on Kaplan et al. (2020) and Hoffmann et al. (2022)

dataset:
  name: "wikitext-2"
  block_size: 128
  vocab_size: 50257

token_budgets:
  - 50000
  - 200000

training:
  batch_size: 32
  learning_rate: 0.001
  optimizer: "adamw"
  device: "cpu"  # or "cuda" if GPU available

models:
  - name: "XS"
    n_layers: 2
    n_heads: 2
    n_embd: 128
    approx_params: 500000

  - name: "S"
    n_layers: 4
    n_heads: 4
    n_embd: 256
    approx_params: 1500000

  - name: "M"
    n_layers: 6
    n_heads: 6
    n_embd: 384
    approx_params: 3000000

  - name: "L"
    n_layers: 8
    n_heads: 8
    n_embd: 512
    approx_params: 5000000
```

---

## File: `train_scale.py` (Code Skeleton)

```python
"""
train_scale.py
Train a nanoGPT-style decoder-only transformer on WikiText-2
for scaling law verification (Project 1).

Usage:
    python train_scale.py --config sweep_configs.yaml --model XS --tokens 50000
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
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
import yaml
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Model Architecture (nanoGPT-style decoder-only transformer)
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    """Single-head self-attention with causal mask."""
    def __init__(self, n_embd, n_head, block_size, dropout=0.0):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.block_size = block_size

        self.key = nn.Linear(n_embd, n_embd)
        self.query = nn.Linear(n_embd, n_embd)
        self.value = nn.Linear(n_embd, n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

        self.register_buffer(
            "bias",
            torch.tril(torch.ones(block_size, block_size)).view(1, 1, block_size, block_size),
        )

    def forward(self, x):
        B, T, C = x.size()
        k = self.key(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q = self.query(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.value(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
        att = torch.softmax(att, dim=-1)
        att = self.dropout(att)

        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        y = self.dropout(self.proj(y))
        return y


class MLP(nn.Module):
    def __init__(self, n_embd, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Transformer block: attention + MLP with residual connections."""
    def __init__(self, n_embd, n_head, block_size, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class NanoGPT(nn.Module):
    """Decoder-only GPT-style language model."""
    def __init__(self, vocab_size, n_layers, n_heads, n_embd, block_size, dropout=0.0):
        super().__init__()
        self.block_size = block_size

        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.position_embedding = nn.Embedding(block_size, n_embd)
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            Block(n_embd, n_heads, block_size, dropout)
            for _ in range(n_layers)
        ])

        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.size()
        assert T <= self.block_size, f"Sequence length {T} exceeds block size {self.block_size}"

        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device))
        x = self.dropout(tok_emb + pos_emb)

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss

    @torch.no_grad()
    def estimate_loss(self, train_loader, val_loader, eval_iters):
        out = {}
        self.eval()
        for split, loader in [("train", train_loader), ("val", val_loader)]:
            losses = []
            for i, batch in enumerate(loader):
                if i >= eval_iters:
                    break
                x, y = batch
                _, loss = self(x, y)
                losses.append(loss.item())
            out[split] = np.mean(losses)
        self.train()
        return out

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def load_wikitext2(tokenizer, block_size, split="train"):
    """Load and tokenize WikiText-2 dataset."""
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    texts = [example["text"] for example in dataset if example["text"].strip()]

    encodings = tokenizer.encode_batch(texts)
    token_ids = [enc.ids for enc in encodings]

    # Concatenate and chunk into block_size sequences
    all_tokens = [t for seq in token_ids for t in seq]
    num_blocks = len(all_tokens) // block_size
    all_tokens = all_tokens[: num_blocks * block_size]

    input_ids = torch.tensor(all_tokens, dtype=torch.long).view(num_blocks, block_size)
    targets = input_ids.clone()

    return torch.utils.data.TensorDataset(input_ids, targets)


def create_data_loaders(tokenizer, block_size, batch_size, train_split=0.9):
    train_ds = load_wikitext2(tokenizer, block_size, split="train")
    val_ds = load_wikitext2(tokenizer, block_size, split="test")

    train_size = int(train_split * len(train_ds))
    val_size = len(train_ds) - train_size
    train_subset, _ = torch.utils.data.random_split(train_ds, [train_size, val_size])

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_model(config, model_config, token_budget, output_dir):
    """Train a single model configuration for a given token budget."""
    device = torch.device(config["training"]["device"])
    block_size = config["dataset"]["block_size"]
    batch_size = config["training"]["batch_size"]
    lr = config["training"]["learning_rate"]

    # Initialize tokenizer (GPT-2 BPE)
    tokenizer = Tokenizer(BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = Whitespace()
    # Note: In production, train or load a pretrained BPE tokenizer here.

    train_loader, val_loader = create_data_loaders(tokenizer, block_size, batch_size)

    # Initialize model
    model = NanoGPT(
        vocab_size=config["dataset"]["vocab_size"],
        n_layers=model_config["n_layers"],
        n_heads=model_config["n_heads"],
        n_embd=model_config["n_embd"],
        block_size=block_size,
    ).to(device)

    print(f"Model {model_config['name']}: {model.count_params():,} parameters")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    # Training loop
    model.train()
    tokens_seen = 0
    step = 0
    history = {"train_loss": [], "val_loss": [], "tokens": [], "steps": []}

    start_time = time.time()

    while tokens_seen < token_budget:
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits, loss = model(x, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            tokens_seen += x.numel()
            step += 1

            if step % 100 == 0:
                metrics = model.estimate_loss(train_loader, val_loader, eval_iters=50)
                history["train_loss"].append(metrics["train"])
                history["val_loss"].append(metrics["val"])
                history["tokens"].append(tokens_seen)
                history["steps"].append(step)
                print(f"Step {step}, tokens {tokens_seen}, "
                      f"train_loss {metrics['train']:.4f}, val_loss {metrics['val']:.4f}")

            if tokens_seen >= token_budget:
                break

    # Final evaluation
    final_metrics = model.estimate_loss(train_loader, val_loader, eval_iters=100)
    elapsed = time.time() - start_time

    # Save results
    run_dir = Path(output_dir) / f"run_{model_config['name']}_{token_budget}"
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.save(model.state_dict(), run_dir / "model.pt")
    with open(run_dir / "metrics.json", "w") as f:
        json.dump({
            "model": model_config["name"],
            "params": model.count_params(),
            "token_budget": token_budget,
            "tokens_seen": tokens_seen,
            "steps": step,
            "train_loss": final_metrics["train"],
            "val_loss": final_metrics["val"],
            "elapsed_seconds": elapsed,
        }, f, indent=2)

    with open(run_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)

    print(f"Run complete: {model_config['name']} @ {token_budget} tokens")
    print(f"  Final val_loss: {final_metrics['val']:.4f}")
    print(f"  Elapsed: {elapsed:.1f}s")

    return final_metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train scaling law experiment")
    parser.add_argument("--config", type=str, default="sweep_configs.yaml",
                        help="Path to sweep config YAML")
    parser.add_argument("--model", type=str, required=True,
                        help="Model name (XS, S, M, L)")
    parser.add_argument("--tokens", type=int, required=True,
                        help="Token budget (e.g. 50000, 200000)")
    parser.add_argument("--output", type=str, default="results",
                        help="Output directory for results")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    model_configs = {m["name"]: m for m in config["models"]}
    if args.model not in model_configs:
        print(f"Unknown model: {args.model}. Available: {list(model_configs.keys())}")
        sys.exit(1)

    train_model(config, model_configs[args.model], args.tokens, args.output)


if __name__ == "__main__":
    main()
```

---

## File: `REPORT.md` (Template)

```markdown
# Project 1 Report: Verify Scaling Laws with Small Models

## Experiment Setup
- **Dataset:** WikiText-2 (~2M words)
- **Framework:** PyTorch, nanoGPT-style decoder-only transformer
- **Compute:** CPU / low-VRAM GPU
- **Models:** 4 configurations (XS, S, M, L), ~500K to ~5M parameters
- **Token budgets:** 50K and 200K per model
- **Total runs:** 8

## Results Summary

| Model | Params | 50K tokens (val loss) | 200K tokens (val loss) |
|-------|--------|----------------------|------------------------|
| XS | ~500K |  |  |
| S | ~1.5M |  |  |
| M | ~3M |  |  |
| L | ~5M |  |  |

## Power-Law Fits

Fit validation loss to L(N) ∝ N⁻ᵅ, L(D) ∝ D⁻ᵅ, L(C) ∝ C⁻ᵅ using log-log regression.

| Relationship | Fitted Exponent (α) | Paper 1 (Kaplan) | Paper 2 (Chinchilla) |
|--------------|---------------------|------------------|----------------------|
| Loss vs. Model Size (N) |  | ~0.076 | 0.5 (equal scaling) |
| Loss vs. Tokens (D) |  | ~0.095 | 0.5 (equal scaling) |
| Loss vs. Compute (C) |  | ~0.050 | 0.5 (equal scaling) |

## Kaplan vs. Chinchilla Analysis

**Question:** Given a fixed compute budget, should model size and token count scale equally (Chinchilla) or should model size grow faster than tokens (Kaplan)?

**Finding:** [Insert conclusion]

## Overfitting Analysis

Check whether overfitting follows the N⁰·⁷⁴/D ratio from Paper 1.

**Finding:** [Insert conclusion]

## Plots

- `plots/loss_vs_compute.png` — Power-law curve: loss vs. compute
- `plots/loss_vs_model_size.png` — Loss vs. model size at fixed compute
- `plots/loss_vs_tokens.png` — Loss vs. token count at fixed model size

## Conclusion

[Insert summary of whether small-scale results align with Kaplan, Chinchilla, or neither, and implications for larger-scale training.]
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

- [ ] Create `project-1/` directory
- [ ] Write `requirements.txt` and install dependencies
- [ ] Write `sweep_configs.yaml` with model configs and token budgets
- [ ] Write `train_scale.py` (model, data, training loop)
- [ ] Download WikiText-2 and validate data pipeline
- [ ] Run smoke test: 1 configuration (XS, 50K tokens)
- [ ] Fix any bugs, verify checkpoint saving and logging
- [ ] Run remaining 7 configurations
- [ ] Collect results into `results/summary.json`
- [ ] Generate plots in `plots/`
- [ ] Write `REPORT.md` with fitted exponents and Kaplan vs. Chinchilla conclusion
- [ ] Review against success criteria

# Project 2: Structured Markdown Skeleton

This document defines the file structure, code skeleton, and content placeholders for implementing Project 2: Build a Hybrid Tokenizer for Structured Data.

## Directory Structure

```
project-2/
├── tokenize_structured.py   # Main tokenizer script (naive BPE + hybrid BPE)
├── sweep_configs.yaml       # 2 strategies × 3 dataset sizes = 6 experiments
├── requirements.txt         # Python dependencies
├── data/
│   └── dataset.csv          # Downloaded public CSV dataset (gitignored)
├── results/
│   ├── naive_1k/
│   │   ├── tokenizer/       # Trained tokenizer vocab/merges
│   │   ├── metrics.json     # Token count, compression ratio
│   │   └── decode_test.json # Round-trip decode accuracy
│   ├── hybrid_1k/
│   ├── naive_10k/
│   ├── hybrid_10k/
│   ├── naive_50k/
│   ├── hybrid_50k/
│   └── summary.json         # Aggregated results across all 6 experiments
├── plots/
│   ├── token_count_comparison.png
│   ├── compression_ratio.png
│   └── token_efficiency.png
├── REPORT.md                # Final benchmark report
└── .gitignore
```

---

## File: `requirements.txt`

```text
tokenizers
datasets
pandas
pyyaml
matplotlib
numpy
tqdm
```

---

## File: `sweep_configs.yaml`

```yaml
# Project 2: Hybrid Tokenizer Benchmark Configuration
# Based on Paper 4: INNOVATIVE TOKENISATION OF STRUCTURED DATA FOR LLM (Karim et al., 2025)

dataset:
  name: "public_csv"  # To be specified after download
  path: "data/dataset.csv"

strategies:
  - name: "naive_bpe"
    description: "Flatten CSV to string, then train standard BPE on raw text"
  - name: "hybrid_bpe"
    description: "Fixed structural tokens + learned BPE subwords for high-cardinality values"

dataset_sizes:
  - rows: 1000
  - rows: 10000
  - rows: 50000

tokenizer:
  vocab_size: 5000
  min_frequency: 2
  special_tokens:
    - "<|unk|>"
    - "<|COL|>"
    - "<|ROW|>"
    - "<|HEADER|>"
    - "<TCP>"
    - "<UDP>"
    - "<NORMAL>"
    - "<ATTACK>"

# Hybrid tokenizer: fixed tokens for structural/low-cardinality, BPE for high-cardinality/continuous
hybrid:
  fixed_columns: ["protocol", "flags", "class"]  # Low-cardinality categoricals
  bpe_columns: ["src_ip", "dst_ip", "src_port", "dst_port", "duration", "bytes", "pkts"]  # High-cardinality/continuous
  merges_per_column: 1000

serialization:
  format: "hybrid"  # <|COL|>col1<|COL|>col2<|ROW|>val1<|COL|>val2<|ROW|>
```

---

## File: `tokenize_structured.py` (Code Skeleton)

```python
"""
tokenize_structured.py
Hybrid tokenizer benchmark for structured/tabular data (Project 2).
Implements two strategies:
  1. Naive BPE: flatten CSV to string, train standard BPE
  2. Hybrid BPE: fixed structural tokens + learned BPE subwords

Usage:
    python tokenize_structured.py --config sweep_configs.yaml --strategy naive_bpe --rows 1000
    python tokenize_structured.py --config sweep_configs.yaml --strategy hybrid_bpe --rows 1000
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.decoders import BPEDecoder
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Strategy 1: Naive BPE
# ---------------------------------------------------------------------------

class NaiveBPETokenizer:
    """Flatten CSV rows to strings, train standard BPE on the raw text."""

    def __init__(self, config):
        self.config = config
        self.tokenizer = None

    def serialize(self, df):
        """Convert DataFrame to list of strings (one per row)."""
        texts = []
        for _, row in df.iterrows():
            parts = []
            for col in df.columns:
                parts.append(f"{col}:{row[col]}")
            texts.append("; ".join(parts))
        return texts

    def train(self, texts, output_dir):
        """Train BPE tokenizer on serialized text."""
        self.tokenizer = Tokenizer(BPE(unk_token="<|unk|>"))
        self.tokenizer.pre_tokenizer = Whitespace()
        self.tokenizer.decoder = BPEDecoder()

        trainer = BpeTrainer(
            vocab_size=self.config["tokenizer"]["vocab_size"],
            min_frequency=self.config["tokenizer"]["min_frequency"],
            special_tokens=self.config["tokenizer"]["special_tokens"],
        )

        self.tokenizer.train_from_iterator(texts, trainer=trainer)

        # Save tokenizer
        tok_dir = Path(output_dir) / "tokenizer"
        tok_dir.mkdir(parents=True, exist_ok=True)
        self.tokenizer.save(str(tok_dir / "tokenizer.json"))

    def encode(self, text):
        return self.tokenizer.encode(text)

    def decode(self, ids):
        return self.tokenizer.decode(ids)

    def encode_batch(self, texts):
        return self.tokenizer.encode_batch(texts)


# ---------------------------------------------------------------------------
# Strategy 2: Hybrid BPE
# ---------------------------------------------------------------------------

class HybridBPETokenizer:
    """
    Hybrid tokenizer following Paper 4's methodology.
    Fixed tokens for structural elements + low-cardinality categoricals.
    Learned BPE subwords for high-cardinality/continuous values.
    """

    def __init__(self, config):
        self.config = config
        self.hybrid_config = config.get("hybrid", {})
        self.fixed_columns = self.hybrid_config.get("fixed_columns", [])
        self.bpe_columns = self.hybrid_config.get("bpe_columns", [])
        self.merges_per_column = self.hybrid_config.get("merges_per_column", 1000)

        self.main_tokenizer = None
        self.column_tokenizers = {}  # One BPE tokenizer per BPE column

    def serialize_row(self, row):
        """Serialize a single row with fixed structural tokens."""
        parts = []

        # Header row with column names
        for col in row.index:
            parts.append(f"<|COL|>{col}")
        parts.append("<|ROW|>")

        # Data values
        for col in row.index:
            val = str(row[col])
            if col in self.fixed_columns:
                # Fixed token for low-cardinality categorical
                parts.append(f"<{val.upper()}>")
            elif col in self.bpe_columns:
                # BPE-encoded value (placeholder; actual encoding done per-column)
                parts.append(f"<|VAL|>{val}")
            else:
                parts.append(f"<|VAL|>{val}")
        parts.append("<|ROW|>")

        return " ".join(parts)

    def train(self, df, output_dir):
        """Train hybrid tokenizer on DataFrame."""
        # Train main tokenizer on structural tokens + serialized rows
        self.main_tokenizer = Tokenizer(BPE(unk_token="<|unk|>"))
        self.main_tokenizer.pre_tokenizer = Whitespace()
        self.main_tokenizer.decoder = BPEDecoder()

        # Add fixed structural tokens
        all_special = list(self.config["tokenizer"]["special_tokens"])

        # Train column-specific BPE tokenizers for high-cardinality columns
        tok_dir = Path(output_dir) / "tokenizer"
        tok_dir.mkdir(parents=True, exist_ok=True)

        for col in self.bpe_columns:
            if col not in df.columns:
                continue
            col_values = df[col].astype(str).unique().tolist()
            col_tok = Tokenizer(BPE(unk_token="<|unk|>"))
            col_tok.pre_tokenizer = Whitespace()

            trainer = BpeTrainer(
                vocab_size=max(500, self.config["tokenizer"]["vocab_size"] // 2),
                min_frequency=self.config["tokenizer"]["min_frequency"],
                special_tokens=["<|unk|>"],
            )
            col_tok.train_from_iterator(col_values, trainer=trainer)
            col_tok.save(str(tok_dir / f"{col}_tokenizer.json"))
            self.column_tokenizers[col] = col_tok

        # Train main tokenizer on serialized structure
        serialized = [self.serialize_row(row) for _, row in df.iterrows()]
        trainer = BpeTrainer(
            vocab_size=self.config["tokenizer"]["vocab_size"],
            min_frequency=self.config["tokenizer"]["min_frequency"],
            special_tokens=all_special,
        )
        self.main_tokenizer.train_from_iterator(serialized, trainer=trainer)
        self.main_tokenizer.save(str(tok_dir / "main_tokenizer.json"))

    def encode_row(self, row):
        """Encode a single row using hybrid strategy."""
        encoded_parts = []

        for col in row.index:
            val = str(row[col])
            if col in self.fixed_columns:
                encoded_parts.append(f"<{val.upper()}>")
            elif col in self.bpe_columns and col in self.column_tokenizers:
                col_encoding = self.column_tokenizers[col].encode(val)
                encoded_parts.append(" ".join(str(t) for t in col_encoding.ids))
            else:
                encoded_parts.append(val)

        return " ".join(encoded_parts)

    def encode(self, text):
        return self.main_tokenizer.encode(text)

    def decode(self, ids):
        return self.main_tokenizer.decode(ids)


# ---------------------------------------------------------------------------
# Benchmarking
# ---------------------------------------------------------------------------

def compute_compression_ratio(original_chars, token_count):
    """Compression ratio = original characters / token count."""
    if token_count == 0:
        return 0.0
    return original_chars / token_count


def test_decode_accuracy(tokenizer, texts, strategy):
    """Test 100% round-trip decode accuracy."""
    correct = 0
    total = len(texts)

    if strategy == "naive_bpe":
        for text in texts:
            encoding = tokenizer.encode(text)
            decoded = tokenizer.decode(encoding.ids)
            if decoded == text:
                correct += 1
    elif strategy == "hybrid_bpe":
        # For hybrid, test on serialized rows
        for text in texts:
            encoding = tokenizer.encode(text)
            decoded = tokenizer.decode(encoding.ids)
            if decoded == text:
                correct += 1

    return {
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total > 0 else 0.0,
    }


def run_experiment(config, strategy_name, n_rows, output_dir):
    """Run a single experiment: load data, train tokenizer, benchmark."""
    df = pd.read_csv(config["dataset"]["path"])

    # Subsample to n_rows
    if n_rows < len(df):
        df = df.sample(n=n_rows, random_state=42)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()

    if strategy_name == "naive_bpe":
        tokenizer = NaiveBPETokenizer(config)
        texts = tokenizer.serialize(df)
        tokenizer.train(texts, str(output_dir))

        # Encode all texts
        encodings = tokenizer.encode_batch(texts)
        total_tokens = sum(len(enc.ids) for enc in encodings)
        original_chars = sum(len(t) for t in texts)

        # Decode accuracy test
        decode_results = test_decode_accuracy(tokenizer.tokenizer, texts[:100], "naive_bpe")

    elif strategy_name == "hybrid_bpe":
        tokenizer = HybridBPETokenizer(config)
        tokenizer.train(df, str(output_dir))

        # Encode all rows
        total_tokens = 0
        original_chars = 0
        sample_texts = []
        for _, row in df.iterrows():
            serialized = tokenizer.serialize_row(row)
            sample_texts.append(serialized)
            encoding = tokenizer.main_tokenizer.encode(serialized)
            total_tokens += len(encoding.ids)
            original_chars += len(serialized)

        # Decode accuracy test on sample
        decode_results = test_decode_accuracy(tokenizer.main_tokenizer, sample_texts[:100], "hybrid_bpe")

    else:
        print(f"Unknown strategy: {strategy_name}")
        sys.exit(1)

    elapsed = time.time() - start_time
    compression_ratio = compute_compression_ratio(original_chars, total_tokens)

    metrics = {
        "strategy": strategy_name,
        "n_rows": n_rows,
        "total_tokens": total_tokens,
        "original_chars": original_chars,
        "compression_ratio": compression_ratio,
        "tokens_per_row": total_tokens / n_rows if n_rows > 0 else 0,
        "decode_accuracy": decode_results["accuracy"],
        "elapsed_seconds": elapsed,
    }

    # Save metrics
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    with open(output_dir / "decode_test.json", "w") as f:
        json.dump(decode_results, f, indent=2)

    print(f"Experiment complete: {strategy_name} @ {n_rows} rows")
    print(f"  Total tokens: {total_tokens:,}")
    print(f"  Compression ratio: {compression_ratio:.2f}:1")
    print(f"  Decode accuracy: {decode_results['accuracy']*100:.1f}%")
    print(f"  Elapsed: {elapsed:.1f}s")

    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Hybrid tokenizer benchmark")
    parser.add_argument("--config", type=str, default="sweep_configs.yaml",
                        help="Path to sweep config YAML")
    parser.add_argument("--strategy", type=str, required=True,
                        help="Strategy: naive_bpe or hybrid_bpe")
    parser.add_argument("--rows", type=int, required=True,
                        help="Number of rows (1000, 10000, 50000)")
    parser.add_argument("--output", type=str, default="results",
                        help="Output directory for results")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    output_dir = Path(args.output) / f"{args.strategy}_{args.rows}k" if args.rows >= 1000 \
        else Path(args.output) / f"{args.strategy}_{args.rows}"

    run_experiment(config, args.strategy, args.rows, output_dir)


if __name__ == "__main__":
    main()
```

---

## File: `REPORT.md` (Template)

```markdown
# Project 2 Report: Hybrid Tokenizer Benchmark for Structured Data

## Experiment Setup
- **Dataset:** Public CSV (path: `data/dataset.csv`)
- **Framework:** Python, Hugging Face `tokenizers` library (BPE)
- **Compute:** CPU / low-VRAM GPU
- **Strategies:** 2 (naive BPE, hybrid BPE)
- **Dataset sizes:** 3 (1K, 10K, 50K rows)
- **Total experiments:** 6

## Results Summary

| Strategy | Rows | Total Tokens | Original Chars | Compression Ratio | Tokens/Row | Decode Accuracy |
|----------|------|-------------|----------------|-------------------|------------|-----------------|
| Naive BPE | 1K |  |  |  |  |  |
| Hybrid BPE | 1K |  |  |  |  |  |
| Naive BPE | 10K |  |  |  |  |  |
| Hybrid BPE | 10K |  |  |  |  |  |
| Naive BPE | 50K |  |  |  |  |  |
| Hybrid BPE | 50K |  |  |  |  |  |

## Token Efficiency Analysis

**Question:** Does hybrid tokenisation achieve better compression than naive BPE for structured data?

**Finding:** [Insert conclusion]

**Compression ratio trend:** [Insert observation on how ratio changes with dataset size]

**Tokens per row trend:** [Insert observation]

## Decode Accuracy

**Question:** Does both strategies achieve 100% round-trip decode accuracy?

**Finding:** [Insert conclusion]

## Comparison with Paper 4

Paper 4 reported 6.18:1 compression on CIDDS-001 NetFlow (31M flows → 1B+ tokens).
Our results on [dataset name]: [Insert comparison]

## Plots

- `plots/token_count_comparison.png` — Token count vs. dataset size (naive vs. hybrid)
- `plots/compression_ratio.png` — Compression ratio vs. dataset size
- `plots/token_efficiency.png` — Tokens per row comparison

## Recommendation

**Which tokenizer strategy should be used for structured data?**

[Insert recommendation with justification]

## Lessons Learned

[Insert key takeaways from implementing and benchmarking both strategies]

## Conclusion

[Insert summary of findings and implications for LLM input representation on structured data]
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

- [ ] Create `project-2/` directory
- [ ] Write `requirements.txt` and install dependencies
- [ ] Write `sweep_configs.yaml` with 2 strategies × 3 dataset sizes
- [ ] Write `tokenize_structured.py` (both strategies + benchmarking)
- [ ] Download and inspect public CSV dataset
- [ ] Run smoke test: 1 experiment (naive_bpe, 1K rows)
- [ ] Fix any bugs, verify 100% decode accuracy
- [ ] Run remaining 5 experiments
- [ ] Collect results into `results/summary.json`
- [ ] Generate plots in `plots/`
- [ ] Write `REPORT.md` with benchmark results and tokenizer recommendation
- [ ] Review against success criteria

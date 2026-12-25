# Project 2 Plan: Build a Hybrid Tokenizer for Structured Data

**Objective:** Implement and benchmark a hybrid tokenization approach for structured/tabular data following Paper 4's methodology (Karim et al., 2025), comparing naive BPE vs. hybrid BPE with fixed structural tokens across multiple dataset sizes to measure compression ratio, token efficiency, and reconstruction accuracy.

**Source paper:** Paper 4 (INNOVATIVE TOKENISATION OF STRUCTURED DATA FOR LLM, Karim et al., 2025, arXiv:2508.01685)

---

## 1. Objectives

### Primary
- Implement a hybrid tokenizer for structured/tabular data using Hugging Face `tokenizers` library
- Compare two strategies: (a) naive serialization → BPE, (b) hybrid tokenisation (fixed structural tokens + learned BPE subwords)
- Evaluate across 3 dataset sizes (1K, 10K, 50K rows) to measure compression ratio and token efficiency
- Verify 100% round-trip decode accuracy for both strategies
- Determine which approach achieves better token efficiency for structured data

### Success criteria (definition of "done")
- Tokenizer implementation runs end-to-end without errors on CPU
- 6 experiments completed (2 strategies × 3 dataset sizes)
- Compression ratio and token count benchmarks recorded for each experiment
- 100% decode accuracy verified for both strategies on all dataset sizes
- Written comparison report with recommendation on tokenizer choice

### Out of scope
- Training a foundation model on the tokenized data (that's a separate concern)
- Implementing µP/µTransfer (Paper 5) or WSD schedules (Paper 6)
- Multi-language or multilingual tokenization
- Production deployment or API serving

---

## 2. Constraints & Assumptions

| Constraint | Value |
|------------|-------|
| Compute | CPU or low-VRAM GPU (4GB or less) |
| Timeline | 1-2 weekends (~8-16 hours total) |
| Dataset | Public CSV dataset (to be selected, ~1K–50K rows) |
| Framework | Python, Hugging Face `tokenizers` library |
| Strategies | 2 (naive BPE, hybrid BPE) |
| Dataset sizes | 3 (1K, 10K, 50K rows) |
| Total experiments | 6 |

### Assumptions
- A public CSV dataset with mixed column types (numerical, categorical, text) is available and downloadable
- Tokenizer training on 50K rows completes in <30 minutes on CPU
- Round-trip decode (encode → decode) should reconstruct the original string exactly
- Fixed structural tokens (e.g., <|COL|>, <|ROW|>) are added as special tokens in the tokenizer vocabulary

---

## 3. Deliverables

1. **`tokenize_structured.py`** — Main script implementing both tokenization strategies
2. **`sweep_configs.yaml`** — Defines 2 strategies × 3 dataset sizes = 6 experiments
3. **`requirements.txt`** — Python dependencies
4. **`data/`** — Downloaded CSV dataset(s) (gitignored)
5. **`results/`** — Directory with per-experiment outputs:
   - Tokenizer vocab files
   - Token counts and compression ratios
   - Decode accuracy test results
6. **`plots/`** — Comparison charts:
   - Token count vs. dataset size (naive vs. hybrid)
   - Compression ratio vs. dataset size
   - Token efficiency comparison
7. **`REPORT.md`** — Short report: benchmark results, tokenizer recommendation, lessons learned

---

## 4. Timeline (1-2 weekends)

### Weekend 1: Setup & First Experiments
| Task | Description | Est. Time |
|------|-------------|-----------|
| S1.1 | Scaffold project directory, add `tokenize_structured.py`, `sweep_configs.yaml` | 1 hour |
| S1.2 | Install dependencies (`tokenizers`, `datasets`, `pandas`, `pyyaml`, `matplotlib`) | 30 min |
| S1.3 | Download and inspect public CSV dataset, identify column types | 1 hour |
| S1.4 | Implement naive BPE tokenization strategy | 1 hour |
| S1.5 | Implement hybrid BPE tokenization strategy (fixed + learned tokens) | 1 hour |
| S1.6 | Run first experiment (1K rows, both strategies) to validate pipeline | 1 hour |
| S1.7 | Fix bugs, verify 100% decode accuracy | 1 hour |

### Weekend 2: Full Benchmark & Analysis
| Task | Description | Est. Time |
|------|-------------|-----------|
| S2.1 | Run remaining 5 experiments (10K and 50K rows, both strategies) | 3-4 hours |
| S2.2 | Collect results: token counts, compression ratios, decode accuracy | 1 hour |
| S2.3 | Generate comparison plots | 1 hour |
| S2.4 | Write REPORT.md with findings and recommendation | 1 hour |
| S2.5 | Review results against success criteria, finalize | 30 min |

**Total estimated time:** ~12-14 hours

---

## 5. Resources

### Software
- Python 3.9+
- Hugging Face `tokenizers` (BPE training, special tokens, encode/decode)
- Hugging Face `datasets` (for loading CSV)
- `pandas` (data inspection and manipulation)
- `pyyaml` (config)
- `matplotlib` (plotting)
- `numpy` (array operations)

### Hardware
- CPU or low-VRAM GPU (4GB or less)
- At least 4GB RAM recommended
- ~1GB disk space for dataset and results

### Knowledge (from Paper 4 already read)
- Hybrid tokenisation: fixed tokens for structural elements + low-cardinality categoricals; learned BPE subwords for high-cardinality/continuous values
- Fixed tokens: <|SRCIP|>, <|DSTPORT|>, <|ROW|>, <TCP>, <UDP>, etc.
- Applied to CIDDS-001 NetFlow: 31M flows → 1B+ tokens, 6.18:1 compression, processed in ~5 hours
- Serialisation methods: CSV, Markdown, JSON, HTML, key-value pairs, sentences, bracketed, code

---

## 6. Experiment Matrix

| Strategy | Dataset Size | Description |
|----------|-------------|-------------|
| Naive BPE | 1K rows | Flatten CSV to string, train BPE on raw text |
| Naive BPE | 10K rows | Same as above, larger dataset |
| Naive BPE | 50K rows | Same as above, largest dataset |
| Hybrid BPE | 1K rows | Fixed structural tokens + BPE on high-cardinality values |
| Hybrid BPE | 10K rows | Same as above, larger dataset |
| Hybrid BPE | 50K rows | Same as above, largest dataset |

### Hybrid tokenizer design (from Paper 4)

**Fixed tokens (predefined):**
- Structural: `<|COL|>`, `<|ROW|>`, `<|HEADER|>`
- Low-cardinality categoricals: `<TCP>`, `<UDP>`, `<NORMAL>`, `<ATTACK>`, etc. (depends on dataset columns)

**Learned BPE subwords (trained per column type):**
- High-cardinality values: IP addresses, timestamps, IDs
- Continuous values: durations, byte counts, port numbers
- 1000 merge rules per column type (as in Paper 4)

**Serialization format (from Paper 4):**
```
<|COL|>src_ip<|COL|>dst_port<|COL|>protocol<|ROW|>
192.168.1.1<|COL|>443<|COL|><TCP><|ROW|>
...
```

---

## 7. Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| Public CSV dataset hard to find/download | Medium | High | Have 2-3 backup datasets identified; generate synthetic fallback |
| BPE training slow on 50K rows | Medium | Medium | Reduce merge rules or vocab size; subsample for tokenizer training |
| Decode accuracy <100% | Low | High | Debug special token handling; ensure round-trip consistency |
| Hybrid tokenizer not clearly better than naive | Medium | Low | Expected outcome possible; report honest comparison with analysis |
| Dependencies fail to install | Low | Medium | Use `pip install -r requirements.txt`; document exact versions |

---

## 8. Directory Structure

```
LLM Info Research to Read/
├── .kilo/
│   └── plans/
│       └── project-2-hybrid-tokenizer.md  (this file)
├── project-2/
│   ├── tokenize_structured.py
│   ├── sweep_configs.yaml
│   ├── requirements.txt
│   ├── data/
│   │   └── dataset.csv (downloaded)
│   ├── results/
│   │   ├── naive_1k/
│   │   │   ├── tokenizer/
│   │   │   ├── metrics.json
│   │   │   └── decode_test.json
│   │   ├── hybrid_1k/
│   │   ├── naive_10k/
│   │   ├── hybrid_10k/
│   │   ├── naive_50k/
│   │   └── hybrid_50k/
│   │   └── summary.json (aggregated results)
│   ├── plots/
│   │   ├── token_count_comparison.png
│   │   ├── compression_ratio.png
│   │   └── token_efficiency.png
│   └── REPORT.md
├── project-1/
│   └── ... (Project 1 files)
├── README.md
└── *.pdf (7 research papers)
```

---

## 9. Next Steps

1. Create `project-2/` directory structure
2. Write `tokenize_structured.py` (both strategies + benchmarking)
3. Write `sweep_configs.yaml` with 2 strategies × 3 dataset sizes
4. Install dependencies
5. Download and inspect public CSV dataset
6. Execute the 6-experiment benchmark
7. Analyze results and write REPORT.md

---

**Plan status:** Draft — ready for implementation once confirmed
# Project 1 Plan: Verify Scaling Laws with Small Models

**Objective:** Verify power-law scaling relationships (L(N) ∝ N⁻ᵅ, L(D) ∝ D⁻ᵅ, L(C) ∝ C⁻ᵅ) and determine whether model size and token count should scale equally (Chinchilla) or unequally (Kaplan) at small scale.

**Source papers:** Paper 1 (Scaling Laws, Kaplan et al., 2020), Paper 2 (Chinchilla, Hoffmann et al., 2022)

---

## 1. Objectives

### Primary
- Train small transformer models across a matrix of model sizes and token counts
- Fit validation loss to power-law curves for model size (N), dataset size (D), and compute (C)
- Compare the optimal model/token split against Kaplan's (N grows faster than D) vs. Chinchilla's (N and D grow equally ∝ C⁰·⁵) predictions
- Verify overfitting behavior follows the N⁰·⁷⁴/D ratio

### Success criteria (definition of "done")
- Training pipeline runs end-to-end on CPU/low-VRAM without errors
- At least 8 training runs completed (4 model sizes × 2 token budgets)
- Loss vs. compute plot showing visible power-law trend lines
- Written conclusion stating whether results align closer to Kaplan or Chinchilla scaling

### Out of scope
- Training models larger than ~5M parameters (CPU/low-VRAM constraint)
- Using datasets larger than WikiText-2
- Implementing µP/µTransfer (Paper 5) or WSD schedules (Paper 6) — those are Projects 2 and 3
- Hyperparameter optimization beyond the sweep matrix

---

## 2. Constraints & Assumptions

| Constraint | Value |
|------------|-------|
| Compute | CPU or low-VRAM GPU (4GB or less) |
| Timeline | 1-2 weekends (~8-16 hours total) |
| Dataset | WikiText-2 (~2M words, ~5MB raw) |
| Framework | PyTorch, nanoGPT-style decoder-only transformer |
| Model size range | ~500K to ~5M parameters |
| Token budgets | 2 per model size (50K, 200K tokens) |
| Total training runs | 8 |

### Assumptions
- WikiText-2 tokenized with GPT-2 BPE (50,257 vocab) yields ~1M tokens total
- CPU training of a 5M parameter model for 200K tokens takes ~30-60 minutes
- 8 runs × ~45 minutes = ~6 hours of training, plus overhead for setup and plotting

---

## 3. Deliverables

1. **`train_scale.py`** — Training script that accepts model config and token budget as CLI arguments, trains, saves checkpoints and logs
2. **`sweep_configs.yaml`** — Defines the 4 model configurations and 2 token budgets
3. **`results/`** — Directory with per-run logs, checkpoints, and final validation loss
4. **`plots/loss_vs_compute.png`** — Power-law curve plot (loss vs. compute)
5. **`plots/loss_vs_model_size.png`** — Loss vs. model size at fixed compute
6. **`plots/loss_vs_tokens.png`** — Loss vs. token count at fixed model size
7. **`REPORT.md`** — Short report: fitted power-law exponents, Kaplan vs. Chinchilla conclusion, overfitting analysis

---

## 4. Timeline (1-2 weekends)

### Weekend 1: Setup & First Runs
| Task | Description | Est. Time |
|------|-------------|-----------|
| S1.1 | Scaffold project directory, add `train_scale.py`, `sweep_configs.yaml` | 1 hour |
| S1.2 | Install dependencies (PyTorch, `datasets`, `tokenizers`, `matplotlib`, `pyyaml`) | 30 min |
| S1.3 | Download and cache WikiText-2, write data loading/tokenization | 1 hour |
| S1.4 | Run first training configuration (smallest model, smallest budget) to validate pipeline | 1 hour |
| S1.5 | Fix any bugs, verify checkpoint saving and logging works | 1 hour |

### Weekend 2: Full Sweep & Analysis
| Task | Description | Est. Time |
|------|-------------|-----------|
| S2.1 | Run remaining 7 training configurations | 5-6 hours |
| S2.2 | Collect results, compute power-law fits (log-log regression) | 1 hour |
| S2.3 | Generate plots (loss vs. compute, model size, tokens) | 1 hour |
| S2.4 | Write REPORT.md with Kaplan vs. Chinchilla conclusion | 1 hour |
| S2.5 | Review results against success criteria, finalize | 30 min |

**Total estimated time:** ~12-14 hours

---

## 5. Resources

### Software
- Python 3.9+
- PyTorch (CPU or CUDA)
- Hugging Face `datasets` (for WikiText-2)
- Hugging Face `tokenizers` (GPT-2 BPE)
- `pyyaml` (config)
- `matplotlib` (plotting)
- `numpy` (array ops, fitting)

### Hardware
- CPU or low-VRAM GPU (4GB or less)
- At least 8GB RAM recommended
- ~2GB disk space for dataset, checkpoints, results

### Knowledge (from papers already read)
- Paper 1: Power-law exponents α ≈ 0.076 (N), 0.095 (D), 0.050 (C); overfitting ratio N⁰·⁷⁴/D
- Paper 2: Chinchilla scaling — model size and tokens both ∝ C⁰·⁵

---

## 6. Model Configurations (Sweep Matrix)

Four model sizes, two token budgets each = 8 runs.

| Config | n_layers | n_heads | n_embd | Approx. Params | Token Budget 1 | Token Budget 2 |
|--------|----------|---------|--------|----------------|----------------|----------------|
| XS | 2 | 2 | 128 | ~500K | 50K | 200K |
| S | 4 | 4 | 256 | ~1.5M | 50K | 200K |
| M | 6 | 6 | 384 | ~3M | 50K | 200K |
| L | 8 | 8 | 512 | ~5M | 50K | 200K |

Block size (context): 128 tokens
Batch size: 32 (adjust down if OOM on low-VRAM)
Learning rate: 1e-3 (fixed, from nanoGPT defaults)
Optimizer: AdamW

---

## 7. Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| CPU training too slow for 8 runs | High | High | Reduce token budgets or model sizes; prioritize 4 most informative runs |
| WikiText-2 too small (overfit immediately) | Medium | Medium | Use multiple epochs; accept that curves may plateau early |
| OOM on low-VRAM GPU | Medium | Medium | Reduce batch size to 8 or 16; fall back to CPU |
| Power-law exponents don't match papers | Medium | Low | Expected at small scale; report deviation and possible causes (small data, limited sweep range) |
| Dependencies fail to install | Low | Medium | Use `pip install -r requirements.txt`; document exact versions |

---

## 8. Directory Structure

```
LLM Info Research to Read/
├── .kilo/
│   └── plans/
│       └── project-1-scaling-laws.md  (this file)
├── project-1/
│   ├── train_scale.py
│   ├── sweep_configs.yaml
│   ├── requirements.txt
│   ├── data/
│   │   └── wikitext-2/ (downloaded by script)
│   ├── results/
│   │   ├── run_XS_50k/
│   │   ├── run_XS_200k/
│   │   ├── ... (8 run directories)
│   │   └── summary.json (aggregated results)
│   ├── plots/
│   │   ├── loss_vs_compute.png
│   │   ├── loss_vs_model_size.png
│   │   └── loss_vs_tokens.png
│   └── REPORT.md
├── README.md
└── *.pdf (7 research papers)
```

---

## 9. Next Steps

1. Create `project-1/` directory structure
2. Write `train_scale.py` (nanoGPT-style transformer + training loop + CLI)
3. Write `sweep_configs.yaml` with the 4 model configs × 2 token budgets
4. Install dependencies
5. Download WikiText-2 and validate data pipeline
6. Execute the 8-run sweep
7. Analyze results and write REPORT.md

---

**Plan status:** Draft — ready for implementation once confirmed
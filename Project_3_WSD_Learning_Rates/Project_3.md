# Project 3 Plan: Benchmark WSD vs. Cosine Learning Rates

**Objective:** Implement the Warmup-Stable-Decay (WSD) learning rate schedule and benchmark it against standard cosine decay on a small language model using identical architectures. Track validation loss, training stability, and final perplexity. Optionally implement WSD-S (resume from intermediate checkpoints without rollback).

**Source paper:** Paper 6 (UNDERSTANDING WARMUP-STABLE-DECAY LEARNING RATES: A RIVER VALLEY LOSS, Wang et al., 2024, arXiv:2410.05192)

---

## 1. Objectives

### Primary
- Implement WSD schedule (warmup → constant high LR stable phase → fast decay) in PyTorch
- Implement cosine decay baseline for comparison
- Train identical model architectures on WikiText-2 using each schedule
- Track validation loss, training stability, and final perplexity across both schedules
- Optionally implement WSD-S variant (resume from intermediate checkpoints without rollback)
- Analyze whether WSD produces better final performance than cosine at the same compute budget

### Success criteria (definition of "done")
- WSD scheduler and cosine decay baseline implemented and working on CPU/low-VRAM
- 12 training runs completed (2 schedules × 3 seeds × 2 model configs)
- Comparison plots generated: loss curves, learning rate curves, final metrics
- Written analysis of stability and convergence differences between schedules
- Optional: WSD-S variant implemented and tested

### Out of scope
- Training models larger than ~5M parameters (CPU/low-VRAM constraint)
- Implementing scaling law sweeps (Project 1) or hybrid tokenization (Project 2)
- Multi-GPU distributed training
- Production deployment or API serving

---

## 2. Constraints & Assumptions

| Constraint | Value |
|------------|-------|
| Compute | CPU or low-VRAM GPU (4GB or less) |
| Timeline | 1-2 weeks |
| Dataset | WikiText-2 (~2M words, ~5MB) |
| Framework | PyTorch, Hugging Face `transformers` AutoModelForCausalLM |
| Schedules | 2 (WSD, cosine decay) |
| Seeds | 3 (for statistical significance) |
| Model configs | 2 (small, medium) |
| Total training runs | 12 |

### Assumptions
- Hugging Face `transformers` and `datasets` can be installed on the target machine
- WikiText-2 tokenized with GPT-2 BPE yields ~1M tokens total
- CPU training of a small transformer for several thousand steps takes ~30-90 minutes
- WSD stable phase can run indefinitely; decay phase is triggered at a configurable step
- The river valley loss landscape hypothesis means WSD loss may stay elevated during stable phase then drop sharply during decay

---

## 3. Deliverables

1. **`wsd_scheduler.py`** — WSD learning rate scheduler implementation
2. **`cosine_scheduler.py`** — Cosine decay learning rate scheduler (baseline)
3. **`train_wsd.py`** — Training script that accepts schedule type, model config, seed as CLI arguments
4. **`sweep_configs.yaml`** — Defines 2 schedules × 3 seeds × 2 model configs = 12 runs
5. **`requirements.txt`** — Python dependencies
6. **`results/`** — Directory with per-run logs, checkpoints, and final metrics
7. **`plots/`** — Comparison charts:
   - Loss curves (WSD vs. cosine)
   - Learning rate curves (WSD vs. cosine)
   - Final perplexity comparison
8. **`REPORT.md`** — Short report: schedule comparison, stability analysis, WSD-S results (if implemented)

---

## 4. Timeline (1-2 weeks)

### Week 1: Setup & Scheduler Implementation
| Task | Description | Est. Time |
|------|-------------|-----------|
| T1.1 | Scaffold project directory, add `wsd_scheduler.py`, `cosine_scheduler.py`, `train_wsd.py` | 2 hours |
| T1.2 | Install dependencies (PyTorch, `transformers`, `datasets`, `pyyaml`, `matplotlib`) | 1 hour |
| T1.3 | Implement WSD scheduler (warmup → stable → decay) | 2 hours |
| T1.4 | Implement cosine decay scheduler | 1 hour |
| T1.5 | Write training loop with Hugging Face `transformers` model | 3 hours |
| T1.6 | Download WikiText-2, write data loading/tokenization | 1 hour |
| T1.7 | Run smoke test: 1 configuration to validate pipeline | 2 hours |
| T1.8 | Fix bugs, verify checkpoint saving and logging | 2 hours |

### Week 2: Full Benchmark & Analysis
| Task | Description | Est. Time |
|------|-------------|-----------|
| T2.1 | Run remaining 11 training configurations | 8-10 hours |
| T2.2 | Collect results, compute final metrics per run | 2 hours |
| T2.3 | Generate comparison plots | 2 hours |
| T2.4 | Write REPORT.md with schedule comparison and analysis | 2 hours |
| T2.5 | Optional: Implement and test WSD-S variant | 3 hours |
| T2.6 | Review results against success criteria, finalize | 1 hour |

**Total estimated time:** ~30-36 hours over 1-2 weeks

---

## 5. Resources

### Software
- Python 3.9+
- PyTorch (CPU or CUDA)
- Hugging Face `transformers` (AutoModelForCausalLM, get_linear_schedule_with_warmup, etc.)
- Hugging Face `datasets` (for WikiText-2)
- `pyyaml` (config)
- `matplotlib` (plotting)
- `numpy` (array ops, fitting)
- `tqdm` (progress bars)

### Hardware
- CPU or low-VRAM GPU (4GB or less)
- At least 8GB RAM recommended
- ~2GB disk space for dataset, checkpoints, results

### Knowledge (from Paper 6 already read)
- WSD schedule: warmup → constant high LR (stable phase, indefinite) → fast decay
- No pre-specified compute budget needed (unlike cosine)
- River valley landscape: steep hillsides + flat river at bottom; loss = river component + hill component
- Stable phase: large LR causes oscillations (high hill loss) but fast progress along river
- Decay phase: small LR reduces oscillations, reveals true progress
- WSD-S: resume from intermediate checkpoints without rollback; outperforms WSD and cyclic-cosine
- Experiments on LLMs from 0.1B to 1.2B parameters, 50B/100B/200B token budgets

---

## 6. Experiment Matrix

| Schedule | Model Config | Seed | Description |
|----------|-------------|------|-------------|
| WSD | Small (~1M params) | 42 | WSD schedule, small model |
| WSD | Small (~1M params) | 123 | WSD schedule, small model, different seed |
| WSD | Small (~1M params) | 456 | WSD schedule, small model, different seed |
| WSD | Medium (~5M params) | 42 | WSD schedule, medium model |
| WSD | Medium (~5M params) | 123 | WSD schedule, medium model, different seed |
| WSD | Medium (~5M params) | 456 | WSD schedule, medium model, different seed |
| Cosine | Small (~1M params) | 42 | Cosine decay, small model |
| Cosine | Small (~1M params) | 123 | Cosine decay, small model, different seed |
| Cosine | Small (~1M params) | 456 | Cosine decay, small model, different seed |
| Cosine | Medium (~5M params) | 42 | Cosine decay, medium model |
| Cosine | Medium (~5M params) | 123 | Cosine decay, medium model, different seed |
| Cosine | Medium (~5M params) | 456 | Cosine decay, medium model, different seed |

### Model configurations

| Config | n_layers | n_heads | n_embd | Approx. Params |
|--------|----------|---------|--------|----------------|
| Small | 4 | 4 | 256 | ~1M |
| Medium | 8 | 8 | 512 | ~5M |

### WSD schedule parameters

| Phase | Description | Parameter |
|-------|-------------|-----------|
| Warmup | Linear increase from 0 to peak LR | 5% of total steps |
| Stable | Constant peak LR | Until decay trigger |
| Decay | Rapid LR decay to min | 10% of remaining steps |

### Cosine schedule parameters

| Phase | Description | Parameter |
|-------|-------------|-----------|
| Warmup | Linear increase from 0 to peak LR | 5% of total steps |
| Decay | Cosine annealing from peak to min | Remaining 95% of steps |

---

## 7. Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| CPU training too slow for 12 runs | High | High | Reduce steps per run or model sizes; prioritize most informative comparisons |
| WSD loss stays elevated during stable phase (expected) | High | Low | This is expected behavior; ensure analysis explains it rather than treating as failure |
| OOM on low-VRAM GPU | Medium | Medium | Reduce batch size; fall back to CPU |
| Dependencies fail to install | Low | Medium | Use `pip install -r requirements.txt`; document exact versions |
| WSD-S variant complex to implement | Medium | Low | Mark as optional; implement only if time permits |
| Results inconclusive due to small scale | Medium | Low | Expected at small scale; report deviation and possible causes |

---

## 8. Directory Structure

```
LLM Info Research to Read/
├── .kilo/
│   └── plans/
│       └── project-3-wsd-learning-rates.md  (this file)
├── project-3/
│   ├── wsd_scheduler.py
│   ├── cosine_scheduler.py
│   ├── train_wsd.py
│   ├── sweep_configs.yaml
│   ├── requirements.txt
│   ├── data/
│   │   └── wikitext-2/ (downloaded by script)
│   ├── results/
│   │   ├── wsd_small_42/
│   │   ├── wsd_small_123/
│   │   ├── wsd_small_456/
│   │   ├── wsd_medium_42/
│   │   ├── wsd_medium_123/
│   │   ├── wsd_medium_456/
│   │   ├── cosine_small_42/
│   │   ├── cosine_small_123/
│   │   ├── cosine_small_456/
│   │   ├── cosine_medium_42/
│   │   ├── cosine_medium_123/
│   │   ├── cosine_medium_123/
│   │   ├── cosine_medium_456/
│   │   └── summary.json (aggregated results)
│   ├── plots/
│   │   ├── loss_curves.png
│   │   ├── lr_curves.png
│   │   └── perplexity_comparison.png
│   └── REPORT.md
├── project-1/
│   └── ... (Project 1 files)
├── project-2/
│   └── ... (Project 2 files)
├── README.md
└── *.pdf (7 research papers)
```

---

## 9. Next Steps

1. Create `project-3/` directory structure
2. Write `wsd_scheduler.py` (Warmup → Stable → Decay)
3. Write `cosine_scheduler.py` (Cosine decay baseline)
4. Write `train_wsd.py` (Hugging Face `transformers` model + training loop + CLI)
5. Write `sweep_configs.yaml` with 2 schedules × 3 seeds × 2 model configs
6. Install dependencies
7. Download WikiText-2 and validate data pipeline
8. Execute the 12-run sweep
9. Analyze results and write REPORT.md
10. Optional: Implement WSD-S variant

---

**Plan status:** Draft — ready for implementation once confirmed
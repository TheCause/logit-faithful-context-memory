# LFCM — Logit-Faithful Context Memory

Code and results for "If the Model Can Tell, the Compression Is Not Transparent: Measuring Logit-Fidelity in LLM Context Compression".

## Requirements

- Python 3.10+
- NVIDIA GPU with >= 24GB VRAM (tested on RTX 3090)
- CUDA 12.x

```bash
pip install -r requirements.txt
```

## Files

| File | Description |
|------|-------------|
| `benchmark.py` | Main LFCM benchmark (5 datasets, 3 methods, teacher-forced evaluation) |
| `metrics.py` | Flip rate, FFP, KL divergence computation |
| `analyze_flips.py` | Token category analysis (content/function/number/punctuation) |
| `downstream.py` | Free generation comparison (BLEU, exact match) |
| `codegen_bench.py` | HumanEval pass@1 under compression |
| `visualize.py` | Generate paper figures (Pareto, KL trace, flip categories, cross-model) |

## Reproducing main results

### E1: Retention sweep (Mistral-7B, synthetic, Table 1)

```bash
python benchmark.py --model mistral-7b --retention 0.1,0.2,0.3,0.5,0.7,0.8,0.9 \
    --methods uniform,h2o,recent --conversations 100 --tag full_sweep
```

### E2: ShareGPT (Table 3)

```bash
python benchmark.py --model mistral-7b --methods uniform,recent \
    --retention 0.2,0.5,0.8,0.9 --conversations 50 --dataset sharegpt --tag sharegpt
```

### E5: Cross-model Qwen (Table 4)

```bash
python benchmark.py --model qwen-7b --methods uniform,recent \
    --retention 0.2,0.5,0.8,0.9 --conversations 100 --tag qwen
```

### E7: MT-Bench (Appendix Table A1)

```bash
python benchmark.py --model mistral-7b --methods uniform,recent \
    --retention 0.2,0.5,0.8 --dataset mtbench --tag mtbench
```

### E8: LongBench-v2 (Appendix Table A2)

```bash
python benchmark.py --model mistral-7b --methods uniform,recent \
    --retention 0.2,0.5,0.8 --dataset longbench --conversations 30 --tag longbench
```

### E4: Flip severity analysis (Figure 2)

```bash
python benchmark.py --model mistral-7b --retention 0.2,0.5,0.8 \
    --methods uniform,recent --conversations 100 --include-steps --tag detailed
python analyze_flips.py --input results/lfcm_mistral-7b_synthetic_detailed.json --model mistral-7b
```

### E3: Downstream free generation (Table 5)

```bash
python downstream.py --model mistral-7b --methods uniform,recent \
    --retention 0.2,0.5,0.8 --conversations 50 --dataset synthetic
```

### E9: HumanEval (Table 6)

```bash
python codegen_bench.py --model mistral-7b --methods uniform,recent \
    --retention 0.5,0.8 --problems 50
```

### E6: Calibration (sanity check)

```bash
python benchmark.py --model mistral-7b --retention 1.0 --methods uniform \
    --conversations 20 --tag calibration
```

Expected: Phi = 0.0000, KL = 0.0000 at r = 1.0.

### Figures

```bash
python visualize.py --results-dir results/ --output-dir figures/
```

## Results

Pre-computed results are in `results/`. Key JSON files:

- `lfcm_mistral-7b_synthetic_full_sweep.json` — Main sweep (Table 1)
- `lfcm_mistral-7b_sharegpt_corrected.json` — ShareGPT (Table 3)
- `lfcm_qwen-7b_synthetic_corrected.json` — Qwen cross-model (Table 4)
- `downstream_mistral-7b_synthetic.json` — Free generation (Table 5)
- `codegen_mistral-7b.json` — HumanEval (Table 6)
- `lfcm_mistral-7b_mtbench_mtbench.json` — MT-Bench (Appendix A1)
- `lfcm_mistral-7b_longbench_longbench.json` — LongBench-v2 (Appendix A2)
- `flip_analysis.json` — Token categories (Figure 2)

## Hardware

All experiments run on a single NVIDIA RTX 3090 (24GB VRAM, CUDA 12.8).
Total compute: ~8 hours sequential.

## License

MIT

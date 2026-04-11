# LFCM — Logit-Faithful Context Memory (V2)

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
| `benchmark.py` | Main LFCM benchmark (teacher-forced evaluation, 4-bit support) |
| `metrics.py` | Flip rate, FFP, KL divergence computation |
| `analyze_flips.py` | Token category analysis (content/function/number/punctuation) |
| `downstream.py` | Free generation comparison (BLEU, exact match) |
| `codegen_bench.py` | HumanEval pass@1 under compression |
| `visualize.py` | Generate figures |

## Reproducing main results

All experiments use `--load-in-4bit` for 4-bit NF4 quantization (bitsandbytes).

### Table 3: Synthetic (Mistral-7B, 100 conversations)

```bash
python benchmark.py --model mistral-7b --retention 0.2,0.5,0.8,0.9 \
    --methods uniform,recent,h2o_approx --conversations 100 --load-in-4bit
```

### Table 4: ShareGPT (Mistral-7B, 50 conversations)

```bash
python benchmark.py --model mistral-7b --methods uniform,recent \
    --retention 0.5,0.8,0.9 --conversations 50 --dataset sharegpt --load-in-4bit
```

### Table 5: Cross-model/cross-scale (Qwen-7B + Qwen-14B)

```bash
python benchmark.py --model qwen-7b --methods uniform,recent,h2o_approx \
    --retention 0.2,0.5,0.8,0.9 --conversations 100 --load-in-4bit

python benchmark.py --model qwen-14b --methods uniform,recent,h2o_approx \
    --retention 0.2,0.5,0.8,0.9 --conversations 50 --load-in-4bit
```

### Flip severity analysis (Section 4.5)

```bash
python benchmark.py --model mistral-7b --retention 0.2,0.5,0.8 \
    --methods uniform,recent --conversations 30 --include-steps --load-in-4bit --tag detailed

python analyze_flips.py --input results/lfcm_mistral-7b_synthetic_detailed.json --model mistral-7b
```

### Downstream free generation (Table 6)

```bash
python downstream.py --model mistral-7b --methods uniform,recent \
    --retention 0.2,0.5,0.8 --conversations 50 --load-in-4bit
```

### Sanity check (r=1.0)

```bash
python benchmark.py --model mistral-7b --retention 1.0 --methods uniform,recent \
    --conversations 5 --T 32 --load-in-4bit
```

Expected: Phi = 0.0000, KL = 0.0000 at r = 1.0.

## Results

Pre-computed V2 results are in `results/`:

| File | Table |
|------|-------|
| `lfcm_mistral-7b_synthetic_v2_corrected_4bit.json` | Table 3 |
| `lfcm_mistral-7b_sharegpt_v2_sharegpt.json` | Table 4 |
| `lfcm_qwen-7b_synthetic_v2_corrected_4bit.json` | Table 5 (Qwen-7B) |
| `lfcm_qwen-14b_synthetic_v2_corrected_4bit.json` | Table 5 (Qwen-14B) |
| `downstream_mistral-7b_synthetic.json` | Table 6 |
| `flip_analysis.json` | Section 4.5 |
| `lfcm_mistral-7b_synthetic_v2_detailed.json` | Per-step data for flip analysis |

V1 results (pre-correction) are prefixed `v1_` for reference.

## Hardware

All experiments on a single NVIDIA RTX 3090 (24GB VRAM, CUDA 12.8, bitsandbytes 0.49).

## License

MIT

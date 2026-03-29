#!/usr/bin/env python3
"""E8 — Code Generation Benchmark (HumanEval).

Generates code with full vs compressed context on HumanEval problems.
Tests pass@1 for both, measures correlation with LFCM flip rate.

Usage:
    python codegen_bench.py --model mistral-7b --methods uniform,recent --retention 0.5,0.8 --problems 50
"""

import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
import json
import signal
import time
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from benchmark import (MODELS, COMPRESSION_METHODS, clone_kv)

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def generate_code(model, tokenizer, kv_cache, N, max_tokens=256, eos_id=2, device="cuda"):
    """Generate code from a KV-cache (greedy, tau=0)."""
    kv = clone_kv(kv_cache)
    tokens = []
    # Start from newline (common after function signature)
    inp = torch.tensor([[13]], device=device)
    pos = torch.tensor([[N]], device=device)
    out = model(inp, past_key_values=kv, use_cache=True, position_ids=pos)
    kv = out.past_key_values
    tok_id = out.logits[0, -1, :].argmax().item()
    tokens.append(tok_id)

    for t in range(1, max_tokens):
        if tok_id == eos_id:
            break
        inp = torch.tensor([[tok_id]], device=device)
        pos = torch.tensor([[N + t]], device=device)
        out = model(inp, past_key_values=kv, use_cache=True, position_ids=pos)
        kv = out.past_key_values
        tok_id = out.logits[0, -1, :].argmax().item()
        tokens.append(tok_id)

    return tokenizer.decode(tokens, skip_special_tokens=True)


def safe_execute(code_str, test_str, entry_point, timeout=5):
    """Execute generated code + test with timeout. Returns True if passes."""
    full_code = code_str + "\n" + test_str + f"\ncheck({entry_point})"

    def handler(signum, frame):
        raise TimeoutError()

    old_handler = signal.signal(signal.SIGALRM, handler)
    signal.alarm(timeout)
    try:
        namespace = {}
        compiled = compile(full_code, "<humaneval>", "exec")
        exec(compiled, namespace)  # noqa: S102 — sandboxed HumanEval execution
        return True
    except Exception:
        return False
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)


def run_codegen(model_name, methods, retentions, max_problems=50, max_tokens=256):
    print(f"=== LFCM Code Generation Benchmark ===")
    print(f"Model: {model_name}, Problems: {max_problems}")

    from datasets import load_dataset
    ds = load_dataset("openai/openai_humaneval", split="test")

    model_id = MODELS[model_name]
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="auto",
        attn_implementation="sdpa",
    )
    model.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id

    torch.manual_seed(42)

    results = []
    t0 = time.time()

    for prob_idx, problem in enumerate(ds):
        if prob_idx >= max_problems:
            break

        prompt = problem["prompt"]
        test_code = problem["test"]
        entry_point = problem["entry_point"]
        task_id = problem["task_id"]

        print(f"--- [{prob_idx+1}/{max_problems}] {task_id} ---")

        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        input_ids = inputs["input_ids"]
        N = input_ids.shape[1]

        with torch.no_grad():
            outputs = model(input_ids, use_cache=True)
            kv_full = outputs.past_key_values

            full_code = generate_code(model, tokenizer, kv_full, N,
                                       max_tokens, eos_id, model.device)
            full_passes = safe_execute(prompt + full_code, test_code, entry_point)

            for method_name in methods:
                compress_fn = COMPRESSION_METHODS[method_name]
                for r in retentions:
                    kv_comp = compress_fn(kv_full, r)
                    comp_code = generate_code(model, tokenizer, kv_comp, N,
                                               max_tokens, eos_id, model.device)
                    comp_passes = safe_execute(prompt + comp_code, test_code, entry_point)

                    results.append({
                        "task_id": task_id,
                        "method": method_name,
                        "retention": r,
                        "full_passes": full_passes,
                        "comp_passes": comp_passes,
                        "flip_functional": full_passes != comp_passes,
                    })

                    status = "OK" if comp_passes == full_passes else "FLIP"
                    print(f"  {method_name} r={r}: full={full_passes} comp={comp_passes} [{status}]")

        del kv_full
        torch.cuda.empty_cache()

    total_time = time.time() - t0
    print(f"\n=== DONE in {total_time:.0f}s ===\n")

    # Summary
    print("=== Summary ===")
    for method_name in methods:
        for r in retentions:
            subset = [s for s in results
                      if s["method"] == method_name and s["retention"] == r]
            if not subset:
                continue
            full_pass = sum(1 for s in subset if s["full_passes"]) / len(subset)
            comp_pass = sum(1 for s in subset if s["comp_passes"]) / len(subset)
            func_flips = sum(1 for s in subset if s["flip_functional"]) / len(subset)
            print(f"  {method_name} r={r}: pass@1_full={full_pass:.3f} "
                  f"pass@1_comp={comp_pass:.3f} functional_flip={func_flips:.3f}")

    output = {
        "model": model_name,
        "n_problems": min(max_problems, len(ds)),
        "methods": methods,
        "retentions": retentions,
        "results": results,
        "timing_s": total_time,
    }
    out_path = RESULTS_DIR / f"codegen_{model_name}.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LFCM Code Gen (E8)")
    parser.add_argument("--model", default="mistral-7b", choices=list(MODELS.keys()))
    parser.add_argument("--methods", default="uniform,recent")
    parser.add_argument("--retention", default="0.5,0.8")
    parser.add_argument("--problems", type=int, default=50)
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()

    run_codegen(
        model_name=args.model,
        methods=args.methods.split(","),
        retentions=[float(r) for r in args.retention.split(",")],
        max_problems=args.problems,
        max_tokens=args.max_tokens,
    )

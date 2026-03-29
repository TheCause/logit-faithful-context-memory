#!/usr/bin/env python3
"""E3 — Downstream Correlation.

Free generation (not teacher-forced) with full vs compressed context.
Measures: exact token match rate, BLEU.
Computes correlation between LFCM flip rate and downstream degradation.

Usage:
    python downstream.py --model mistral-7b --methods uniform,recent --retention 0.2,0.5,0.8 --conversations 50
"""

import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
import json
import math
import time
import torch
from collections import Counter
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from benchmark import (MODELS, COMPRESSION_METHODS, clone_kv,
                        load_synthetic_conversations,
                        load_sharegpt_conversations)

RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def generate_free(model, kv_cache, first_token_id, T, N, eos_id, device):
    """Free autoregressive generation from a KV-cache (greedy, tau=0)."""
    kv = clone_kv(kv_cache)
    tokens = []
    next_tok = torch.tensor([[first_token_id]], device=device)
    for t in range(T):
        pos = torch.tensor([[N + t]], device=device)
        out = model(next_tok, past_key_values=kv, use_cache=True, position_ids=pos)
        kv = out.past_key_values
        tok_id = out.logits[0, -1, :].argmax().item()
        tokens.append(tok_id)
        if tok_id == eos_id:
            break
        next_tok = torch.tensor([[tok_id]], device=device)
    return tokens


def compute_bleu(ref_tokens, hyp_tokens, max_n=4):
    """Simple BLEU-4 on token ID lists (no external dependency)."""
    if not hyp_tokens or not ref_tokens:
        return 0.0
    bp = min(1.0, math.exp(1 - len(ref_tokens) / max(1, len(hyp_tokens))))
    precisions = []
    for n in range(1, max_n + 1):
        ref_ngrams = Counter(tuple(ref_tokens[i:i+n]) for i in range(len(ref_tokens) - n + 1))
        hyp_ngrams = Counter(tuple(hyp_tokens[i:i+n]) for i in range(len(hyp_tokens) - n + 1))
        clipped = sum(min(hyp_ngrams[ng], ref_ngrams[ng]) for ng in hyp_ngrams)
        total = sum(hyp_ngrams.values())
        precisions.append(clipped / total if total > 0 else 0.0)
    if any(p == 0 for p in precisions):
        return 0.0
    log_avg = sum(math.log(p) for p in precisions) / len(precisions)
    return bp * math.exp(log_avg)


def run_downstream(model_name, methods, retentions, max_conversations=50,
                   T=128, dataset="synthetic"):
    print(f"=== LFCM Downstream Correlation (E3) ===")
    print(f"Model: {model_name}, Methods: {methods}, Dataset: {dataset}")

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
    try:
        torch.use_deterministic_algorithms(True)
    except RuntimeError:
        print("WARNING: Deterministic mode not available")

    if dataset == "sharegpt":
        conversations = load_sharegpt_conversations(max_conversations)
    else:
        conversations = load_synthetic_conversations(max_conversations)

    results = []
    t0 = time.time()

    for conv_idx, conv in enumerate(conversations):
        print(f"--- [{conv_idx+1}/{len(conversations)}] {conv['id']} ---")

        inputs = tokenizer(conv["text"], return_tensors="pt").to(model.device)
        input_ids = inputs["input_ids"]
        N = input_ids.shape[1]

        with torch.no_grad():
            outputs = model(input_ids, use_cache=True)
            kv_full = outputs.past_key_values
            first_tok = outputs.logits[0, -1, :].argmax().item()

            full_tokens = generate_free(model, kv_full, first_tok, T, N, eos_id, model.device)

            for method_name in methods:
                compress_fn = COMPRESSION_METHODS[method_name]
                for r in retentions:
                    kv_comp = compress_fn(kv_full, r)

                    # First token from compressed context
                    out_comp_first = model(
                        input_ids[:, -1:],
                        past_key_values=clone_kv(kv_comp),
                        use_cache=True,
                        position_ids=torch.tensor([[N]], device=model.device)
                    )
                    comp_first_tok = out_comp_first.logits[0, -1, :].argmax().item()

                    comp_tokens = generate_free(
                        model, kv_comp, comp_first_tok, T, N, eos_id, model.device
                    )

                    # Exact match rate
                    min_len = min(len(full_tokens), len(comp_tokens))
                    if min_len == 0:
                        em_rate = 0.0
                    else:
                        matches = sum(1 for i in range(min_len)
                                      if full_tokens[i] == comp_tokens[i])
                        em_rate = matches / min_len

                    bleu = compute_bleu(full_tokens, comp_tokens)

                    results.append({
                        "conversation_id": conv["id"],
                        "method": method_name,
                        "retention": r,
                        "exact_match_rate": em_rate,
                        "bleu": bleu,
                        "full_len": len(full_tokens),
                        "comp_len": len(comp_tokens),
                    })

                    print(f"  {method_name} r={r}: EM={em_rate:.3f} BLEU={bleu:.3f}")

        del kv_full
        torch.cuda.empty_cache()

    total_time = time.time() - t0
    print(f"\n=== DONE in {total_time:.0f}s ===\n")

    # Summary
    print("=== Summary: Mean EM and BLEU per (method, retention) ===")
    for method_name in methods:
        for r in retentions:
            subset = [s for s in results
                      if s["method"] == method_name and s["retention"] == r]
            if not subset:
                continue
            mean_em = sum(s["exact_match_rate"] for s in subset) / len(subset)
            mean_bleu = sum(s["bleu"] for s in subset) / len(subset)
            print(f"  {method_name} r={r}: EM={mean_em:.3f} BLEU={mean_bleu:.3f}")

    # Save
    output = {
        "model": model_name,
        "dataset": dataset,
        "methods": methods,
        "retentions": retentions,
        "n_conversations": len(conversations),
        "T": T,
        "results": results,
        "timing_s": total_time,
    }
    out_path = RESULTS_DIR / f"downstream_{model_name}_{dataset}.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LFCM Downstream (E3)")
    parser.add_argument("--model", default="mistral-7b", choices=list(MODELS.keys()))
    parser.add_argument("--methods", default="uniform,recent")
    parser.add_argument("--retention", default="0.2,0.5,0.8")
    parser.add_argument("--conversations", type=int, default=50)
    parser.add_argument("--T", type=int, default=128)
    parser.add_argument("--dataset", default="synthetic", choices=["synthetic", "sharegpt"])
    args = parser.parse_args()

    run_downstream(
        model_name=args.model,
        methods=args.methods.split(","),
        retentions=[float(r) for r in args.retention.split(",")],
        max_conversations=args.conversations,
        T=args.T,
        dataset=args.dataset,
    )

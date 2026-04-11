#!/usr/bin/env python3
"""E4 — Flip Token Analysis.

Reads detailed LFCM results (with step-level data) and categorizes flips.
Reports: fraction per category, top-20 flip pairs, semantic significance ratio.

Usage:
    python analyze_flips.py --input results/lfcm_mistral-7b_synthetic_detailed.json --model mistral-7b
"""

import argparse
import json
import string
from collections import Counter
from pathlib import Path
from transformers import AutoTokenizer

MODELS = {
    "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.3",
    "qwen-7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen-14b": "Qwen/Qwen2.5-14B-Instruct",
}

FUNCTION_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "of", "in", "to", "for",
    "with", "on", "at", "from", "by", "and", "or", "but", "not", "if",
    "then", "that", "this", "it", "its", "he", "she", "they", "we", "you",
    "i", "my", "your", "his", "her", "their", "our", "as", "so", "no",
    "yes", "just", "also", "very", "more", "most", "much", "many", "some",
    "any", "all", "each", "every", "both", "few", "other", "such", "only",
}


def categorize_token(tokenizer, token_id):
    """Classify a token into semantic category."""
    if token_id == tokenizer.eos_token_id:
        return "eos"
    raw = tokenizer.decode([token_id])
    text = raw.strip()
    if not raw or raw.isspace():
        return "whitespace"
    if text and all(c in string.punctuation for c in text):
        return "punctuation"
    if any(c.isdigit() for c in text):
        return "number"
    if text.lower() in FUNCTION_WORDS:
        return "function_word"
    return "content_word"


def analyze(input_path, model_name):
    print(f"Loading tokenizer for {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(MODELS[model_name])

    with open(input_path) as f:
        data = json.load(f)

    # Extract all flips
    flips = []
    for detail in data["details"]:
        steps = detail.get("steps", [])
        method = detail["method"]
        retention = detail["retention"]
        for step in steps:
            if step["flip"]:
                cat_full = categorize_token(tokenizer, step["token_full"])
                cat_comp = categorize_token(tokenizer, step["token_comp"])
                text_full = tokenizer.decode([step["token_full"]]).strip()
                text_comp = tokenizer.decode([step["token_comp"]]).strip()
                flips.append({
                    "method": method,
                    "retention": retention,
                    "t": step["t"],
                    "token_full": step["token_full"],
                    "token_comp": step["token_comp"],
                    "text_full": text_full,
                    "text_comp": text_comp,
                    "cat_full": cat_full,
                    "cat_comp": cat_comp,
                    "eos_flip": step["eos_flip"],
                })

    print(f"\nTotal flips: {len(flips)}")

    # Category distribution (of the FULL token that was replaced)
    cat_counts = Counter(f["cat_full"] for f in flips)
    total = len(flips)
    print(f"\n=== Flip Category Distribution (what token was replaced) ===")
    for cat in ["content_word", "function_word", "number", "punctuation", "eos", "whitespace"]:
        count = cat_counts.get(cat, 0)
        pct = 100 * count / total if total > 0 else 0
        print(f"  {cat:15s}: {count:5d} ({pct:5.1f}%)")

    # Semantic significance ratio
    significant = cat_counts.get("content_word", 0) + cat_counts.get("number", 0) + cat_counts.get("eos", 0)
    sig_ratio = significant / total if total > 0 else 0
    print(f"\n  Semantic significance ratio: {sig_ratio:.3f}")
    print(f"  ({significant}/{total} flips are content/number/EOS)")

    # Top-20 flip pairs
    pair_counts = Counter((f["text_full"], f["text_comp"]) for f in flips)
    print(f"\n=== Top-20 Flip Pairs (full → comp) ===")
    for (full, comp), count in pair_counts.most_common(20):
        print(f"  '{full}' → '{comp}': {count}")

    # Per-method breakdown
    print(f"\n=== Per-Method Category Breakdown ===")
    methods = sorted(set(f["method"] for f in flips))
    retentions = sorted(set(f["retention"] for f in flips))
    for method in methods:
        for r in retentions:
            subset = [f for f in flips if f["method"] == method and f["retention"] == r]
            if not subset:
                continue
            cats = Counter(f["cat_full"] for f in subset)
            n = len(subset)
            content_pct = 100 * cats.get("content_word", 0) / n if n > 0 else 0
            print(f"  {method} r={r}: {n} flips, "
                  f"content={content_pct:.0f}%, "
                  f"function={100*cats.get('function_word',0)/n:.0f}%, "
                  f"number={100*cats.get('number',0)/n:.0f}%, "
                  f"punct={100*cats.get('punctuation',0)/n:.0f}%")

    # Save results
    out_path = Path(input_path).parent / "flip_analysis.json"
    output = {
        "total_flips": total,
        "category_distribution": dict(cat_counts),
        "semantic_significance_ratio": sig_ratio,
        "top_20_pairs": [(full, comp, count) for (full, comp), count in pair_counts.most_common(20)],
    }
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LFCM Flip Token Analysis (E4)")
    parser.add_argument("--input", required=True, help="Detailed results JSON")
    parser.add_argument("--model", default="mistral-7b", choices=list(MODELS.keys()))
    args = parser.parse_args()
    analyze(args.input, args.model)

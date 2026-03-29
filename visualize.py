#!/usr/bin/env python3
"""LFCM Visualization — generates all paper figures.

Usage:
    python visualize.py --results-dir results/ --output-dir ../arxiv_source/figures/
"""

import argparse
import json
import numpy as np
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_json(path):
    with open(path) as f:
        return json.load(f)


def plot_pareto(results_dir, output_dir):
    """Figure 1: Pareto frontier (retention vs flip rate) per method."""
    # Collect all synthetic results
    files = sorted(results_dir.glob("lfcm_mistral-7b_synthetic*.json"))
    if not files:
        print("No synthetic results found for Pareto plot")
        return

    # Aggregate across files
    data = {}  # method -> [(r, phi_mean)]
    for f in files:
        d = load_json(f)
        for key, agg in d.get("summary", {}).items():
            parts = key.rsplit("_r", 1)
            if len(parts) != 2:
                continue
            method = parts[0]
            r = float(parts[1])
            if method not in data:
                data[method] = []
            data[method].append((r, agg["flip_rate_mean"]))

    fig, ax = plt.subplots(figsize=(6, 4))
    markers = {"uniform": "o", "h2o": "s", "recent": "^"}
    for method, points in sorted(data.items()):
        points.sort()
        rs = [p[0] for p in points]
        phis = [p[1] for p in points]
        ax.plot(rs, phis, marker=markers.get(method, "x"), label=method, linewidth=2)

    ax.set_xlabel("Retention ratio $r$")
    ax.set_ylabel("Flip rate $\\Phi$")
    ax.set_title("Pareto Frontier: Retention vs Flip Rate")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, None)

    path = output_dir / "pareto_frontier.pdf"
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_kl_trace(results_dir, output_dir):
    """Figure 2: KL per step for an example conversation."""
    # Find a detailed result file
    files = list(results_dir.glob("*detailed*.json"))
    if not files:
        print("No detailed results for KL trace plot")
        return

    d = load_json(files[0])
    details = d.get("details", [])

    # Pick a conversation with interesting behavior (medium flip rate)
    # Group by conversation
    convs = {}
    for det in details:
        cid = det["conversation_id"]
        if cid not in convs:
            convs[cid] = []
        convs[cid].append(det)

    # Find one with flip_rate around 0.1 for uniform r=0.5
    target = None
    for cid, dets in convs.items():
        for det in dets:
            if det["method"] == "uniform" and det["retention"] == 0.5:
                if 0.05 < det["flip_rate"] < 0.2 and "steps" in det:
                    target = cid
                    break
        if target:
            break

    if not target:
        target = list(convs.keys())[0]

    fig, ax = plt.subplots(figsize=(8, 3))
    for det in convs[target]:
        if "steps" not in det:
            continue
        if det["retention"] != 0.5:
            continue
        steps = det["steps"]
        ts = [s["t"] for s in steps]
        kls = [s["kl"] for s in steps]
        flipped = [s["t"] for s in steps if s["flip"]]
        ax.plot(ts, kls, label=f"{det['method']} r={det['retention']}", alpha=0.8)
        if flipped:
            ax.scatter(flipped, [kls[ts.index(t)] for t in flipped],
                       marker="x", s=30, zorder=5)

    ax.set_xlabel("Generation step $t$")
    ax.set_ylabel("$\\mathcal{D}(t)$ (KL divergence)")
    ax.set_title(f"KL Trace — {target} (r=0.5)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    path = output_dir / "kl_trace.pdf"
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_flip_categories(results_dir, output_dir):
    """Figure 3: Bar chart of flip token categories."""
    analysis_file = results_dir / "flip_analysis.json"
    if not analysis_file.exists():
        print("No flip_analysis.json found — run analyze_flips.py first")
        return

    d = load_json(analysis_file)
    cats = d.get("category_distribution", {})

    categories = ["content_word", "function_word", "number", "punctuation", "eos", "whitespace"]
    counts = [cats.get(c, 0) for c in categories]
    total = sum(counts)
    fracs = [c / total if total > 0 else 0 for c in counts]

    fig, ax = plt.subplots(figsize=(6, 3.5))
    colors = ["#d62728", "#1f77b4", "#ff7f0e", "#7f7f7f", "#2ca02c", "#bcbd22"]
    bars = ax.bar(categories, fracs, color=colors)

    for bar, frac in zip(bars, fracs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{frac:.1%}", ha="center", va="bottom", fontsize=9)

    ax.set_ylabel("Fraction of flips")
    ax.set_title("Flip Token Categories")
    ax.set_ylim(0, max(fracs) * 1.2)
    plt.xticks(rotation=30, ha="right")

    path = output_dir / "flip_categories.pdf"
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved: {path}")


def plot_cross_model(results_dir, output_dir):
    """Figure 4: Cross-model comparison (Mistral vs Qwen)."""
    mistral_file = list(results_dir.glob("lfcm_mistral-7b_synthetic*.json"))
    qwen_file = list(results_dir.glob("lfcm_qwen-7b*.json"))

    if not mistral_file or not qwen_file:
        print("Missing cross-model files")
        return

    m_data = load_json(mistral_file[0])
    q_data = load_json(qwen_file[0])

    methods = ["uniform", "h2o", "recent"]
    r_target = 0.8

    m_phis = []
    q_phis = []
    labels = []
    for method in methods:
        key = f"{method}_r{r_target}"
        m_val = m_data["summary"].get(key, {}).get("flip_rate_mean", 0)
        q_val = q_data["summary"].get(key, {}).get("flip_rate_mean", 0)
        m_phis.append(m_val)
        q_phis.append(q_val)
        labels.append(method)

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.bar(x - width/2, m_phis, width, label="Mistral-7B", color="#1f77b4")
    ax.bar(x + width/2, q_phis, width, label="Qwen-7B", color="#ff7f0e")

    ax.set_ylabel("Flip rate $\\Phi$")
    ax.set_title(f"Cross-Model Comparison (r={r_target})")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    path = output_dir / "cross_model.pdf"
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved: {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LFCM Visualizations")
    parser.add_argument("--results-dir", default="results/")
    parser.add_argument("--output-dir", default="../arxiv_source/figures/")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_pareto(results_dir, output_dir)
    plot_kl_trace(results_dir, output_dir)
    plot_flip_categories(results_dir, output_dir)
    plot_cross_model(results_dir, output_dir)

    print("\nAll figures generated.")

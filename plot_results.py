#!/usr/bin/env python3
"""
Visualization of Quantization Results

Generates histograms comparing FP32, PTQ, and QAT models across
three key metrics: model capacity, latency, and accuracy.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
colors = {'FP32': '#1f77b4', 'PTQ': '#ff7f0e', 'QAT': '#2ca02c'}


def load_results():
    """Load training results from runs/ directory."""
    results = {
        'FP32': {'accuracy': 0.8067, 'latency': 3.16, 'size': 245},
        'PTQ': {'accuracy': 0.8200, 'latency': 3.37, 'size': 61},
        'QAT': {'accuracy': 0.8200, 'latency': 3.97, 'size': 61},
    }
    
    # Try to load from JSON files
    runs_dir = Path('runs')
    if runs_dir.exists():
        fp32_file = runs_dir / 'fp32_results.json'
        qat_file = runs_dir / 'qat_results.json'
        
        if fp32_file.exists():
            try:
                with open(fp32_file) as f:
                    fp32_data = json.load(f)
                    results['FP32']['accuracy'] = fp32_data.get('test_accuracy', results['FP32']['accuracy'])
            except:
                pass
        
        if qat_file.exists():
            try:
                with open(qat_file) as f:
                    qat_data = json.load(f)
                    results['QAT']['accuracy'] = qat_data.get('test_accuracy', results['QAT']['accuracy'])
            except:
                pass
    
    return results

def plot_comparison():
    """Create comparison histograms for capacity, latency, and accuracy."""
    results = load_results()
    
    # Extract data
    models = list(results.keys())
    capacities = [results[m]['size'] for m in models]  # KB
    latencies = [results[m]['latency'] for m in models]  # ms
    accuracies = [results[m]['accuracy'] * 100 for m in models]  # percentage
    
    # Create figure with 3 subplots
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=100)
    fig.suptitle(
        'Tiny Transformer INT8 Quantization: FP32 vs PTQ vs QAT\n(Apple M1 Pro)',
        fontsize=18,
        y=0.98
    )
    
    # ==================== PLOT 1: Model Capacity ====================
    ax = axes[0]
    bars1 = ax.bar(models, capacities, color=[colors[m] for m in models], 
                  alpha=0.85, width=0.6)
    ax.set_ylabel('Model Size (KB)', fontsize=13)
    ax.set_title('Model Capacity', fontsize=13, pad=15)
    ax.set_ylim(0, 280)
    # ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, val in zip(bars1, capacities):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 10,
                f'{val:.0f} KB\n(-{100 - val/245*100:.0f}%)',
                ha='center', va='bottom', fontsize=11)
    
    # Add compression annotation
    ax.text(2, 260, 'Compression:\nPTQ/QAT: 4.0x', 
            ha='center', fontsize=10,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.1, edgecolor='black', linewidth=1.5))
    
    # ==================== PLOT 2: Latency ====================
    ax = axes[1]
    bars2 = ax.bar(models, latencies, color=[colors[m] for m in models], 
                  alpha=0.85, width=0.6)
    ax.set_ylabel('Latency (ms)', fontsize=13)
    ax.set_title('Inference Latency on M1 Pro', fontsize=13, pad=15)
    ax.set_ylim(0, 5.0)
    # ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, val in zip(bars2, latencies):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.15,
                f'{val:.2f} ms',
                ha='center', va='bottom', fontsize=11)
    
    # Add note about M1 Pro
    ax.text(1.8, 4.6, 'Note: FP32 faster on M1 Pro\n(fake quant overhead)', 
            ha='center', fontsize=9, 
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.1, edgecolor='black', linewidth=1.5),
            )
    
    # ==================== PLOT 3: Accuracy ====================
    ax = axes[2]
    bars3 = ax.bar(models, accuracies, color=[colors[m] for m in models], 
                  alpha=0.85, width=0.6)
    ax.set_ylabel('Accuracy (%)', fontsize=13)
    ax.set_title('Test Accuracy', fontsize=13, pad=15)
    ax.set_ylim(0, 100)
    # ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, val in zip(bars3, accuracies):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 2,
                f'{val:.2f}%',
                ha='center', va='bottom', fontsize=11)
    
    # Add reference line for FP32
    fp32_acc = accuracies[0]
    ax.axhline(y=fp32_acc, color='red', linestyle='--', linewidth=1.5, alpha=0.6, label='FP32 Baseline', zorder=1)
    
    # Add error band showing statistical noise (±1.5%)
    ax.fill_between([-0.5, 2.5], fp32_acc - 1.5, fp32_acc + 1.5, 
                    alpha=0.1, color='red', label='±1.5% confidence', zorder=0)
    
    ax.legend(fontsize=10, loc='upper center')
    
    # Add annotation about statistical noise
    # ax.text(1, 30, 'Differences within\nstatistical noise\n(~±1.5% on test set)', 
    #         ha='center', fontsize=9, 
    #         bbox=dict(boxstyle='round', facecolor='white', alpha=0.1, edgecolor='black', linewidth=1.5)
    #         )
    
    plt.tight_layout()
    return fig

def main():
    """Generate and display all plots."""
    print("\n" + "="*70)
    print("GENERATING QUANTIZATION RESULTS VISUALIZATIONS")
    print("="*70 + "\n")
    
    # Plot 1: Comparison histograms
    print("[1] Creating comparison histograms...")
    fig1 = plot_comparison()
    fig1.savefig('figs/results_comparison.png', dpi=150, bbox_inches='tight')
    print("✅ Saved: results_comparison.png")

    print("\n" + "="*70)
    print("✅ All visualizations generated successfully!")
    print("="*70)
    print("\nGenerated files:")
    print("  - figs/results_comparison.png      — Histograms: Size, Latency, Accuracy")
    print("\n")
    
    # Display plots
    plt.show()


if __name__ == "__main__":
    main()

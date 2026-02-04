#!/usr/bin/env python3
"""
QUICK START GUIDE - Tiny Transformer INT8 Quantization

This script provides the fastest way to run the full quantization pipeline.
"""

import os
import sys

print("\n" + "="*70)
print("TINY TRANSFORMER INT8 QUANTIZATION - QUICK START")
print("="*70 + "\n")

# Step 1: Check dependencies
print("[1/4] Checking dependencies...")
try:
    import torch
    import numpy
    print(f"✅ PyTorch {torch.__version__}")
    print(f"✅ NumPy {numpy.__version__}\n")
except ImportError as e:
    print(f"❌ Missing dependency: {e}")
    print("\n  Install with: pip install -r requirements.txt\n")
    sys.exit(1)

# Step 2: Run FP32 baseline (quick)
print("[2/4] Training FP32 baseline (quick demo)...")
cmd = "python src/train/train_fp32.py --n-samples 1000 --epochs 30 --seed 42 --output-dir runs"
os.system(cmd)

# Step 3: Run QAT
print("\n[3/4] Training QAT model...")
cmd = "python src/train/train_qat.py --n-samples 1000 --epochs 30 --fp32-model-path runs/fp32_model.pt --seed 42 --output-dir runs"
os.system(cmd)

# Step 4: Run comprehensive demo
print("\n[4/4] Running comprehensive demo...")
os.system("python demo.py")

print("\n" + "="*70)
print("NEXT STEPS")
print("="*70)
print("""
For full training with better results:

  # Train larger model (4000 samples, 30 epochs)
  python src/train/train_fp32.py --n-samples 4000 --epochs 30 --seed 42
  
  # Then train QAT
  python src/train/train_qat.py --n-samples 4000 --epochs 30 --fp32-model-path runs/fp32_model.pt --seed 42
  
  # Test PTQ
  python ptq_demo.py

For documentation:

  - README.md                    # Overview & quick start
  - docs/problem_description.md  # Problem definition
  - docs/quantization_notes.md   # Quantization theory
  - docs/results_summary.md      # Experimental results

""")
print("="*70 + "\n")

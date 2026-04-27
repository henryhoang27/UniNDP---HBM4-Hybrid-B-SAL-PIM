#!/bin/bash
# -------------------------------------------------------------------
# UniNDP HBM4-Hybrid SAL-PIM Workload Simulation Suite
# Author: Henry Hoang
# Run this script from the UniNDP directory
# Make sure your compile.py is configured for HBM4-Hybrid
# -------------------------------------------------------------------

set -e  # Stop if any command fails

OUT_DIR_BASE="HBM4_HYBRID_TESTS"

# ----------------------------
# 1. Matrix Multiply (Compute-heavy)
# ----------------------------
echo "Running MM (compute-heavy) workloads..."
python3 compile.py -A hbm4_hybrid -W mm -S 512 512 512 1 -O ${OUT_DIR_BASE}/mm_512
python3 compile.py -A hbm4_hybrid -W mm -S 256 1024 256 1 -O ${OUT_DIR_BASE}/mm_256_1024

# ----------------------------
# 2. Element-wise (Memory-bound)
# ----------------------------
echo "Running Element-wise workloads..."
python3 compile.py -A hbm4_hybrid -W elewise -S 1024 64 64 16 -O ${OUT_DIR_BASE}/elewise_1024
python3 compile.py -A hbm4_hybrid -W elewise -S 512 128 128 8 -O ${OUT_DIR_BASE}/elewise_512

# ----------------------------
# 3. Softmax (Reduction-heavy)
# ----------------------------
echo "Running Softmax workloads..."
python3 compile.py -A hbm4_hybrid -W softmax -S 512 64 64 16 -O ${OUT_DIR_BASE}/softmax_512
python3 compile.py -A hbm4_hybrid -W softmax -S 256 128 128 8 -O ${OUT_DIR_BASE}/softmax_256

# ----------------------------
# 4. LayerNorm (Balanced)
# ----------------------------
echo "Running LayerNorm workloads..."
python3 compile.py -A hbm4_hybrid -W layernorm -S 1024 16 16 32 -O ${OUT_DIR_BASE}/layernorm_1024
python3 compile.py -A hbm4_hybrid -W layernorm -S 512 32 32 16 -O ${OUT_DIR_BASE}/layernorm_512

# ----------------------------
# 5. BatchNorm (Memory-heavy)
# ----------------------------
echo "Running BatchNorm workloads..."
python3 compile.py -A hbm4_hybrid -W batchnorm -S 512 32 32 16 -O ${OUT_DIR_BASE}/batchnorm_512
python3 compile.py -A hbm4_hybrid -W batchnorm -S 256 64 64 8 -O ${OUT_DIR_BASE}/batchnorm_256

echo "All simulations completed. Outputs are in ${OUT_DIR_BASE}/"
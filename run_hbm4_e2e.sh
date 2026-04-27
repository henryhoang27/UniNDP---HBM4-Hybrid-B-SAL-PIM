#!/bin/bash
# run_hbm4_e2e.sh
# This script runs e2e tests for HBM4 Hybrid SAL-PIM architecture

OUTDIR_BASE="./HBM4_HYBRID_E2E_OUT"

WORKLOADS=("mm" "elewise" "softmax" "layernorm" "batchnorm")

# Define example workload sizes for each type
WORKLOAD_SIZES_MM=("128 128 128 1" "256 256 256 1" "512 512 512 1")
WORKLOAD_SIZES_ELE=("64 32 32 1" "128 64 64 1")
WORKLOAD_SIZES_SOFTMAX=("1024 1 1 1")
WORKLOAD_SIZES_LN=("64 32 32 1")
WORKLOAD_SIZES_BN=("64 32 32 1")

for WORKLOAD in "${WORKLOADS[@]}"; do
    echo "Running workload: $WORKLOAD"

    case $WORKLOAD in
        mm)
            SIZES=("${WORKLOAD_SIZES_MM[@]}")
            ;;
        elewise)
            SIZES=("${WORKLOAD_SIZES_ELE[@]}")
            ;;
        softmax)
            SIZES=("${WORKLOAD_SIZES_SOFTMAX[@]}")
            ;;
        layernorm)
            SIZES=("${WORKLOAD_SIZES_LN[@]}")
            ;;
        batchnorm)
            SIZES=("${WORKLOAD_SIZES_BN[@]}")
            ;;
        *)
            echo "Unknown workload: $WORKLOAD"
            continue
            ;;
    esac

    for SIZE in "${SIZES[@]}"; do
        OUTDIR="${OUTDIR_BASE}/${WORKLOAD}_${SIZE// /x}"
        mkdir -p "$OUTDIR"
        echo "  Size: $SIZE -> Output: $OUTDIR"

        python3 compile.py -A hbm4_hybrid -W $WORKLOAD -S $SIZE -O $OUTDIR
    done
done

echo "All HBM4 Hybrid e2e tests completed!"
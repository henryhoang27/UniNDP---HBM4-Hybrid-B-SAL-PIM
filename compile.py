from frontend import *
from midend import *
from backend import *
# ? REMOVE SIMULATOR
# from sim import sim

from tools import *
import argparse
from math import inf
import tqdm
import csv
import os

print("Compile.py loaded (ANALYTICAL MODE)")

def main():
    argparser = argparse.ArgumentParser()
    argparser.add_argument('--architecture', '-A', type=str, default='aim')
    argparser.add_argument('--name', '-N', type=str, default='gemm')
    argparser.add_argument('--workspacedir', '-WS', type=str, default='test')
    argparser.add_argument('--outdir', '-O', type=str, default='test')
    argparser.add_argument('--workload', '-W', type=str, default='mm')
    argparser.add_argument('--workloadsize', '-S', nargs='+', type=int, default=[1,4096,4096,1])
    argparser.add_argument('--po2', '-P', action='store_true')
    argparser.add_argument('--cmdthre', '-T', type=float, default=3.0)
    argparser.add_argument('--topk', '-K', type=int, default=30)
    argparser.add_argument('--quicksearch', '-Q', action='store_true')
    argparser.add_argument('--allow_under_ultize', '-UU', action='store_true')
    argparser.add_argument('--puinbuf', '-IB', type=int, default=0)
    argparser.add_argument('--puoutbuf', '-OB', type=int, default=0)
    argparser.add_argument('--puslowdown', '-PS', type=int, default=1)
    args = argparser.parse_args()

    # ================================
    # OUTPUT DIR
    # ================================
    output_dir_name = os.path.join(args.workspacedir, args.outdir)
    os.makedirs(f"{output_dir_name}/csv", exist_ok=True)
    os.makedirs(f"{output_dir_name}/log", exist_ok=True)

    outcsv_name = f"{output_dir_name}/csv/_{args.name}.csv"
    log_name = f"{output_dir_name}/log/_{args.name}.log"
    log_file = open(log_name, 'w')

    # ================================
    # WORKLOAD SIZE (UPDATED)
    # ================================
#    assert len(args.workloadsize) == 4
#    
#    # Map all requested ops to the same size calculation
#    if args.workload in ['mm', 'elewise', 'softmax', 'layernorm', 'batchnorm']:
#        # Use standard (M, K, L, B) format
#        mm_size = (args.workloadsize[0]*args.workloadsize[3], 
#                   args.workloadsize[1], 
#                   args.workloadsize[2], 1)
#    else:
#        raise ValueError(f"Workload {args.workload} not supported")
# Updated Workload Size Parsing in compile.py (Page 13)
    num_args = len(args.workloadsize)
    
    if args.workload in ['mm', 'elewise', 'softmax', 'layernorm', 'batchnorm']:
        if num_args == 3:
            # Handles (M, K, N) - Common in older ResNet/VGG CSVs
            M, K, N = args.workloadsize
            B = 1
        elif num_args == 4:
            # Handles (M, K, L, B) - Your new Llama format
            M, K, L, B = args.workloadsize
            # Map L to N for consistency in your MM logic
            N = L 
        else:
            raise ValueError(f"Workload {args.workload} needs 3 or 4 values, got {num_args}")
    
        # Standardize to (M, K, N, B) for the rest of the script
        mm_size = (M * B, K, N, 1)
    else:
        raise ValueError(f"Workload {args.workload} not supported")


    # ================================
    # LOAD ARCH
    # ================================
    if args.architecture in ['hbm4_hybrid', 'HBM4HybridSALPIM']:
        print("Loading HBM4 Hybrid SAL-PIM architecture...")
        from frontend.hbm4_pim import hbmpim
        from arch_hbm4_hybrid import HBM4HybridSALPIM

        Mapper = hbmpim
        Codegen = HBM4HybridSALPIM

        SimConfig.read_from_yaml('./config/hbm4_hybrid.yaml')

        if not hasattr(SimConfig, "pu_level"):
            SimConfig.pu_level = LEVEL.DE
    else:
        raise ValueError("Unknown architecture")

    print("sim config:", SimConfig.__dict__, file=log_file)

    # ================================
    # DESIGN SPACE
    # ================================
    design_space = []

    partition_tool = Partition(require_power_of_2=args.po2)
    partition_space = partition_tool.get_partition_space_mm(mm_size)
    filtered_partition_space = partition_tool.choose_from_partition_space_mm(partition_space)

    if not args.allow_under_ultize:
        partition_space = filtered_partition_space

    for index in tqdm.tqdm(range(len(partition_space))):
        compute_level, pu_num, partition = partition_space[index]
        simd_k, mkl_Input_to_row, simd_l, ml_Out_to_row = \
            partition_tool.mem_partition_mm(mm_size, partition)

        for input_choice in reversed(mkl_Input_to_row):
            for output_choice in reversed(ml_Out_to_row):
                design_space.append(
                    (compute_level, pu_num, partition,
                     simd_k, input_choice, simd_l, output_choice)
                )

    print(f"constructed design space, size = {len(design_space)}")

    # ================================
    # CSV
    # ================================
    csvfile = open(outcsv_name, 'w', newline='')
    writer = csv.writer(csvfile)

    # ================================
    # BASELINE
    # ================================
    print("processing baseline")

    baseline = design_space[0]
    compute_level, pu_num, partition, simd_k, mkl_Input_to_row, simd_l, ml_Out_to_row = baseline

    mapping_tool = Mapping(require_power_of_2=args.po2)
    hw_id_list = mapping_tool.assign_hw(partition)

    input_bank, input_row_offset, weight_bank, weight_row_offset, output_bank, output_row_offset = \
        mapping_tool.assign_dram(pu_num, mkl_Input_to_row, ml_Out_to_row, partition)

    codegen_tool = Codegen(require_power_of_2=args.po2)
    codegen_tool.set_gen()

    gen_code, inst_count, _ = codegen_tool.codegen(
        args.workload, compute_level, pu_num, partition,
        simd_k, mkl_Input_to_row, simd_l, ml_Out_to_row,
        hw_id_list,
        (input_bank, input_row_offset,
         weight_bank, weight_row_offset,
         output_bank, output_row_offset),
        cmd_threshold=0
    )

    # ? USE ANALYTICAL RESULT
    baseline_sim_result = codegen_tool.predict_result

    baseline_inst_num, baseline_pu_dram_num, baseline_host_dram_num, baseline_row_change_num = \
        codegen_tool.get_matrix()

    print(f"baseline result: {baseline_sim_result}", file=log_file)

    # ================================
    # SEARCH
    # ================================
    best_result = inf
    best_design = []
    best_metrix = []

    for design_point in tqdm.tqdm(design_space):
        compute_level, pu_num, partition, simd_k, mkl_Input_to_row, simd_l, ml_Out_to_row = design_point

        mapping_tool = Mapping(require_power_of_2=args.po2)
        hw_id_list = mapping_tool.assign_hw(partition)

        input_bank, input_row_offset, weight_bank, weight_row_offset, output_bank, output_row_offset = \
            mapping_tool.assign_dram(pu_num, mkl_Input_to_row, ml_Out_to_row, partition)

        codegen_tool = Codegen(require_power_of_2=args.po2)
        codegen_tool.set_gen()

        gen_code, inst_count, _ = codegen_tool.codegen(
            args.workload, compute_level, pu_num, partition,
            simd_k, mkl_Input_to_row, simd_l, ml_Out_to_row,
            hw_id_list,
            (input_bank, input_row_offset,
             weight_bank, weight_row_offset,
             output_bank, output_row_offset),
            cmd_threshold=0
        )

        # ? ANALYTICAL LATENCY
        sim_result = codegen_tool.predict_result

        inst_num, pu_dram_num, host_dram_num, row_change_num = \
            codegen_tool.get_matrix()

        if sim_result < best_result:
            best_result = sim_result
            best_design = [design_point]
            best_metrix = [inst_num, pu_dram_num, host_dram_num, row_change_num]

    # ================================
    # WRITE CSV
    # ================================
    writer.writerow([
        args.name,
        args.workload,
        best_result
    ] + best_metrix + [
        baseline_sim_result,
        baseline_inst_num,
        baseline_pu_dram_num,
        baseline_host_dram_num,
        baseline_row_change_num
    ])

    csvfile.close()

    # ================================
    # FINAL LOG
    # ================================
    print(f"best_result: {best_result}", file=log_file)
    print(f"best_design: {best_design}", file=log_file)

    if best_result > 0:
        speedup = baseline_sim_result / best_result
    else:
        speedup = 0

    print(f"speedup: {speedup}", file=log_file)

    log_file.close()


if __name__ == '__main__':
    main()
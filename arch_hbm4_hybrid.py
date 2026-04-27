from tools import HW_info


class HBM4HybridSALPIM(HW_info):
    """
    HBM4 Hybrid SAL-PIM Architecture (Stable + Scalable)

    Features:
    - S-ALU (subarray compute)
    - B-ALU (bank-level reduction via grouping)
    - C-ALU (channel-level reduction)
    - SRAM reuse awareness
    """

    def __init__(self, require_power_of_2=True):
        super(HBM4HybridSALPIM, self).__init__(require_power_of_2)

        # =============================
        # ARCH PARAMETERS
        # =============================
        self.ch = 64          # channels
        self.c_alu = 1        # per-channel reduction

        self.s_alu = 16       # S-ALUs per device
        self.b_alu = 4        # B-ALU groups (bank groups)

        self.sram_kb = 32     # SRAM per device

        # =============================
        # INTERNAL STATE
        # =============================
        self.inst_count = [0, 0, 0]
        self.predict_result = 0
        self.inst_info = []

    # =========================================================
    # INIT
    # =========================================================
    def set_gen(self):
        self.inst_info = []

    def inst_info_numeric(self):
        return [
            self.ch,
            self.c_alu,
            self.s_alu,
            self.b_alu,
            self.sram_kb
        ]

    # =========================================================
    # MAIN CODEGEN
    # =========================================================
    def codegen(self, workload, compute_level, pu_num, partition,
                simd_k, mkl_Input_to_row, simd_l, ml_Out_to_row,
                hw_id_list, dram_map, cmd_threshold=0):
    
        # REMOVE OR UPDATE THE CHECK:
        # if workload != 'mm': return [], [0, 0, 0], 0 
    
        # =============================
        # WORKLOAD SIZE
        # =============================
        M = mkl_Input_to_row[0][1] * simd_k
        K = simd_k
        N = simd_l * ml_Out_to_row[0][1]
    
        # For non-MM ops, treat as a single pass over total elements
        if workload in ['elewise', 'softmax', 'layernorm', 'batchnorm']:
            ops_total = M * K # total elements
        else:
            ops_total = max(M * K * N, 1)
        
        # ... rest of your existing cost logic ...


        # =============================
        # ?? NEW MAPPING-AWARE MODEL
        # =============================
        
        # --- Extract tiling info ---
        try:
            tile_m = max(mkl_Input_to_row[0][1], 1)
        except:
            tile_m = 1
        
        try:
            tile_n = max(ml_Out_to_row[0][1], 1)
        except:
            tile_n = 1
        
        tile_k = max(simd_k, 1)
        
        # =============================
        # TRUE PARALLELISM MODEL
        # =============================
        
        # Channel parallelism
        ch_util = min(self.ch, max(tile_m, 1))
        
        # Bank-level parallelism
        bank_util = self.b_alu
        
        # Total compute parallelism
        total_parallel = max(ch_util * bank_util * self.s_alu, 1)
        
        # =============================
        # COMPUTE COST
        # =============================
        compute_cost = ops_total / total_parallel
        
        # =============================
        # MEMORY COST (CRITICAL FIX)
        # =============================
        
        # DRAM traffic
        dram_traffic = (M*K + K*N + M*N)
        
        # SRAM reuse improves ONLY K reuse
        reuse_factor = max(self.sram_kb / 32, 1)
        
        effective_k = max(K / reuse_factor, 1)
        
        #memory_cost = (M * effective_k + effective_k * N + M * N)
        # Refined Memory Cost (Page 20)
        if workload in ['elewise', 'softmax', 'layernorm', 'batchnorm']:
            # Only 1 Read + 1 Write of the total elements
            memory_cost = (M * K) * 2 
        else:
            # Standard GEMM/Conv traffic
            memory_cost = (M * effective_k + effective_k * N + M * N)
        
        # =============================
        # CHANNEL SCALING
        # =============================
        memory_cost /= max(ch_util, 1)
        
        # =============================
        # LOAD BALANCE PENALTY
        # =============================
        imbalance_penalty = max((M / ch_util), 1)
        
        # =============================
        # FINAL COST
        # =============================
        total_cost = (compute_cost + memory_cost) * imbalance_penalty

        # Penalize poor tiling (IMPORTANT)
        if tile_m < self.ch:
            total_cost *= 1.5
        
        if tile_k < 64:
            total_cost *= 1.3
        
        # =============================
        # SAVE RESULT
        # =============================
        self.predict_result = int(total_cost)
        
        # Keep inst_count for logging compatibility
        self.inst_count = [
            int(compute_cost),
            int(memory_cost),
            int(total_cost)
        ]

        # =============================
        # INSTRUCTION GENERATION
        # =============================
        gen_code = []
        uid = 0

        def make_inst(level):
            return [level, "MAC", 1]

        # -----------------------------
        # DE LEVEL (0) - S-ALU
        # -----------------------------
        for _ in range(self.inst_count[0]):
            gen_code.append([
                uid,
                [uid - 1] if uid > 0 else [],
                [make_inst(0)]
            ])
            uid += 1

        # -----------------------------
        # DEVICE LEVEL (1) - B-ALU
        # -----------------------------
        for _ in range(self.inst_count[1]):
            gen_code.append([
                uid,
                [uid - 1],
                [make_inst(1)]
            ])
            uid += 1

        # -----------------------------
        # SYS LEVEL (2) - C-ALU
        # -----------------------------
        for _ in range(self.inst_count[2]):
            gen_code.append([
                uid,
                [uid - 1],
                [make_inst(2)]
            ])
            uid += 1

        self.inst_info = gen_code

        return gen_code, self.inst_count, self.predict_result

    # =========================================================
    # METRICS
    # =========================================================
    def get_matrix(self):
        if hasattr(self, 'inst_count'):
            de, dev, sys = self.inst_count
        else:
            de, dev, sys = 0, 0, 0

        return de, dev, sys, 0
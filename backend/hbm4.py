from tools import *
from backend.base import BaseCodegen
from math import ceil
import numpy as np

class hbmpim_verify(BaseCodegen):
    def __init__(self, require_power_of_2):
        super(hbmpim_verify, self).__init__(require_power_of_2)

        # ==============================
        # ARCH MATCH PARAMETERS
        # ==============================
        self.b_alu = 4   # match arch_hbm4_hybrid
        self.bank_sram = 32768      # 32KB SRAM
        self.input_reuse = True     # enable reuse optimization

        # Predictor for latency estimation (Required for HBM4 Hybrid)
        self.predictor = np.array([
            SimConfig.read_row_change_apox/2,      # 'pu'
            SimConfig.pu_lat,                      # 'pu_col'
            SimConfig.read_row_change_apox/2,      # 'pu_row_change'
            1, 1,                                  # device_reg2buf, device_buf2reg
            SimConfig.write_row_change_apox,       # 'device_buf2bk'
            max(SimConfig.tCCDL, SimConfig.BL/2),  # 'device_buf2bk_col'
            SimConfig.read_row_change_apox,        # 'device_bk2buf'
            max(SimConfig.tCCDL, SimConfig.BL/2),  # 'device_bk2buf_col'
            0, 0, 0, 0,                            # Global Buffer
            SimConfig.read_row_change_apox,        # 'host_read'
            max(SimConfig.tCCDL, SimConfig.BL/2),  # 'host_read_col'
            0, 0, 0, 0,                            # Host write
            SimConfig.de_pu_bf_wl,                 # 'host_write_pu_inbuf'
            SimConfig.BL/2,                        # 'host_write_pu_inbuf_col'
            0, 0                                   # MAC reg
        ])

    def mm_micro(self, mm_schedule, base_group_id,
                    channel_list, rank_list, device_list, pu_num, simd_l,
                    input_bank, input_row_offset, weight_bank, weight_row_offset, output_bank, output_row_offset,
                    m_block, k_block, l_block, b_block,
                    m_row, k_row, l_row, b_row,
                    m_block_corner, k_block_corner, l_block_corner, b_block_corner,
                    om_block, ol_block, ob_block,
                    om_row, ol_row, ob_row,
                    om_block_corner, ol_block_corner, ob_block_corner,
                    pu_m, pu_k, pu_l, pu_b,
                    pu_list, performance_threshold):

        tmp_inst_groups = []
        tmp_inst_list = []
        group_id = base_group_id
        rank_id = 0
        device_mask = [i in device_list for i in range(SimConfig.de)]
        pu_mask = [(i in pu_list) for i in range(pu_num)]

        sram_kb = self.bank_sram / 1024
        reuse_factor = max(min(int(sram_kb / 8), 8), 1)

        for k_row_id in range(k_row):
            k_block_real = k_block if k_row_id < k_row - 1 else k_block_corner
            col_len = k_block_real

            if (not self.input_reuse) or (k_row_id % reuse_factor == 0):
                for channel_id in channel_list:
                    tmp_inst_list.append(
                        self.create_host_write_pu_inbuf(
                            channel_id, rank_id, device_mask, pu_mask, 0, col_len
                        )
                    )

            for l_row_id in range(l_row):
                l_block_real = l_block if l_row_id < l_row - 1 else l_block_corner
                weight_row_id = l_row_id + k_row_id * l_row
                for l_block_id in range(l_block_real):
                    weight_col_offset = l_block_id * k_block_real
                    weight_rowchange = (l_block_id == l_block_real - 1)
                    for channel_id in channel_list:
                        for device_id in device_list:
                            for _ in range(self.b_alu):
                                tmp_inst_list.append(
                                    self.create_device_pu(
                                        channel_id, rank_id, device_id,
                                        pu_num, pu_mask,
                                        (weight_bank, weight_row_offset + weight_row_id, weight_col_offset),
                                        (input_bank, 0, 0),
                                        col_len, weight_rowchange
                                    )
                                )

            for channel_id in channel_list:
                for device_id in device_list:
                    tmp_inst_list.append(
                        self.create_device_buf2bk(
                            channel_id, rank_id, device_id,
                            pu_num, pu_mask,
                            (output_bank, output_row_offset + k_row_id, 0),
                            (False, 0, 0), True
                        )
                    )

        if len(channel_list) > 1:
            for ch in channel_list:
                tmp_inst_list.append(self.create_host_reduce(ch, rank_id, device_mask, 0))

        tmp_inst_groups.append((group_id, [], tmp_inst_list))
        
        return tmp_inst_groups, performance_threshold - len(tmp_inst_list)

    # ================================
    # Element-wise (ReLU, Add, etc.)
    # ================================
    def eltwise_micro(self, op_name, size):
        """
        Generic element-wise op
        size: number of elements
        """
        pu = self.sim_config.de_pu[0]
        latency = self.sim_config.pu_lat
    
        # Parallel execution across PUs
        cycles = (size + pu - 1) // pu
    
        return cycles * latency
    
    
    # ================================
    # Softmax
    # ================================
    def softmax_micro(self, size):
        """
        Softmax = exp + sum + div
        Approximated using PU ops
        """
        pu = self.sim_config.de_pu[0]
        latency = self.sim_config.pu_lat
    
        # Step 1: exp
        exp_cycles = (size + pu - 1) // pu * latency
    
        # Step 2: reduction (sum)
        reduce_cycles = (size + pu - 1) // pu * latency
    
        # Step 3: division
        div_cycles = (size + pu - 1) // pu * latency
    
        total = exp_cycles + reduce_cycles + div_cycles
        return total
    
    
    # ================================
    # LayerNorm
    # ================================
    def layernorm_micro(self, size):
        """
        LayerNorm = mean + variance + normalize
        """
        pu = self.sim_config.de_pu[0]
        latency = self.sim_config.pu_lat
    
        # mean
        mean_cycles = (size + pu - 1) // pu * latency
    
        # variance
        var_cycles = (size + pu - 1) // pu * latency
    
        # normalize (sub + div)
        norm_cycles = (size + pu - 1) // pu * latency
    
        total = mean_cycles + var_cycles + norm_cycles
        return total



    # Backend Fallbacks
    def conv(self, *args, **kwargs): return self.mm_micro(*args, **kwargs)
    def elewise(self, *args, **kwargs): return self.mm_micro(*args, **kwargs)
    def batchnorm(self, *args, **kwargs): return self.mm_micro(*args, **kwargs)
    def softmax(self, *args, **kwargs): return [], 0
    def layernorm(self, *args, **kwargs): return [], 0

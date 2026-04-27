from tools import *
from math import ceil
from backend.hbm4 import hbmpim_verify

class hbmpim:
    def __init__(self, require_power_of_2):
        self.backend = hbmpim_verify(require_power_of_2)

        # ==============================
        # HBM4 CONFIGURATION
        # ==============================
        self.channel_num = 64
        self.rank_num = 1
        self.device_num = 1

        # PUs per device
        self.device_pu_num = 16

        # Channel grouping
        self.channel_group_size = 4

    # =========================================================
    # MATRIX MULTIPLICATION (FIXED 2D PARALLELISM)
    # =========================================================
    def mm(self, mm_schedule, m, k, l, b,
            input_bank, weight_bank, output_bank):
    
        # SAFE tiling (no aggressive heuristics)
        m_block = max(16, m // (self.channel_num * 2))
        k_block = 128
        l_block = 32
        b_block = 1
    
        m_row = ceil(m / m_block)
        k_row = ceil(k / k_block)
        l_row = ceil(l / l_block)
    
        # channel mapping (M dimension)
        m_per_channel = ceil(m_row / self.channel_num)
    
        channel_work_map = []
        for ch in range(self.channel_num):
            if ch * m_per_channel < m_row:
                channel_work_map.append(ch)
    
        inst_groups = []
        group_id = 0
    
        for i in range(0, len(channel_work_map), self.channel_group_size):
            channel_list = channel_work_map[i : i + self.channel_group_size]
    
            tmp_groups, _ = self.backend.mm_micro(
                mm_schedule,
                group_id,
                channel_list,
                [0], [0],
    
                # IMPORTANT: keep hardware width FIXED
                self.device_pu_num,
                1,
    
                input_bank, 0,
                weight_bank, 0,
                output_bank, 0,
    
                m_block, k_block, l_block, b_block,
                m_row, k_row, l_row, 1,
    
                m_block, k_block, l_block, b_block,
                m_block, l_block, b_block,
    
                m_row, l_row, 1,
                m_block, l_block, b_block,
    
                1, 1, 1, 1,
    
                # FULL PU LIST (required)
                list(range(self.device_pu_num)),
    
                performance_threshold=10**9
            )
    
            inst_groups.extend(tmp_groups)
            group_id += 1
    
        return inst_groups

    # =========================================================
    # ELEMENT-WISE OPS
    # =========================================================
    def elewise(self, mm_schedule, m, k, l, b,
                input_bank, weight_bank, output_bank, *args, **kwargs):

        size = m * k * l * b
        cycles = self.backend.eltwise_micro("eltwise", size)
        return [("ELEWISE", cycles)]

    # =========================================================
    # SOFTMAX
    # =========================================================
    def softmax(self, mm_schedule, m, k, l, b,
                input_bank, weight_bank, output_bank, *args, **kwargs):

        size = m * k * l * b
        cycles = self.backend.softmax_micro(size)
        return [("SOFTMAX", cycles)]

    # =========================================================
    # LAYERNORM
    # =========================================================
    def layernorm(self, mm_schedule, m, k, l, b,
                  input_bank, weight_bank, output_bank, *args, **kwargs):

        size = m * k * l * b
        cycles = self.backend.layernorm_micro(size)
        return [("LAYERNORM", cycles)]

    # =========================================================
    # CONV ? MM
    # =========================================================
    def conv(self, mm_schedule, m, k, l, b,
             input_bank, weight_bank, output_bank, *args, **kwargs):

        return self.mm(mm_schedule, m, k, l, b,
                       input_bank, weight_bank, output_bank)

    # =========================================================
    # OPERATOR MAPPING
    # =========================================================
    def add(self, *args, **kwargs): return self.elewise(*args, **kwargs)
    def batchnorm(self, *args, **kwargs): return self.layernorm(*args, **kwargs)
    def bn(self, *args, **kwargs): return self.layernorm(*args, **kwargs)
    def relu(self, *args, **kwargs): return self.elewise(*args, **kwargs)
    def bn_relu(self, *args, **kwargs): return self.layernorm(*args, **kwargs)
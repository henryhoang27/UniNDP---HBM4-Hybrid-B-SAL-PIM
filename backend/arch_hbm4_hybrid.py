# arch_hbm4_hybrid.py
# HBM4 Hybrid SAL-PIM Architecture for UniNDP
# Author: Generated for UniNDP-hpca25-ae integration

from backend.arch_base import BaseArch  # Adjust if your base class is named differently

class HBM4HybridSALPIM(BaseArch):
    """
    HBM4 Hybrid SAL-PIM Architecture
    Channel Level:
        - 1 C-ALU per channel (reduction)
    Bank Level:
        - 1–2 B-ALUs
        - 16–64 KB SRAM buffer
    Subarray Level:
        - 16–32 S-ALUs per subarray
        - 1–4 LUT subarrays
    Modes:
        - Transformer (streaming, LUT-heavy)
        - CNN (buffered, reuse-heavy)
    """

    def __init__(self):
        super().__init__()

        # -------------------------------
        # Channel-level parameters
        # -------------------------------
        self.channels = 8
        self.c_alu_per_channel = 1  # reduction ALU per channel

        # -------------------------------
        # Bank-level parameters
        # -------------------------------
        self.banks_per_channel = 16
        self.b_alu_per_bank = 2  # can be 1–2
        self.bank_sram_kb = 64  # can be 16–64 KB

        # -------------------------------
        # Subarray-level parameters
        # -------------------------------
        self.subarrays_per_bank = 32
        self.s_alus_per_subarray = 32  # 16–32 S-ALUs
        self.lut_subarrays = 4         # 1–4 LUT subarrays

        # -------------------------------
        # Modes
        # -------------------------------
        self.modes = ["transformer", "cnn"]

        # -------------------------------
        # Frequency and performance
        # -------------------------------
        self.freq_ghz = 1.0  # 1 GHz base
        self.ops_per_cycle_salu = 2

        # -------------------------------
        # Energy model (pJ per op)
        # -------------------------------
        self.energy_salu_pj = 0.1
        self.energy_balu_pj = 0.5
        self.energy_calu_pj = 1.0
        self.energy_sram_pj = 5.0 / 32  # per 32-bit access

        # -------------------------------
        # Thermal / Stack
        # -------------------------------
        self.stack_height = 12  # 12-hi HBM4
        self.peak_power_per_channel_w = 6.0

    # -------------------------------
    # Optional helper methods
    # -------------------------------

    def peak_subarray_tops(self):
        """Compute peak TOPS per subarray"""
        return self.s_alus_per_subarray * self.freq_ghz * self.ops_per_cycle_salu

    def peak_bank_tops(self):
        """Compute peak TOPS per bank including all subarrays"""
        tops_sub = self.peak_subarray_tops()
        return self.subarrays_per_bank * tops_sub * (1 + 0.05)  # +5% for B-ALU

    def peak_channel_tops(self):
        """Compute peak TOPS per channel"""
        return self.banks_per_channel * self.peak_bank_tops()

    def peak_chip_tops(self):
        """Compute total peak TOPS for all channels"""
        return self.channels * self.peak_channel_tops()
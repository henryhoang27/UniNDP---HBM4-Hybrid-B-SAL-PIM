class PU:
    """
    Processing Unit (PU) execution model
    Compatible with UniNDP calling convention
    """

    def __init__(self, resource_state, pu_id):
        """
        UniNDP passes:
        PU(resource_state, pu_id)
        """
        self.resource_state = resource_state
        self.pu_id = pu_id

        self.busy = False
        self.remaining_cycles = 0
        self.current_inst = None

    def is_busy(self):
        return self.busy

    def assign(self, inst):
        """
        Assign instruction to PU
        """
        latency = self.execute(inst)
        self.remaining_cycles = latency
        self.busy = True
        self.current_inst = inst

    def tick(self):
        """
        Advance one cycle
        """
        if self.busy:
            self.remaining_cycles -= 1
            if self.remaining_cycles <= 0:
                self.busy = False
                self.current_inst = None

    def execute(self, inst):
        """
        Execute instruction
        inst format: [level, op_type, ...]
        """

        # -----------------------------
        # SAFETY CHECK
        # -----------------------------
        if not isinstance(inst, list) or len(inst) < 2:
            return 1

        op = inst[1]

        # -----------------------------
        # SUPPORTED OPS
        # -----------------------------
        if op == "MAC":
            return 1

        elif op == "LD":
            return 5

        elif op == "ST":
            return 5

        elif op == "LUT":
            return 2

        elif op == "ACC":
            return 2

        # -----------------------------
        # UNKNOWN OPS (SAFE FALLBACK)
        # -----------------------------
        else:
            return 1
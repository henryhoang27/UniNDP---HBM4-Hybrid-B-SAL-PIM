from tools import *
from collections import deque

class inst_group:
    def __init__(self, id, pre_group, command_queue=[]):
        self.id = id
        self.pre_group = pre_group
        self.queue = deque(command_queue)

    def issuable(self, group_list):
        # Can issue if no overlap with pre_group
        if not set(group_list).intersection(set(self.pre_group)):
            return True
        return False

    def is_empty(self):
        return len(self.queue) == 0

    def get_inst(self):
        if self.is_empty():
            return None
        return self.queue[0]

    def issue_inst(self):
        if not self.is_empty():
            self.queue.popleft()


class InstQueue:
    """
    Instruction Queue compatible with UniNDP simulator
    Supports group-based + instruction-level scheduling
    """

    def __init__(self):
        self.groups = []              # all groups
        self.ready_groups = []        # ready groups
        self.inst_queue = []          # flattened instruction queue

    def add_group(self, group_id, inst_list, dependency):
        group = {
            "id": group_id,
            "insts": inst_list,
            "dependency": dependency,
            "issued": False
        }
        self.groups.append(group)

    def update_ready(self):
        """
        Move dependency-free groups to ready queue
        """
        for g in self.groups:
            if not g["issued"]:
                dep = g["dependency"]

                if dep is None or dep == -1 or dep == []:
                    self.ready_groups.append(g)
                    g["issued"] = True

    def _fill_inst_queue(self):
        """
        Move ready groups into instruction queue
        """
        while self.ready_groups:
            g = self.ready_groups.pop(0)
            for inst in g["insts"]:
                self.inst_queue.append(inst)

    def get_inst(self):
        """
        Return a list of instructions (even if single)
        This matches sim.py expectation
        """
    
        # Refill if empty
        if not self.inst_queue:
            self.update_ready()
            self._fill_inst_queue()
    
        # If still empty ? return empty list (NOT None)
        if not self.inst_queue:
            return []
    
        # Return ONE instruction as a list
        inst = self.inst_queue.pop(0)
        return [inst]

    def is_empty(self):
        return (
            all(g["issued"] for g in self.groups)
            and len(self.inst_queue) == 0
        )
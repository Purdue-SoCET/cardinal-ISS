from bitstring import Bits
from functools import singledispatchmethod
import numpy as np

class RegFile:
    # --- Class-Level Shared State ---
    track_use = False
    read_counts = np.zeros(64, dtype=np.uint64)
    write_counts = np.zeros(64, dtype=np.uint64)

    @classmethod
    def enable_tracking(cls):
        """Globally enables tracking for this class and resets counters."""
        cls.track_use = True
        cls.read_counts.fill(0)
        cls.write_counts.fill(0)

    @classmethod
    def dump_usage(cls):
        """Prints a formatted table of global register utilization."""
        if not cls.track_use:
            return
            
        print(f"\n--- {cls.__name__} Global Usage ---")
        print(f"{'Reg':<5} | {'Reads':<7} | {'Writes':<7} | {'Total Accesses':<15}")
        print("-" * 43)
        for i in range(len(cls.read_counts)):
            r_cnt = cls.read_counts[i]
            w_cnt = cls.write_counts[i]
            if r_cnt > 0 or w_cnt > 0:
                print(f"r{i:<3} | {r_cnt:<7} | {w_cnt:<7} | {r_cnt + w_cnt:<15}")
            
    def __init__(self, num_regs: int = 64, threads_per_warp: int = 32) -> None:
        self.arr = np.zeros((num_regs, threads_per_warp), dtype=np.uint32)
        self.num_regs = num_regs
        self.threads_per_warp = threads_per_warp

    def read(self, rd: Bits, track: bool = True) -> np.ndarray:
        if track and self.track_use and type(self) is RegFile:
            self.read_counts[rd.uint] += 1
        
        return self.arr[rd.uint]

    def write(self, rd: Bits, val: np.ndarray, track: bool = True):
        if rd.uint == 0:
            return

        if track and self.track_use and type(self) is RegFile:
            self.write_counts[rd.uint] += 1

        # Print the write array in hex
        hex_array_str = "[" + ", ".join([f"0x{v:08x}" for v in val]) + "]"
        print(f"\tr{rd.uint} <- {hex_array_str}")

        self.arr[rd.uint] = val


class PredicateRegFile(RegFile):
    def __init__(self, num_regs: int = 32, threads_per_warp: int = 32) -> None:
        self.arr = np.zeros((num_regs, threads_per_warp), dtype=bool)
        self.num_regs = num_regs
        self.threads_per_warp = threads_per_warp
        
        self.arr[0] = np.ones(threads_per_warp, dtype=bool)  # set p0 to all ones

    def write(self, pred: Bits, val: np.ndarray):
        if pred.uint == 0:
            return
        
        self.arr[pred.uint] = val


class CsrRegFile(RegFile):
    # Define CSR mapping TODO: Check with hardware
    csr_map = {
        "thread_id": Bits(uint=0x000, length=6),
        "block_id": Bits(uint=0x001, length=6),
        "block_dim": Bits(uint=0x002, length=6),
        "arg_ptr": Bits(uint=0x003, length=6),
    }

    def __init__(self, base_thread_id: int, block_id: int, block_dim: int, arg_ptr: int, threads_per_warp: int = 32) -> None:
        super().__init__(num_regs=4, threads_per_warp=threads_per_warp)

        # Write in values as numpy arrays
        self.arr[self.csr_map["thread_id"].uint] = np.arange(base_thread_id, base_thread_id + threads_per_warp, dtype=np.uint32)
        self.arr[self.csr_map["block_id"].uint] = np.full(threads_per_warp, block_id, dtype=np.uint32)
        self.arr[self.csr_map["block_dim"].uint] = np.full(threads_per_warp, block_dim, dtype=np.uint32)
        self.arr[self.csr_map["arg_ptr"].uint] = np.full(threads_per_warp, arg_ptr, dtype=np.uint32)

    def get_thread_id(self) -> np.ndarray:
        return self.read(self.csr_map["thread_id"])

    def get_block_id(self) -> np.ndarray:
        return self.read(self.csr_map["block_id"])
    
    def get_block_dim(self) -> np.ndarray:
        return self.read(self.csr_map["block_dim"])

    def get_arg_ptr(self) -> np.ndarray:
        return self.read(self.csr_map["arg_ptr"])

    def get_global_thread_id(self) -> np.ndarray:
        return self.get_block_id() * self.get_block_dim() + self.get_thread_id()
    
    def write(self, rd, val):
        raise RuntimeError("CSR registers are read-only and cannot be written to.")
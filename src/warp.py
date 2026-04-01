from bitstring import Bits
from state import State
from reg_file import *
from instr import *
from custom_enums import H_Op

class Warp:
    def __init__(self, mem: Mem, start_pc: int, warp_id: int, block_id: int, threads_per_block: int, arg_ptr: int, threads_per_warp: int = 32):
        self.pc = start_pc
        self.warp_id = warp_id
        
        # Create various register files
        self.rfile = RegFile(threads_per_warp=threads_per_warp)
        self.pfile = PredicateRegFile(threads_per_warp=threads_per_warp)
        self.cfile = CsrRegFile(
            base_thread_id=(warp_id * threads_per_warp), 
            block_id=block_id, 
            block_dim=threads_per_block, 
            arg_ptr=arg_ptr,
            threads_per_warp=threads_per_warp
        )
        
        self.state = State(memory=mem, rfile=self.rfile, pfile=self.pfile)

    def step_instruction(self) -> bool:
        # Fetch instruction
        instr_bits = self.state.memory.read(self.pc, 4)
        instr = Instr.decode(instruction=instr_bits, pc=Bits(uint=self.pc, length=32))
        print(f"\tWarp {self.warp_id} PC: {self.pc:#010x}")

        if instr.op == H_Op.HALT:
            return True  # Warp has halted

        # Evaluate instruction
        instr_ret = instr.eval(self.cfile, self.state)      

        # Update PC  
        if instr_ret is not None:
            self.pc = instr_ret
        else:
            self.pc += 4

        return False # Continue

    def run_until_halt(self):
        print(f"Running Warp {self.warp_id}")
        while not self.step_instruction():
            pass
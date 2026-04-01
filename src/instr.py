from mem import *
from state import *

from abc import ABC, abstractmethod
from bitstring import Bits
from typing import Optional
import logging
import numpy as np

from custom_enums import *
from reg_file import *

logger = logging.getLogger(__name__)

class Instr(ABC):
    # @abstractmethod
    def __init__(self, op: Op) -> None:
        self.op = op

    @abstractmethod
    def eval(self, csr: CsrRegFile, state: State) -> bool:
        pass

    @staticmethod
    def _format_reg_value(reg: Bits, value: Bits) -> str:
        return f"r{reg.uint}=0x{value.uint:08x} ({value.int})"

    @staticmethod
    def decode(instruction: Bits, pc: Bits) -> "Instr":
        # TODO: Investigate the indexing and how the hell it works
        opcode = Bits(bin=instruction.bin[25:29], length=4) # bits 31:27
        funct3 = Bits(bin=instruction.bin[29:32], length=3) # bits 26:24
        rs2    = Bits(bin=instruction.bin[7:13], length=6)  # bits 24:19
        rs1    = Bits(bin=instruction.bin[13:19], length=6) # bits 18:13
        rd     = Bits(bin=instruction.bin[19:25], length=6) # bits 12:7
        imm    = Bits(bin=instruction.bin[7:13], length=6)  # default (I-Type). Make sure to shift for B-type
        pred   = Bits(bin=instruction.bin[2:7], length=5)

        type = Instr_Type(opcode)
        print("- " + type.name + " -")
        match type:
            case Instr_Type.R_TYPE_0:
                op = R_Op_0(funct3)
                print(f"\tfunct={op}, rs1={rs1.int}, rs2={rs2.int}, rd={rd.uint}")  
                ret_instr = R_Instr_0(op=op, rs1=rs1, rs2=rs2, rd=rd)
            case Instr_Type.R_TYPE_1:
                op = R_Op_1(funct3)
                print(f"\tfunct={op}, rs1={rs1.int}, rs2={rs2.int}, rd={rd.uint}")  
                ret_instr = R_Instr_1(op=op, rs1=rs1, rs2=rs2, rd=rd)
            case Instr_Type.R_TYPE_2: # Also depricated B_TYPE_1
                try: # R_TYPE_2
                    op = R_Op_2(funct3)
                    print(f"\tfunct={op}, rs1={rs1.int}, rs2={rs2.int}, rd={rd.uint}")  
                    ret_instr = R_Instr_2(op=op, rs1=rs1, rs2=rs2, rd=rd)
                except:  # B_TYPE_1
                    op = B_Op_1(funct3)
                    ret_instr = B_Instr_1(op=op, rs1=rs1, rs2=rs2, preddest=rd) #reads preddest in the normal rd spot
                    print(f"\tfunct={op}")
            case Instr_Type.I_TYPE_0:
                op = I_Op_0(funct3)
                print(f"\tfunct={op},rd={rd.int},rs1={rs1.int},imm={imm.int}")
                ret_instr = I_Instr_0(op=op, rs1=rs1, imm=imm, rd=rd)
            case Instr_Type.I_TYPE_1:
                op = I_Op_1(funct3)
                print(f"\tfunct={op},imm={imm.int}")
                ret_instr = I_Instr_1(op=op, rs1=rs1, imm=imm, rd=rd)
            case Instr_Type.I_TYPE_2:
                op = I_Op_2(funct3)
                print(f"\tfunct={op}, rd={rd.int}, rs1={rs1.int}, imm={imm.int}")
                ret_instr = I_Instr_2(op=op, rs1=rs1, imm=imm, rd=rd, pc=pc)
            case Instr_Type.S_TYPE_0:
                op = S_Op_0(funct3)
                # rs2 = imm #reads rs2 in imm spot
                print(f"\tfunct={op},imm={rd.int}, rs1={rs1.int}, rs2={rs2.int}")
                ret_instr = S_Instr_0(op=op, rs1=rs1, rs2=rs2, imm=rd) #reads imm in the normal rd spot
            case Instr_Type.B_TYPE_0:
                op = B_Op_0(funct3)
                ret_instr = B_Instr_0(op=op, rs1=rs1, rs2=rs2, preddest=rd) #reads preddest in the normal rd spot
                print(f"\tfunct={op}")
            case Instr_Type.U_TYPE:
                op = U_Op(funct3)
                imm = imm + rs1  # concatenate
                print(f"\tfunct={op},imm={imm.int}, rd={rd.uint}")
                ret_instr = U_Instr(op=op, imm=imm, rd=rd, pc=pc)
            case Instr_Type.J_TYPE:
                op = J_Op(funct3)
                imm = pred + rs2 + rs1  # rs1 + rs2 + pred #concatenate
                print(f"\tfunct={op}, rd={rd.uint}, imm={imm.int}")
                ret_instr = J_Instr(op=op, rd=rd, imm=imm, pc=pc)
            case Instr_Type.C_TYPE:
                op = C_Op(funct3)
                # CSR uses 6 bits [18:13]
                print(f"\tctype, funct={op}, csr={rs1.uint}, rd={rd.uint}")
                ret_instr = C_Instr(op=op, csr1=rs1, rd=rd)
            case Instr_Type.F_TYPE:
                op = F_Op(funct3)
                print(f"\tftype, funct={op}, rd={rd.uint}, rs1={rs1.uint}")
                ret_instr = F_Instr(op=op, rs1=rs1, rd=rd)
            case Instr_Type.P_TYPE:
                op = P_Op(funct3)
                # JPNZ: imm is 12-bit signed from bits [24:13], multiplied by 2 for byte offset
                if op == P_Op.JPNZ:
                    jpnz_imm = Bits(bin=instruction.bin[7:19], length=12)  # bits [24:13]
                    print(f"\tptype, funct={op}, prd={rd}, rs2={rs2}, imm={jpnz_imm.int} (jpnz 12b signed)")
                    ret_instr = P_Instr(op, prd=rd, rs2=rs2, imm=jpnz_imm, pc=pc)
                else:
                    print(f"\tptype, funct={op}, prd={rd}, rs2={rs2}, imm={rs1}")
                    ret_instr = P_Instr(op, prd=rd, rs2=rs2, imm=rs1, pc=pc)
            case Instr_Type.H_TYPE:
                op = H_Op(funct3)
                print(f"\thalt, funct={op}, {funct3}")
                ret_instr = H_Instr(op=op, funct3=funct3)
            case _:
                raise NotImplementedError("Instruction type not implemented yet.")
        
        ret_instr.pred = pred
        return ret_instr


class R_Instr_0(Instr):
    def __init__(self, op: R_Op_0, rs1: Bits, rs2: Bits, rd: Bits) -> None:
        super().__init__(op)
        self.rs1 = rs1
        self.rs2 = rs2
        self.rd = rd

    def eval(self, csr: CsrRegFile, state: State) -> Optional[int]:
        active_mask = state.pfile.read(self.pred)

        if not np.any(active_mask):
            print(f"\tSkipping Instruction, all threads inactive for pred = {self.pred}")
            return None

        rdat1_uint = state.rfile.read(self.rs1)
        rdat2_uint = state.rfile.read(self.rs2)
        rdat1_int = rdat1_uint.view(np.int32)
        rdat2_int = rdat2_uint.view(np.int32)

        match self.op:
            # INT Arithmetic Operations
            case R_Op_0.ADD:
                result = rdat1_int + rdat2_int
            case R_Op_0.SUB:
                result = rdat1_int - rdat2_int
            case R_Op_0.MUL:
                result = rdat1_int * rdat2_int
            case R_Op_0.DIV:
                safe_r2 = np.where(rdat2_int == 0, 1, rdat2_int) # Replace 0 w/ 1
                div_result = rdat1_int // safe_r2
                
                # Emulate original behavior: set result to 0 where division by zero occurred
                result = np.where(rdat2_int == 0, 0, div_result)
                
                # Log warning if any active thread attempted div-by-zero
                if np.any((rdat2_int == 0) & active_mask):
                    logger.warning(f"Division by zero detected in DIV instruction for active threads.")

            # Bitwise Logical Operators
            case R_Op_0.AND:
                result = rdat1_uint & rdat2_uint
            case R_Op_0.OR:
                result = rdat1_uint | rdat2_uint
            case R_Op_0.XOR:
                result = rdat1_uint ^ rdat2_uint

            # Comparison Operations
            case R_Op_0.SLT:
                result = (rdat1_int < rdat2_int).astype(np.uint32)

            case _:
                raise NotImplementedError(f"R-Type operation {self.op} not implemented yet or doesn't exist.")

        current_rd = state.rfile.read(self.rd)
        state.rfile.write(self.rd, np.where(active_mask, result.view(np.uint32), current_rd))
        return None


class R_Instr_1(Instr):
    def __init__(self, op: R_Op_1, rs1: Bits, rs2: Bits, rd: Bits) -> None:
        super().__init__(op)
        self.rs1 = rs1
        self.rs2 = rs2
        self.rd = rd

    def eval(self, csr: CsrRegFile, state: State) -> Optional[int]:
        active_mask = state.pfile.read(self.pred)

        if not np.any(active_mask):
            print(f"\tSkipping Instruction, all threads inactive for pred = {self.pred}")
            return None

        rdat1_uint = state.rfile.read(self.rs1)
        rdat2_uint = state.rfile.read(self.rs2)
        rdat1_int = rdat1_uint.view(np.int32)
        rdat2_int = rdat2_uint.view(np.int32)
        rdat1_float = rdat1_uint.view(np.float32)
        rdat2_float = rdat2_uint.view(np.float32)

        match self.op:
            # Comparison Operations
            case R_Op_1.SLTU:
                result = (rdat1_uint < rdat2_uint).astype(np.uint32)
            
            # Floating Point Arithmetic Operations
            case R_Op_1.ADDF:
                result = rdat1_float + rdat2_float
            case R_Op_1.SUBF:
                result = rdat1_float - rdat2_float
            case R_Op_1.MULF:
                result = rdat1_float * rdat2_float
            case R_Op_1.DIVF:
                safe_r2 = np.where(rdat2_float == 0.0, 1.0, rdat2_float)
                result = rdat1_float / safe_r2
                result = np.where(rdat2_float == 0.0, 0.0, result)
                if np.any((rdat2_float == 0.0) & active_mask):
                    logger.warning(f"Division by zero detected in DIVF instruction for active threads.")

            # Bit Shifting Operations
            case R_Op_1.SLL:
                shift_amount = rdat2_uint & 0x1F  # Mask to 5 bits
                result = rdat1_uint << shift_amount
            case R_Op_1.SRL:
                shift_amount = rdat2_uint & 0x1F
                result = rdat1_uint >> shift_amount
            case R_Op_1.SRA:
                shift_amount = rdat2_uint & 0x1F
                result = (rdat1_int >> shift_amount).astype(np.uint32)  # >> preserves sign for negative numbers

            case _:
                raise NotImplementedError(f"R-Type 1 operation {self.op} not implemented yet or doesn't exist.")

        current_rd = state.rfile.read(self.rd)
        state.rfile.write(self.rd, np.where(active_mask, result.view(np.uint32), current_rd))
        return None


class R_Instr_2(Instr):
    def __init__(self, op: R_Op_2, rs1: Bits, rs2: Bits, rd: Bits) -> None:
        super().__init__(op)
        self.rs1 = rs1
        self.rs2 = rs2
        self.rd = rd

    def eval(self, csr: CsrRegFile, state: State) -> Optional[int]:
        active_mask = state.pfile.read(self.pred)

        if not np.any(active_mask):
            print(f"\tSkipping Instruction, all threads inactive for pred = {self.pred}")
            return None

        rdat1_uint = state.rfile.read(self.rs1)
        rdat2_uint = state.rfile.read(self.rs2)
        rdat1_int = rdat1_uint.view(np.int32)
        rdat2_int = rdat2_uint.view(np.int32)
        rdat1_float = rdat1_uint.view(np.float32)
        rdat2_float = rdat2_uint.view(np.float32)

        match self.op:
            # Comparison Operations
            case R_Op_2.SLTF:
                result = (rdat1_float < rdat2_float).astype(np.uint32)
            case R_Op_2.SGE:
                result = (rdat1_int >= rdat2_int).astype(np.uint32)
            case R_Op_2.SGEU:
                result = (rdat1_uint >= rdat2_uint).astype(np.uint32)
            case R_Op_2.SGEF:
                result = (rdat1_float >= rdat2_float).astype(np.uint32)

            case _:
                raise NotImplementedError(f"R-Type 2 operation {self.op} not implemented yet or doesn't exist.")

        current_rd = state.rfile.read(self.rd)
        state.rfile.write(self.rd, np.where(active_mask, result.view(np.uint32), current_rd))
        return None


class I_Instr_0(Instr):
    def __init__(self, op: I_Op_0, rs1: Bits, rd: Bits, imm: Bits) -> None:
        super().__init__(op)
        self.rs1 = rs1
        self.rd = rd
        self.imm = imm

    def eval(self, csr: CsrRegFile, state: State) -> Optional[int]:
        active_mask = state.pfile.read(self.pred)

        if not np.any(active_mask):
            print(f"\tSkipping Instruction, all threads inactive for pred = {self.pred}")
            return None

        rdat1_int = state.rfile.read(self.rs1).view(np.int32)
        imm_val = self.imm.int  # Sign-extended immediate

        match self.op:
            # Immediate INT Arithmetic
            case I_Op_0.ADDI:
                result = rdat1_int + imm_val

            # Immediate Logical Operators
            case I_Op_0.ORI:
                result = rdat1_int | imm_val
            case I_Op_0.XORI:
                result = rdat1_int ^ imm_val

            # Immediate Comparison
            case I_Op_0.SLTI:
                result = (rdat1_int < imm_val).astype(np.uint32)

            case _:
                raise NotImplementedError(f"I-Type 0 operation {self.op} not implemented yet or doesn't exist.")

        current_rd = state.rfile.read(self.rd)
        state.rfile.write(self.rd, np.where(active_mask, result.view(np.uint32), current_rd))
        return None


class I_Instr_1(Instr):
    def __init__(self, op: I_Op_1, rs1: Bits, rd: Bits, imm: Bits) -> None:
        super().__init__(op)
        self.rs1 = rs1
        self.rd = rd
        self.imm = imm

    def eval(self, csr: CsrRegFile, state: State) -> Optional[int]:
        active_mask = state.pfile.read(self.pred)

        if not np.any(active_mask):
            print(f"\tSkipping Instruction, all threads inactive for pred = {self.pred}")
            return None

        rdat1_uint = state.rfile.read(self.rs1)
        rdat1_int = rdat1_uint.view(np.int32)
        imm_int = self.imm.int  # Sign-extended immediate

        match self.op:
            case I_Op_1.SLTIU:
                result = (rdat1_uint < np.uint32(imm_int & 0xFFFFFFFF)).astype(np.uint32)
            case I_Op_1.SRLI:
                shift_amount = imm_int & 0x1F  # Mask to 5 bits
                result = rdat1_uint >> shift_amount
            case I_Op_1.SRAI:
                shift_amount = imm_int & 0x1F  # Mask to 5 bits
                result = rdat1_int >> shift_amount  # Arithmetic right shift (sign-extends)
            case I_Op_1.SLLI:
                shift_amount = imm_int & 0x1F  # Mask to 5 bits
                result = rdat1_uint << shift_amount

            case _:
                raise NotImplementedError(f"I-Type 1 operation {self.op} not implemented yet or doesn't exist.")

        current_rd = state.rfile.read(self.rd)
        state.rfile.write(self.rd, np.where(active_mask, result.view(np.uint32), current_rd))
        return None


class I_Instr_2(Instr):
    def __init__(self, op: I_Op_2, rs1: Bits, rd: Bits, imm: Bits, pc: Bits = None) -> None:
        super().__init__(op)
        self.rs1 = rs1
        self.rd = rd
        self.imm = imm
        self.pc = pc  # Program counter for JALR

    def eval(self, csr: CsrRegFile, state: State) -> Optional[int]:
        active_mask = state.pfile.read(self.pred)

        if not np.any(active_mask) and self.op != I_Op_2.JALR:
            return None

        rdat1_uint = state.rfile.read(self.rs1)
        imm_val = np.uint32(self.imm.int)  # Sign-extended immediate, then convert to unsigned for address calculation

        addr = rdat1_uint + imm_val # negative immediates should work correctly due to uint32 wrapping
        match self.op:
            # Memory Read Operations
            case I_Op_2.LW:
                result = state.memory.read_vector(addr, 4, active_mask)  # Read 32 bits (4 bytes)
            case I_Op_2.LH:
                result = state.memory.read_vector(addr, 2, active_mask)  # Read 16 bits (2 bytes)
            case I_Op_2.LB:
                result = state.memory.read_vector(addr, 1, active_mask)  # Read 8 bits (1 byte)

            # Jump and Link Register
            case I_Op_2.JALR:
                if self.pc is None: raise RuntimeError("Program counter required for JALR operation")

                # Save return address
                result = self.pc.uint + 4
                state.rfile.write(self.rd, np.full(state.rfile.threads_per_warp, result, dtype=np.uint32))

                # Calculate target address and return - assume reg is only from thread 0
                target_addr = addr[0]
                return target_addr & 0xFFFFFFFE  # Ensure LSB is zero (word-aligned)
            
            case _:
                raise NotImplementedError(f"I-Type operation {self.op} not implemented yet or doesn't exist.")
        
        current_rd = state.rfile.read(self.rd)
        state.rfile.write(self.rd, np.where(active_mask, result.view(np.uint32), current_rd))
        return None


class F_Instr(Instr):
    def __init__(self, op: F_Op, rs1: Bits, rd: Bits) -> None:
        super().__init__(op)
        self.rs1 = rs1
        self.rd = rd

    def eval(self, csr: CsrRegFile, state: State) -> Optional[int]:
        active_mask = state.pfile.read(self.pred)

        if not np.any(active_mask):
            print(f"\tSkipping Instruction, all threads inactive for pred = {self.pred}")
            return None

        rdat1_int = state.rfile.read(self.rs1).view(np.int32)
        rdat1_float = rdat1_int.view(np.float32)

        match self.op:
            # Root Operations
            case F_Op.ISQRT:
                # Prevent domain errors by replacing negative/zero values temporarily
                safe_val = np.where(rdat1_float <= 0.0, 1.0, rdat1_float)
                isqrt_result = 1.0 / np.sqrt(safe_val)
                
                # set result to 0.0 for invalid inputs
                result_float = np.where(rdat1_float <= 0.0, 0.0, isqrt_result)
                result = result_float.astype(np.float32).view(np.uint32)
                
                if np.any((rdat1_float <= 0.0) & active_mask):
                    logger.warning("Invalid value for ISQRT detected for active threads.")

            # Trigonometric Operations
            case F_Op.SIN:
                result = np.sin(rdat1_float).astype(np.float32)
            case F_Op.COS:
                result = np.cos(rdat1_float).astype(np.float32)

            # Type Conversion Operations
            case F_Op.ITOF:
                # Integer to Float
                result = (rdat1_int).astype(np.float32)
            case F_Op.FTOI:
                # Float to Integer (truncate towards zero)
                result = rdat1_float.astype(np.int32)

            case _:
                raise NotImplementedError(f"F-Type operation {self.op} not implemented yet or doesn't exist.")

        current_rd = state.rfile.read(self.rd)
        state.rfile.write(self.rd, np.where(active_mask, result.view(np.uint32), current_rd))
        return None

class S_Instr_0(Instr):
    def __init__(self, op: S_Op_0, rs1: Bits, rs2: Bits, imm: Bits) -> None:
        super().__init__(op)
        self.rs1 = rs1
        self.rs2 = rs2
        self.imm = imm

    def eval(self, csr: CsrRegFile, state: State) -> Optional[int]:
        active_mask = state.pfile.read(self.pred)

        if not np.any(active_mask):
            print(f"\tSkipping Instruction, all threads inactive for pred = {self.pred}")
            return None

        rdat1_uint = state.rfile.read(self.rs1)
        rdat2_uint = state.rfile.read(self.rs2)
        imm_val = np.uint32(self.imm.int)  # Sign-extended immediate, then convert to unsigned for address calculation

        addr = rdat1_uint + imm_val # negative immediates should work correctly due to uint32 wrapping
        match self.op:
            # Memory Write Operations
            case S_Op_0.SW:  # Store Word (32 bits / 4 bytes)
                state.memory.write_vector(addr, rdat2_uint, 4, active_mask)
            case S_Op_0.SH:  # Store Half-Word (16 bits / 2 bytes)
                state.memory.write_vector(addr, rdat2_uint & 0xFFFF, 2, active_mask)
            case S_Op_0.SB:  # Store Byte (8 bits / 1 byte)
                state.memory.write_vector(addr, rdat2_uint & 0xFF, 1, active_mask)

            case _:
                raise NotImplementedError(f"S-Type operation {self.op} not implemented yet or doesn't exist.")
        return None


class B_Instr_0(Instr):
    def __init__(self, op: B_Op_0, rs1: Bits, rs2: Bits, preddest: Bits) -> None:
        super().__init__(op)
        self.rs1 = rs1
        self.rs2 = rs2
        self.preddest = preddest

    def eval(self, csr: CsrRegFile, state: State) -> Optional[int]:
        active_mask = state.pfile.read(self.pred)

        if not np.any(active_mask):
            print(f"\tSkipping Instruction, all threads inactive for pred = {self.pred}")
            return None

        rdat1_uint = state.rfile.read(self.rs1)
        rdat1_int = rdat1_uint.view(np.int32)
        rdat2_uint = state.rfile.read(self.rs2)
        rdat2_int = rdat2_uint.view(np.int32)

        # Evaluate branch condition and write result to predicate register
        match self.op:
            # Comparison Operations (write to predicate register)
            case B_Op_0.BEQ:
                result = rdat1_int == rdat2_int
            case B_Op_0.BNE:
                result = rdat1_int != rdat2_int
            # TODO: Removed depricated branch types
            case B_Op_0.BGE:
                result = rdat1_int >= rdat2_int
            case B_Op_0.BGEU:
                result = rdat1_uint >= rdat2_uint
            case B_Op_0.BLT:
                result = rdat1_int < rdat2_int
            case B_Op_0.BLTU:
                result = rdat1_uint < rdat2_uint
            
            case _:
                raise NotImplementedError(f"B-Type operation {self.op} not implemented yet or doesn't exist.")
        
        current_p = state.pfile.read(self.preddest)
        state.pfile.write(self.preddest, np.where(active_mask, result, current_p))
        return None


class B_Instr_1(Instr):
    def __init__(self, op: B_Op_1, rs1: Bits, rs2: Bits, preddest: Bits) -> None:
        super().__init__(op)
        self.rs1 = rs1
        self.rs2 = rs2
        self.preddest = preddest

    def eval(self, csr: CsrRegFile, state: State) -> Optional[int]:
        active_mask = state.pfile.read(self.pred)

        if not np.any(active_mask):
            print(f"\tSkipping Instruction, all threads inactive for pred = {self.pred}")
            return None

        rdat1_float = state.rfile.read(self.rs1).view(np.float32)
        rdat2_float = state.rfile.read(self.rs2).view(np.float32)

        # Evaluate branch condition and write result to predicate register
        match self.op:
            # Comparison Operations (write to predicate register)
            case B_Op_1.BEQF:
                result = rdat1_float == rdat2_float
            case B_Op_1.BNEF:
                result = rdat1_float != rdat2_float
            case B_Op_1.BGEF:
                result = rdat1_float >= rdat2_float
            case B_Op_1.BLTF:
                result = rdat1_float < rdat2_float
            case _:
                raise NotImplementedError(
                    f"B-Type operation {self.op} not implemented yet or doesn't exist."
                )

        current_p = state.pfile.read(self.preddest)
        state.pfile.write(self.preddest, np.where(active_mask, result, current_p))
        return None


class U_Instr(Instr):
    def __init__(self, op: U_Op, rd: Bits, imm: Bits, pc: Bits = None) -> None:
        super().__init__(op)
        self.rd = rd
        self.imm = imm
        self.pc = pc  # Program counter for AUIPC

    def eval(self, csr: CsrRegFile, state: State) -> Optional[int]:
        active_mask = state.pfile.read(self.pred)

        if not np.any(active_mask):
            print(f"\tSkipping Instruction, all threads inactive for pred = {self.pred}")
            return None

        imm_uint = np.uint32(self.imm.uint & 0xFFF)
        match self.op:
            # Build PC
            case U_Op.AUIPC:
                # Add Upper Immediate to PC
                if self.pc is None:
                    raise RuntimeError("Program counter required for AUIPC operation")
                result = np.full(state.rfile.threads_per_warp, self.pc.int + (self.imm.int << 12), dtype=np.uint32)  # imm is in halfword units, shift left by 12 for byte offset

            # Building Immediates
            case U_Op.LLI:
                rd_val = state.rfile.read(self.rd)
                result = (rd_val & 0xFFFFF000) | imm_uint
            case U_Op.LMI:
                rd_val = state.rfile.read(self.rd)
                result = (rd_val & 0xFF000FFF) | (imm_uint << 12) 
            case U_Op.LUI:
                # Note: imm is 12 bits, but we only use the lower 8 bits
                rd_val = state.rfile.read(self.rd)
                result = (rd_val & 0x00FFFFFF) | ((imm_uint & 0xFF) << 24) # Keep lower 24 bits

            case _:
                raise NotImplementedError(f"U-Type operation {self.op} not implemented yet or doesn't exist.")
        
        current_rd = state.rfile.read(self.rd)
        state.rfile.write(self.rd, np.where(active_mask, result.astype(np.uint32), current_rd))
        return None


class C_Instr(Instr):
    def __init__(self, op: C_Op, rd: Bits, csr1: Bits) -> None:
        super().__init__(op)
        self.rd = rd
        self.csr1 = csr1

    def eval(self, csr: CsrRegFile, state: State) -> Optional[int]:
        active_mask = state.pfile.read(self.pred)

        if not np.any(active_mask):
            print(f"\tSkipping Instruction, all threads inactive for pred = {self.pred}")
            return None
        
        if (self.op != C_Op.CSRR):
            raise NotImplementedError(f"C-Type operation {self.op} not implemented yet or doesn't exist.")
        
        # Transfer from CSR to Register
        result = csr.read(self.csr1)
        state.rfile.write(self.rd, np.where(active_mask, result, state.rfile.read(self.rd)))

        return None


class J_Instr(Instr):
    def __init__(self, op: J_Op, rd: Bits, imm: Bits, pc: Bits) -> None:
        super().__init__(op)
        self.rd = rd
        self.imm = imm
        self.pc = pc

    def eval(self, csr: CsrRegFile, state: State) -> Optional[int]:
        if self.op != J_Op.JAL:
            raise NotImplementedError(
                f"J-Type operation {self.op} not implemented yet or doesn't exist."
            )

        # Return Register
        return_addr = np.uint32(self.pc.int + 4)
        state.rfile.write(self.rd, np.full(state.rfile.threads_per_warp, return_addr, dtype=np.uint32))

        # Update PC (immediate is in halfword units, multiply by 2 for byte offset)
        target_addr = self.pc.int + (self.imm.int * 2)
        return target_addr & 0xFFFFFFFE  # Ensure LSB is zero (word-aligned)


class P_Instr(Instr):
    def __init__(self, op: P_Op, prd: Bits, rs2: Bits, imm: Bits, pc: Bits) -> None:
        super().__init__(op)
        self.prd = prd[1:6]
        self.rs2 = rs2
        self.imm = imm
        self.pc = pc  # Program counter for JPNZ

    def eval(self, csr: CsrRegFile, state: State) -> Optional[int]:
        addr = int(state.rfile.read(self.rs2)[0]) + self.imm.int

        match self.op:
            # Jump Pred
            case P_Op.JPNZ:
                if(np.any(state.pfile.read(self.pred))): # Has at least a predicate bit high
                    return (self.pc.uint + 2*self.imm.int) & 0xFFFFFFFE
                else: # No predicate is set, let pass
                    return None

            # Predicate Access
            case P_Op.PRSW:
                pred_arr = state.pfile.read(self.pred)
                packed_pred = sum(int(b) << i for i, b in enumerate(pred_arr))
                state.memory.write(addr, Bits(uint=packed_pred, length=32), 4)
            case P_Op.PRLW:
                packed_pred = state.memory.read(addr, 4).uint
                pred_arr = np.array([(packed_pred >> i) & 1 for i in range(32)], dtype=bool)
                state.pfile.write(self.prd, pred_arr)

        return None

class H_Instr(Instr):
    def __init__(self, op: H_Op, funct3: Bits, r_pred: Bits = Bits(bin='11111', length=5)) -> None:
        super().__init__(op)

    def eval(self, csr: CsrRegFile, state: State) -> Optional[int]:
        raise RuntimeError("Attempted to evaluate a HALT instruction.")
        return None

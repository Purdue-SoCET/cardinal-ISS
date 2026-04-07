import sys
import argparse
from pathlib import Path

# --- Imports ---
from custom_enums import *
from reg_file import *
from instr import *
from mem import *
from state import *
from thread import *
##########
from collections import defaultdict
##########

# --- Argument Parsing Helper ---
def parse_args():
    parser = argparse.ArgumentParser(
        description="RISC-V/GPU Emulator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument("input_file", type=Path, help="Path to the input binary or hex file")
    parser.add_argument("-t", "--threads-per-block", type=int, default=32, help="Number of threads per block (or per warp)")
    parser.add_argument("-b", "--num-blocks", type=int, default=1, help="Number of thread blocks to simulate")
    parser.add_argument("--start-pc", type=lambda x: int(x, 0), default=0x0, help="Starting Program Counter address (hex or int)")
    parser.add_argument("--mem-format", choices=["bin", "hex"], default="bin", help="Format of the input memory file")
    parser.add_argument("--arg-pointer", type=lambda x: int(x, 0), default=0x0, help="Pointer to arguments in memory")
    parser.add_argument("--log-thread", type=int, default=None, metavar="TID", help="Only print trace output for this thread ID (0-31 within warp). Omit to log all threads.")
    parser.add_argument("--stack-base", type=lambda x: int(x, 0), default=0, help="Base address of the stack region (from compiler). Stack writes in [stack-base, stack-base + threads*blocks*stack-size) are excluded from the memory dump.")
    parser.add_argument("--stack-size", type=lambda x: int(x, 0), default=0, help="Per-thread stack size in bytes (from compiler). Used with --stack-base to compute the excluded range.")
    parser.add_argument("--print-zero", action="store_true", help="Will print all addresses modified, even if the data stored is 0")
    ##########
    parser.add_argument("--count", type=int, choices=[1, 2], default=0, help="Instruction count mode: 1=per-thread, 2=warp total. Omit (or 0) to disable.")
    ##########

    return parser.parse_args()


# --- Main Execution ---
if __name__ == "__main__":
    args = parse_args()

    if not args.input_file.exists():
        print(f"Error: Input file '{args.input_file}' not found.")
        sys.exit(1)

    print(f"Starting Simulation: {args.input_file}")
    print(f"Threads: {args.threads_per_block} | Blocks: {args.num_blocks} | Start PC: {hex(args.start_pc)}")
    warps_per_block = (args.threads_per_block + 31) // 32

    mem = Mem(args.start_pc, str(args.input_file), args.mem_format, args.print_zero is not None)

    total_threads = args.threads_per_block * args.num_blocks
    if args.stack_base and args.stack_size:
        stack_start = args.stack_base - args.stack_size
        stack_end = args.stack_base + (total_threads - 1) * args.stack_size
    else:
        stack_start = 0
        stack_end = 0
    mem.set_stack_range(stack_start, stack_end)

    class _NoOpWriter:
        def write(self, s):
            pass
        def flush(self):
            pass

    _real_stdout = sys.stdout

    for block_id, warp_id in [(b, w) for b in range(args.num_blocks) for w in range(warps_per_block)]:
        pfile = PredicateRegFile(threads_per_warp=32)

        rfiles = []
        states = []
        csr_files = []
        threads = []

        for tid in range(32):
            if args.log_thread is not None and tid != args.log_thread:
                sys.stdout = _NoOpWriter()
            rfiles.append(RegFile())
            states.append(State(memory=mem, rfile=rfiles[tid], pfile=pfile))
            csr_files.append(CsrRegFile(thread_id=(32*warp_id + tid), block_id=block_id, block_dim=args.threads_per_block, arg_ptr=args.arg_pointer))
            threads.append(Thread(state_data=states[tid], start_pc=args.start_pc, csr_file=csr_files[tid]))
            sys.stdout = _real_stdout

        print(f"\n --- Starting Warp: {warp_id} in Block: {block_id} --- ")
        has_halted = False
        while(not has_halted):
            for tid, thread in enumerate(threads):
                is_muted = (args.log_thread is not None and tid != args.log_thread)
                sys.stdout = _NoOpWriter() if is_muted else _real_stdout

                try:
                    thread_halted = thread.step_instruction()
                except Exception as e:
                    sys.stdout = _real_stdout
                    print(f"\n*** CRITICAL ERROR: Thread {tid} crashed at PC 0x{thread.pc:04x} ***")
                    print(f"Re-raise the *** {type(e).__name__}: {e} ***", flush=True)
                    raise

                if(has_halted): assert(thread_halted)
                has_halted = thread_halted
            sys.stdout = _real_stdout

        ##########
        if args.count == 1:
            for thread in threads:
                tid = thread.cfile.get_thread_id()
                print(f"\n=== Thread {tid} Instruction Breakdown (Warp {warp_id}, Block {block_id}) ===")
                total = 0
                for op, count in sorted(thread.instr_counter.items(), key=lambda x: -x[1]):
                    print(f"{op.name:<12} {count}")
                    total += count
                print(f"{'TOTAL':<12} {total}")

        elif args.count == 2:
            print(f"\n=== Warp {warp_id} Instruction Breakdown (Block {block_id}) ===")
            warp_counter = defaultdict(int)
            for thread in threads:
                for op, count in thread.instr_counter.items():
                    warp_counter[op] += count
            total = 0
            for op, count in sorted(warp_counter.items(), key=lambda x: -x[1]):
                print(f"{op.name:<12} {count}")
                total += count
            print(f"{'TOTAL':<12} {total}")
        ##########

    mem.dump()

    print("Simulation Complete.")
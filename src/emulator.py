import sys
import argparse
from pathlib import Path

# --- Imports ---
from custom_enums import *
from reg_file import *
from instr import *
from mem import *
from state import *
from warp import *

# --- Argument Parsing Helper ---
def parse_args():
    parser = argparse.ArgumentParser(
        description="RISC-V/GPU Emulator",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Adding Arguments
    parser.add_argument(
        "input_file",
        type=Path,
        help="Path to the input binary or hex file"
    )
    parser.add_argument(
        "--output_file",
        type=Path,
        default=Path("memsim.hex"),
        help="Path to the output memory dump file"
    )
    parser.add_argument(
        "-t", "--threads-per-block",
        type=int,
        default=32,
        help="Number of threads per block (or per warp)"
    )
    parser.add_argument(
        "-b", "--num-blocks",
        type=int,
        default=1,
        help="Number of thread blocks to simulate"
    )
    parser.add_argument(
        "--start-pc",
        type=lambda x: int(x, 0),
        default=0x0,
        help="Starting Program Counter address (hex or int)"
    )
    parser.add_argument(
        "--mem-format",
        choices=["bin", "hex"],
        default="bin",
        help="Format of the input memory file",
    )
    parser.add_argument(
        "--arg-pointer",
        type=lambda x: int(x, 0),
        default=0x0,
        help="Pointer to arguments in memory"
    )
    parser.add_argument(
        "--track-regfile",
        action="store_true",
        help="Enables tracking of register usage (reads/writes) and prints summary at the end of execution."
    )
    parser.add_argument(
        "--stack-base",
        type=lambda x: int(x, 0),
        default=0,
        help="Base address of the stack region (from compiler). Stack writes in [stack-base, stack-base + threads*blocks*stack-size) are excluded from the memory dump."
    )
    parser.add_argument(
        "--stack-size",
        type=lambda x: int(x, 0),
        default=0,
        help="Per-thread stack size in bytes (from compiler). Used with --stack-base to compute the excluded range."
    )
    parser.add_argument(
        "--print-zero",
        action="store_true",
        help="Will print all addresses modified, even if the data stored is 0"
    )

    return parser.parse_args()


# --- Main Execution ---
if __name__ == "__main__":
    args = parse_args()

    # Validation: Check if input file exists
    if not args.input_file.exists():
        print(f"Error: Input file '{args.input_file}' not found.")
        sys.exit(1)

    if(args.track_regfile is not None):
        RegFile.enable_tracking()
    
    print(f"Starting Simulation: {args.input_file}")
    print(f"Threads: {args.threads_per_block} | Blocks: {args.num_blocks} | Start PC: {hex(args.start_pc)}")
    warps_per_block = (args.threads_per_block + 31) // 32

    # Shared State
    mem = Mem(args.start_pc, str(args.input_file), args.mem_format, args.print_zero is not None)

    # Register stack range on mem immediately so dump_on_exit filters it even on crash
    total_threads = args.threads_per_block * args.num_blocks
    if args.stack_base and args.stack_size:
        # Thread i's frame: [BASE_STACK + (i-1)*size, BASE_STACK + i*size)
        # Thread 0 goes one frame below BASE_STACK; thread N-1 ends at BASE_STACK + (N-1)*size.
        stack_start = args.stack_base - args.stack_size
        stack_end = args.stack_base + (total_threads - 1) * args.stack_size
    else:
        stack_start = 0
        stack_end = 0
    mem.set_stack_range(stack_start, stack_end)

    for block_id, warp_id in [(b, w) for b in range(args.num_blocks) for w in range(warps_per_block)]:
        print(f"\n --- Starting Warp: {warp_id} in Block: {block_id} --- ")

        # Setup Warp
        warp = Warp(
            mem=mem,
            start_pc=args.start_pc,
            warp_id=warp_id,
            block_id=block_id,
            threads_per_block=args.threads_per_block,
            arg_ptr=args.arg_pointer,
            threads_per_warp=32
        )


        # Run Warp
        has_halted = False
        try:
            warp.run_until_halt()
        except Exception as e:
            print(f"\n*** CRITICAL ERROR: Warp {warp_id} crashed at PC 0x{warp.pc:04x} ***")
            print(f"Re-raise the *** {type(e).__name__}: {e} ***", flush=True)
            raise e


    mem.dump(str(args.output_file))
    RegFile.dump_usage()
    print("Simulation Complete.")
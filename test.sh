#!/bin/bash

# ==========================================
# Configuration
# ==========================================
ASSEMBLER_SCRIPT="tool"
OPCODES="../assembler/opcodes.txt"
TEST_ROOT="tests"
DIFF_DIR="test_diffs"

# Intermediate files
RAW_ASM_OUTPUT="raw_instr.hex"        
FORMATTED_INSTR="formatted_instr.hex" 
MEMINIT="meminit.hex"                 
EMU_OUTPUT="memsim.hex"             
FINAL_EXPECTED="final_expected_combined.hex"
TEMP_CMD_LOG="temp_command_output.txt"
TEMP_DIFF_LOG="temp_diff.log"

# Counters
PASS_COUNT=0
FAIL_COUNT=0
MISSING_COUNT=0

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[0;33m'
NC='\033[0m'

# ==========================================
# Argument Parsing
# ==========================================
FAILS_ONLY=0
POSITIONAL_ARGS=()

while [[ $# -gt 0 ]]; do
  case $1 in
    -f|--fails-only)
      FAILS_ONLY=1
      shift
      ;;
    *)
      POSITIONAL_ARGS+=("$1")
      shift
      ;;
  esac
done

# Restore positional arguments (for the search pattern)
set -- "${POSITIONAL_ARGS[@]}"
SEARCH_PATTERN="${1:-*.s}"

if [[ "$SEARCH_PATTERN" != *".s" ]]; then SEARCH_PATTERN="$SEARCH_PATTERN.s"; fi

# ==========================================
# Setup
# ==========================================
mkdir -p "$DIFF_DIR"
rm -rf "$DIFF_DIR"/* # Use -rf to clear out old subdirectories

if [ $FAILS_ONLY -eq 0 ]; then
    echo "========================================"
    echo "      Starting GPU System Tests"
    echo "      Root:    $TEST_ROOT"
    echo "      Pattern: $SEARCH_PATTERN"
    echo "========================================"
else
    echo "Running tests in --fails-only mode..."
fi

files_found=$(find "$TEST_ROOT" -name "$SEARCH_PATTERN" | sort)

if [ -z "$files_found" ]; then
    echo -e "${RED}Error:${NC} No files found matching '$SEARCH_PATTERN'"
    exit 1
fi

# ==========================================
# Main Test Loop
# ==========================================
for asm_file in $files_found; do
    dir_name=$(dirname "$asm_file")
    base_name=$(basename "$asm_file" .s)

    # --------------------------------------
    # 1. Run Assembler
    # --------------------------------------
    "$ASSEMBLER_SCRIPT" --asm "$asm_file" -o "$RAW_ASM_OUTPUT" --hex > "$TEMP_CMD_LOG" 2>&1
    
    if [ $? -ne 0 ]; then
        echo -e "${RED}[ASM FAIL]${NC} $base_name"
        
        # Create dedicated failure directory
        FAIL_DIR="$DIFF_DIR/${base_name}_asm_fail"
        mkdir -p "$FAIL_DIR"
        mv "$TEMP_CMD_LOG" "$FAIL_DIR/exec.log"
        
        ((FAIL_COUNT++))
        continue
    fi

    # --------------------------------------
    # 2. Prepare Base Memory Image
    # --------------------------------------
    awk '{printf "0x%08x 0x%s\n", (NR-1)*4, $0}' "$RAW_ASM_OUTPUT" > "$FORMATTED_INSTR"

    input_data_file=$(find "$dir_name" -maxdepth 1 -name "${base_name}_data.hex" | head -n 1)

    cat "$FORMATTED_INSTR" > "$MEMINIT"
    if [ -n "$input_data_file" ]; then
        cat "$input_data_file" >> "$MEMINIT"
    fi

    # --------------------------------------
    # 3. Find All Test Configurations
    # --------------------------------------
    expected_files=$(find "$dir_name" -maxdepth 1 -name "${base_name}_exp_*.hex" | sort)

    # --------------------------------------
    # 4. Run Tests
    # --------------------------------------
    if [ -z "$expected_files" ]; then
        # --- CASE A: No Expected Files ---
        THREADS=32
        BLOCKS=1
        
        python3 src/emulator.py "$MEMINIT" -t "$THREADS" -b "$BLOCKS" --mem-format hex > "$TEMP_CMD_LOG" 2>&1
        
        if [ $? -ne 0 ] || [ ! -f "$EMU_OUTPUT" ]; then
            echo -e "${RED}[RUN FAIL]${NC} $base_name (t=$THREADS)"
            
            FAIL_DIR="$DIFF_DIR/${base_name}_run_fail"
            mkdir -p "$FAIL_DIR"
            cp "$MEMINIT" "$FAIL_DIR/meminit.hex"
            mv "$TEMP_CMD_LOG" "$FAIL_DIR/exec.log"
            
            ((FAIL_COUNT++))
        else
            if [ $FAILS_ONLY -eq 0 ]; then
                echo -e "${YELLOW}[NO REF]${NC}   $base_name (t=$THREADS) - Output saved"
            fi
            
            OUT_DIR="$DIFF_DIR/${base_name}_no_ref"
            mkdir -p "$OUT_DIR"
            cp "$EMU_OUTPUT" "$OUT_DIR/gen.hex"
            cp "$MEMINIT" "$OUT_DIR/meminit.hex"
            cp "$TEMP_CMD_LOG" "$OUT_DIR/exec.log"
            
            ((MISSING_COUNT++))
        fi

    else
        # --- CASE B: Multiple Configurations ---
        for exp_file in $expected_files; do
            THREADS=32
            BLOCKS=1
            if [[ "$exp_file" =~ _t([0-9]+) ]]; then THREADS="${BASH_REMATCH[1]}"; fi
            if [[ "$exp_file" =~ _b([0-9]+) ]]; then BLOCKS="${BASH_REMATCH[1]}"; fi
            
            test_id="${base_name}_t${THREADS}_b${BLOCKS}"

            python3 src/emulator.py "$MEMINIT" -t "$THREADS" -b "$BLOCKS" --mem-format hex > "$TEMP_CMD_LOG" 2>&1
            
            if [ $? -ne 0 ] || [ ! -f "$EMU_OUTPUT" ]; then
                echo -e "${RED}[RUN FAIL]${NC} $base_name (t=$THREADS, b=$BLOCKS)"
                
                FAIL_DIR="$DIFF_DIR/${test_id}_run_fail"
                mkdir -p "$FAIL_DIR"
                cp "$MEMINIT" "$FAIL_DIR/meminit.hex"
                cp "$TEMP_CMD_LOG" "$FAIL_DIR/exec.log"
                
                ((FAIL_COUNT++))
                continue
            fi
            
            cat "$FORMATTED_INSTR" "$exp_file" > "$FINAL_EXPECTED"

            # Output diff to a temp file first
            diff -u -w -i "$EMU_OUTPUT" "$FINAL_EXPECTED" > "$TEMP_DIFF_LOG"
            
            if [ $? -eq 0 ]; then
                if [ $FAILS_ONLY -eq 0 ]; then
                    echo -e "${GREEN}[PASS]${NC}     $base_name (t=$THREADS, b=$BLOCKS)"
                fi
                rm -f "$TEMP_DIFF_LOG"
                ((PASS_COUNT++))
            else
                echo -e "${RED}[FAIL]${NC}     $base_name (t=$THREADS, b=$BLOCKS)"
                
                # Create standard failure directory
                FAIL_DIR="$DIFF_DIR/${test_id}"
                mkdir -p "$FAIL_DIR"
                
                cp "$EMU_OUTPUT" "$FAIL_DIR/gen.hex"
                cp "$FINAL_EXPECTED" "$FAIL_DIR/exp.hex"
                cp "$MEMINIT" "$FAIL_DIR/meminit.hex"
                cp "$TEMP_CMD_LOG" "$FAIL_DIR/exec.log" 
                mv "$TEMP_DIFF_LOG" "$FAIL_DIR/diff.log"
                
                ((FAIL_COUNT++))
            fi
        done
    fi
done

# ==========================================
# Cleanup
# ==========================================
rm -f "$RAW_ASM_OUTPUT" "$EMU_OUTPUT" "$FORMATTED_INSTR" "$FINAL_EXPECTED" "$TEMP_CMD_LOG" "$MEMINIT" "$TEMP_DIFF_LOG"

echo "========================================"
echo "Summary"
echo -e "Passed:  ${GREEN}$PASS_COUNT${NC}"
echo -e "Failed:  ${RED}$FAIL_COUNT${NC}"
echo -e "No Ref:  ${YELLOW}$MISSING_COUNT${NC}"

if [ $FAIL_COUNT -gt 0 ]; then
    echo "Check '$DIFF_DIR/' for organized failure artifacts."
    exit 1
fi
exit 0
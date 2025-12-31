#!/bin/bash

# Memory Benchmark Comparison Script
# Compares cgadimpl vs libtorch memory performance
# No Python required - uses bash for parsing

set -e

# Configuration
CGAD_EXECUTABLE="/home/blubridge-038/Downloads/cgadimpl-experiment/cgadimpl/build/test_simple_mlp"
TORCH_EXECUTABLE="/home/blubridge-038/libtorch/build/test_libtorch_mlp"
OUTPUT_DIR="/home/blubridge-038/Downloads/cgadimpl-experiment"

echo "=== Memory Benchmark Comparison: cgadimpl vs libtorch ==="
echo ""

# Verify executables exist
if [ ! -f "$CGAD_EXECUTABLE" ]; then
    echo "Error: cgadimpl executable not found at $CGAD_EXECUTABLE"
    exit 1
fi

if [ ! -f "$TORCH_EXECUTABLE" ]; then
    echo "Error: libtorch executable not found at $TORCH_EXECUTABLE"
    exit 1
fi

echo "✓ Both executables found"
echo ""

# Function to get GPU memory before execution
get_gpu_mem() {
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1
}

# Function to run benchmark with memory monitoring
run_benchmark() {
    local name=$1
    local executable=$2
    local output_prefix="${OUTPUT_DIR}/${name}"
    
    echo "========================================"
    echo "  Benchmarking: ${name}"
    echo "========================================"
    echo ""
    
    # Get baseline memory usage
    local mem_before=$(get_gpu_mem)
    
    # Start high-frequency memory monitoring in background
    rm -f "${output_prefix}_peak_mem.log"
    (
        while true; do
            nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> "${output_prefix}_peak_mem.log" 2>/dev/null
            sleep 0.05
        done
    ) &
    local monitor_pid=$!
    
    # Run executable with timing
    echo "Running ${name}..."
    local start_time=$(date +%s.%N)
    ${executable} > "${output_prefix}_output.log" 2>&1
    local end_time=$(date +%s.%N)
    
    # Stop monitoring
    kill ${monitor_pid} 2>/dev/null || true
    wait ${monitor_pid} 2>/dev/null || true
    
    # Get peak memory from the log
    local peak_mem=$(sort -n "${output_prefix}_peak_mem.log" | tail -1)
    if [ -z "$peak_mem" ]; then peak_mem=$mem_before; fi
    
    # Calculate elapsed time
    local elapsed=$(echo "$end_time - $start_time" | bc)
    
    # Extract iteration time from output
    local avg_iter_time=$(grep "Average time" "${output_prefix}_output.log" | awk '{print $(NF-1)}')
    if [ -z "$avg_iter_time" ]; then avg_iter_time="0"; fi
    
    # Store results
    echo "${name}_mem_before=${mem_before}" >> "${OUTPUT_DIR}/results.txt"
    echo "${name}_peak_mem=${peak_mem}" >> "${OUTPUT_DIR}/results.txt"
    echo "${name}_elapsed=${elapsed}" >> "${OUTPUT_DIR}/results.txt"
    echo "${name}_avg_iter=${avg_iter_time}" >> "${OUTPUT_DIR}/results.txt"
    
    echo "  Memory before: ${mem_before} MB"
    echo "  Peak memory:   ${peak_mem} MB"
    echo "  Total time:    ${elapsed} seconds"
    echo "  Avg iteration: ${avg_iter_time} seconds"
    echo ""
}

# Function to run nsys profiling
run_nsys_profile() {
    local name=$1
    local executable=$2
    local output_prefix="${OUTPUT_DIR}/${name}"
    
    echo "Running nsys profile for ${name}..."
    
    nsys profile \
        --stats=true \
        --force-overwrite=true \
        -o "${output_prefix}_nsys" \
        ${executable} > "${output_prefix}_nsys_full.log" 2>&1 || true
    
    # Extract memory operation stats if available
    if [ -f "${output_prefix}_nsys.nsys-rep" ]; then
        nsys stats "${output_prefix}_nsys.nsys-rep" \
            --report cuda_api_sum \
            > "${output_prefix}_nsys_api.txt" 2>&1 || true
    fi
    
    echo "✓ nsys profiling complete for ${name}"
}

# Function to run ncu profiling for memory bandwidth
run_ncu_profile() {
    local name=$1
    local executable=$2
    local output_prefix="${OUTPUT_DIR}/${name}"
    
    echo "Running ncu profile for ${name} (DRAM throughput)..."
    
    # Run ncu to get DRAM throughput percentage
    # We use --csv to make parsing easier and --metrics to get specific data
    ncu --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed \
        --csv \
        --target-processes all \
        ${executable} > "${output_prefix}_ncu_raw.csv" 2>&1 || true
    
    # Parse the CSV to get the average DRAM throughput across all kernels
    # The metric value is usually in the last column
    local avg_bandwidth=$(awk -F',' '/dram__throughput.avg.pct_of_peak_sustained_elapsed/ {gsub(/"/, "", $NF); sum+=$NF; count++} END {if (count > 0) print sum/count; else print "0"}' "${output_prefix}_ncu_raw.csv")
    
    echo "${name}_avg_bandwidth=${avg_bandwidth}" >> "${OUTPUT_DIR}/results.txt"
    echo "✓ ncu profiling complete for ${name}: Avg DRAM Throughput ${avg_bandwidth}%"
}

# Clear previous results
rm -f "${OUTPUT_DIR}/results.txt"

cd "${OUTPUT_DIR}"

echo "Starting benchmarks..."
echo ""

# Run basic benchmarks with nvidia-smi
run_benchmark "cgadimpl" "${CGAD_EXECUTABLE}"
run_benchmark "libtorch" "${TORCH_EXECUTABLE}"

# Run nsys profiling (optional, takes longer)
echo ""
echo "Running nsys profiling (this may take a minute)..."
run_nsys_profile "cgadimpl" "${CGAD_EXECUTABLE}"
run_nsys_profile "libtorch" "${TORCH_EXECUTABLE}"

# Run ncu profiling for bandwidth
echo ""
echo "Running ncu profiling for memory bandwidth..."
run_ncu_profile "cgadimpl" "${CGAD_EXECUTABLE}"
run_ncu_profile "libtorch" "${TORCH_EXECUTABLE}"

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Generating Comparison Report"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# Read results
source "${OUTPUT_DIR}/results.txt"

# Calculate differences
mem_diff=$(echo "$libtorch_peak_mem - $cgadimpl_peak_mem" | bc)
# Handle scientific notation for time difference using awk
time_diff=$(awk -v t1="$cgadimpl_avg_iter" -v t2="$libtorch_avg_iter" 'BEGIN {printf "%.6f", t2 - t1}')

if (( $(echo "$mem_diff > 0" | bc -l) )); then
    mem_winner="cgadimpl (uses less memory)"
else
    mem_winner="libtorch (uses less memory)"
fi

if (( $(echo "$time_diff > 0" | bc -l) )); then
    time_winner="cgadimpl (faster)"
else
    time_winner="libtorch (faster)"
fi

bandwidth_diff=$(awk -v b1="$cgadimpl_avg_bandwidth" -v b2="$libtorch_avg_bandwidth" 'BEGIN {printf "%.2f", b1 - b2}')

if (( $(echo "$bandwidth_diff > 0" | bc -l) )); then
    bandwidth_winner="cgadimpl (higher utilization)"
else
    bandwidth_winner="libtorch (higher utilization)"
fi

# Generate report
cat > "${OUTPUT_DIR}/memory_comparison_report.md" << EOF
# Memory Benchmark Comparison Report

**Generated:** $(date)  
**Test:** SimpleMLP (10→50→1), Batch size: 64, Iterations: 100

## Summary

| Metric | cgadimpl | libtorch | Difference | Winner |
|--------|----------|----------|------------|--------|
| Peak GPU Memory (MB) | ${cgadimpl_peak_mem} | ${libtorch_peak_mem} | ${mem_diff} MB | ${mem_winner} |
| Avg Iteration Time (s) | ${cgadimpl_avg_iter} | ${libtorch_avg_iter} | ${time_diff} s | ${time_winner} |
| Avg DRAM Throughput (%) | ${cgadimpl_avg_bandwidth}% | ${libtorch_avg_bandwidth}% | ${bandwidth_diff}% | ${bandwidth_winner} |

## Detailed Results

### cgadimpl
- **Memory before test:** ${cgadimpl_mem_before} MB
- **Peak memory during test:** ${cgadimpl_peak_mem} MB
- **Memory used by test:** \$(echo "${cgadimpl_peak_mem} - ${cgadimpl_mem_before}" | bc) MB
- **Total execution time:** ${cgadimpl_elapsed} seconds
- **Average iteration time:** ${cgadimpl_avg_iter} seconds
- **Average DRAM Throughput:** ${cgadimpl_avg_bandwidth}%

### libtorch
- **Memory before test:** ${libtorch_mem_before} MB
- **Peak memory during test:** ${libtorch_peak_mem} MB
- **Memory used by test:** \$(echo "${libtorch_peak_mem} - ${libtorch_mem_before}" | bc) MB
- **Total execution time:** ${libtorch_elapsed} seconds
- **Average iteration time:** ${libtorch_avg_iter} seconds
- **Average DRAM Throughput:** ${libtorch_avg_bandwidth}%

## Raw Output Files

- \`cgadimpl_output.log\` - cgadimpl execution output
- \`libtorch_output.log\` - libtorch execution output
- \`cgadimpl_mem.log\` - nvidia-smi memory monitoring for cgadimpl
- \`libtorch_mem.log\` - nvidia-smi memory monitoring for libtorch
- \`cgadimpl_nsys_full.log\` - nsys profiling output for cgadimpl
- \`libtorch_nsys_full.log\` - nsys profiling output for libtorch
EOF

echo "Report generated: ${OUTPUT_DIR}/memory_comparison_report.md"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Benchmark Complete!"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

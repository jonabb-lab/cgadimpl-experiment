# Memory Benchmark Comparison Report

**Generated:** Wed 31 Dec 2025 09:41:33 AM IST  
**Test:** SimpleMLP (10→50→1), Batch size: 64, Iterations: 100

## Summary

| Metric | cgadimpl | libtorch | Difference | Winner |
|--------|----------|----------|------------|--------|
| Peak GPU Memory (MB) | 660 | 683 | 23 MB | cgadimpl (uses less memory) |
| Avg Iteration Time (s) | 0.000379537 | 9.2674e-05 | -0.000287 s | libtorch (faster) |
| Avg DRAM Throughput (%) | 0% | 0% | 0.00% | libtorch (higher utilization) |

## Detailed Results

### cgadimpl
- **Memory before test:** 515 MB
- **Peak memory during test:** 660 MB
- **Memory used by test:** $(echo "660 - 515" | bc) MB
- **Total execution time:** .378834422 seconds
- **Average iteration time:** 0.000379537 seconds
- **Average DRAM Throughput:** 0%

### libtorch
- **Memory before test:** 515 MB
- **Peak memory during test:** 683 MB
- **Memory used by test:** $(echo "683 - 515" | bc) MB
- **Total execution time:** .799358291 seconds
- **Average iteration time:** 9.2674e-05 seconds
- **Average DRAM Throughput:** 0%

## Raw Output Files

- `cgadimpl_output.log` - cgadimpl execution output
- `libtorch_output.log` - libtorch execution output
- `cgadimpl_mem.log` - nvidia-smi memory monitoring for cgadimpl
- `libtorch_mem.log` - nvidia-smi memory monitoring for libtorch
- `cgadimpl_nsys_full.log` - nsys profiling output for cgadimpl
- `libtorch_nsys_full.log` - nsys profiling output for libtorch

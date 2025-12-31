# #!/bin/bash
set -euo pipefail

# --- Configuration ---
BUILD_TYPE="Debug"

# This is the most reliable way to tell CMake which compiler to use.
export CUDACXX=/usr/local/cuda-13.0/bin/nvcc

# --- Path Setup ---
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CGADIMPL_DIR="$ROOT/cgadimpl"
CGADIMPL_BUILD="$CGADIMPL_DIR/build"
KERNELS_DIR="$ROOT/kernels"
KERNELS_BUILD="$KERNELS_DIR/build"
TENSOR_DIR="$ROOT/tensor"
NOVA_COMPILER_DIR="$ROOT/Nova-Compiler"
NOVA_COMPILER_BUILD="$NOVA_COMPILER_DIR/build"
MLIR_DIR="/home/blubridge-038/Desktop/llvm-project/build/lib/cmake/mlir"
LLVM_DIR="/home/blubridge-038/Desktop/llvm-project/build/lib/cmake/llvm"

echo "== Build Type:    $BUILD_TYPE"
echo "== Using CUDA CXX: $(which nvcc)"

# --- Incremental Build (default) ---
# To force a clean rebuild, run: rm -rf cgadimpl/build kernels/build tensor/lib
# This script now does incremental builds by default for faster compilation

# =========================================================================
# ====> STEP 1: BUILD THE TENSOR LIBRARY (INCREMENTAL) <====
# =========================================================================
echo "== Building tensor library"
cd "${TENSOR_DIR}"
make -j16
cd "${ROOT}"

# =========================================================================
# ====> STEP 1.5: BUILD NOVA COMPILER <====
# =========================================================================
echo "== Configuring Nova Compiler"
cmake -S "$NOVA_COMPILER_DIR" -B "$NOVA_COMPILER_BUILD" \
    -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
    -DMLIR_DIR="$MLIR_DIR" \
    -DLLVM_DIR="$LLVM_DIR"

echo "== Building Nova Compiler"
cmake --build "$NOVA_COMPILER_BUILD" -- -j16

# --- STEP 2: Configure and build the core cgadimpl library ---
echo "== Configuring core"
cmake -S "$CGADIMPL_DIR" -B "$CGADIMPL_BUILD" \
    -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
    -DMLIR_DIR="$MLIR_DIR" \
    -Dmlir-compiler_DIR="$NOVA_COMPILER_BUILD"

echo "== Building core"
cmake --build "$CGADIMPL_BUILD" -- -j16

# --- STEP 3: Configure and build the kernel plugins ---
echo "== Configuring kernel plugins"
cmake -S "$KERNELS_DIR" -B "$KERNELS_BUILD" \
  -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
  -DCGADIMPL_INCLUDE_DIR="$CGADIMPL_DIR/include" \
  -DMLIR_DIR="$MLIR_DIR"

echo "== Building kernel plugins"
cmake --build "$KERNELS_BUILD" -- -j16

# --- STEP 4: Stage build artifacts for testing ---
echo "== Copying kernel plugins to test directory"
cp "$KERNELS_BUILD/cpu/libagkernels_cpu.so" "$CGADIMPL_BUILD/"
cp "$KERNELS_BUILD/gpu/libagkernels_cuda.so" "$CGADIMPL_BUILD/"

# --- STEP 5: Run tests ---
echo "== Staging complete. Running tests..."
cd "$CGADIMPL_BUILD"
ctest --output-on-failure
cd "$ROOT"

echo "✅ Build and test run process finished."
#!/usr/bin/env bash

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
BUILD="$ROOT/build"

mkdir -p "$BUILD"

g++ -O3 -std=c++17 -fopenmp \
    "$ROOT/V2/src/sw_openmp.cpp" \
    -o "$BUILD/sw_openmp"

g++ -O3 -std=c++17 -mavx2 \
    "$ROOT/V3/src/sw_simd_avx2.cpp" \
    -o "$BUILD/sw_simd_avx2"

g++ -O3 -std=c++17 \
    "$ROOT/V3/src/sw_traceback_compact.cpp" \
    -o "$BUILD/sw_traceback_compact"

if command -v nvcc >/dev/null 2>&1; then

    ARCH="${CUDA_ARCH:-sm_75}"

    nvcc -O3 -std=c++17 -arch="$ARCH" \
        "$ROOT/V2/src/sw_cuda_affine.cu" \
        -o "$BUILD/sw_cuda_affine"

    nvcc -O3 -std=c++17 -arch="$ARCH" \
        "$ROOT/V3/src/sw_cuda_tunable.cu" \
        -o "$BUILD/sw_cuda_tunable"

else
    echo "CUDA compiler unavailable. GPU build skipped."
fi

echo "Build completed."

#!/usr/bin/env bash
# Build all three standalone sm_86 native CUDA shared libraries into exllamav3/generator/
# and run their CPU self-tests.
#
# Usage:
#   CUDA_HOME=/usr/local/cuda-13.4 ./native_drivers/build_linux.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
NVCC="${NVCC:-${CUDA_HOME}/bin/nvcc}"
CXX="${CXX:-g++}"
ARCH="${CUDA_ARCH:-sm_86}"
OUT_DIR="${REPO_ROOT}/exllamav3/generator"

echo "[build_linux] REPO_ROOT=${REPO_ROOT}"
echo "[build_linux] NVCC=${NVCC} ARCH=${ARCH}"

# 1. Dual-lane pinned host relay (Stage-5 Ping-Pong Fleet)
"${NVCC}" -std=c++17 -arch="${ARCH}" -O3 --shared -Xcompiler -fPIC \
    -o "${OUT_DIR}/dual_lane_relay.so" \
    "${REPO_ROOT}/native_drivers/dual_lane_relay/dual_lane_relay.cu"
echo "[build_linux] Built ${OUT_DIR}/dual_lane_relay.so"

# 2. Native C++ Tree-16 decode driver
"${NVCC}" -std=c++17 -arch="${ARCH}" -O3 --shared -Xcompiler -fPIC \
    -I"${REPO_ROOT}/native_drivers/native_decode_driver" \
    -o "${OUT_DIR}/native_decode_driver.so" \
    "${REPO_ROOT}/native_drivers/native_decode_driver/native_decode_driver.cu"
echo "[build_linux] Built ${OUT_DIR}/native_decode_driver.so"

# 3. Shadow-lookahead extended native driver (sm_86)
"${NVCC}" -std=c++17 -arch="${ARCH}" -O3 --shared -Xcompiler -fPIC \
    -I"${REPO_ROOT}/native_drivers/native_decode_driver" \
    -diag-suppress 177 \
    -o "${OUT_DIR}/shadow_promote_sm86.so" \
    "${REPO_ROOT}/native_drivers/shadow_promote/shadow_promote_sm86.cu"
echo "[build_linux] Built ${OUT_DIR}/shadow_promote_sm86.so"

# 4. Run CPU-only C++ unit tests
TMP_BIN="$(mktemp -d)"
trap 'rm -rf "${TMP_BIN}"' EXIT

"${CXX}" -std=c++17 -O2 -I"${REPO_ROOT}/native_drivers/dual_lane_relay" \
    "${REPO_ROOT}/native_drivers/dual_lane_relay/dual_lane_cpu_test.cpp" \
    -o "${TMP_BIN}/dual_lane_cpu_test"
"${TMP_BIN}/dual_lane_cpu_test"

"${CXX}" -std=c++17 -O2 -I"${REPO_ROOT}/native_drivers/native_decode_driver" \
    "${REPO_ROOT}/native_drivers/native_decode_driver/cpu_test.cpp" \
    -o "${TMP_BIN}/native_decode_cpu_test"
"${TMP_BIN}/native_decode_cpu_test"

echo "[build_linux] All native drivers compiled and CPU self-tests passed."

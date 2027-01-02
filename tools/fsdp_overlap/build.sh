#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
core=${NVBIT_CORE:?set NVBIT_CORE to NVBit 1.8.2 core}
flags=(-std=c++17 "-arch=${1:?sm_90 or sm_100}" -O3 -D_FORCE_INLINES -I"$core" -Xcompiler -fPIC)
nvcc "${flags[@]}" -c -Xptxas -astoolspatch --keep-device-functions "$here/inject.cu" -o inject.o
nvcc "${flags[@]}" -dc -Xptxas -cloning=no "$here/tool.cu" -o tool.o
nvcc "${flags[@]}" -dc "$here/probe.cu" -o probe.o
nvcc "-arch=$1" -shared -Xcompiler -fPIC tool.o inject.o probe.o -L"$core" -lnvbit \
    -L"$CUDA_HOME/lib64/stubs" -lcuda -lcudart_static -lpthread -ldl -lrt -o fsdp_overlap.so

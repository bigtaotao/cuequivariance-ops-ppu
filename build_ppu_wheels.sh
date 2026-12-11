#!/usr/bin/env bash
# Reproducible build script for PPU-ZW810E (SDK 2.2.1, CUDA Wrapper 13.0, PyTorch 2.11, Python 3.12)
# wheels: cuequivariance-ops-cu13 and cuequivariance-ops-torch-cu13 (0.14.0+ppu2.2.1).
#
# Run inside a PPU SDK 2.2.1 container (e.g. foundry-ppu-perf.sif or base-torch2-ppu-perf.sif):
#   apptainer exec cache/ppu_images/foundry-ppu-perf.sif bash output/zw810e-cueq-kit/build_ppu_wheels.sh
set -euo pipefail

KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NVCC="${NVCC:-/usr/local/PPU_SDK/CUDA_SDK/bin/nvcc}"
PPU_CUDA_LIB="${PPU_CUDA_LIB:-/usr/local/PPU_SDK/CUDA_SDK/lib64}"
PYTHON="${PYTHON:-python3}"

OBJ="$KIT/build/ppu_obj"
OUT="$KIT/build/out"
STAGE="$KIT/build/stage"
INC="-I$KIT/src/native/include -I$KIT/src/native/src"
NVCC_FLAGS="-std=c++17 -O3 -arch=sm_80 -Xcompiler -fPIC -DKC_PORT_GENERIC_BACKEND=1 -DKC_PORT_WITH_NVTX=0 -DCUEQUIVARIANCE_OPS_WITH_CUBLAS=1"

mkdir -p "$OBJ" "$OUT"

echo "[1/4] Compiling native PPU CUDA sources into libcue_ops.so..."
$NVCC $NVCC_FLAGS $INC -c "$KIT/src/ppu_native/fused_tensor_product.cu" -o "$OBJ/fused_tensor_product.o"
$NVCC $NVCC_FLAGS $INC -c "$KIT/src/ppu_native/segmented_transpose.cu" -o "$OBJ/segmented_transpose.o"
$NVCC $NVCC_FLAGS $INC -c "$KIT/src/native/src/gpu_utilities.cu" -o "$OBJ/gpu_utilities.o"
$NVCC $NVCC_FLAGS $INC -c "$KIT/src/ppu_native/indexed_linear.cu" -o "$OBJ/indexed_linear.o"
$NVCC $NVCC_FLAGS $INC -c "$KIT/src/ppu_native/uniform1d_reference.cu" -o "$OBJ/uniform1d_reference.o"

cat > "$OBJ/libcue_ops.map" <<'EOF'
all {
  global: *;
};
EOF

$NVCC -shared -arch=sm_80 \
  -Xlinker -soname=libcue_ops.so \
  -Xlinker --version-script="$OBJ/libcue_ops.map" \
  -o "$OUT/libcue_ops.so" \
  "$OBJ/fused_tensor_product.o" \
  "$OBJ/segmented_transpose.o" \
  "$OBJ/gpu_utilities.o" \
  "$OBJ/indexed_linear.o" \
  "$OBJ/uniform1d_reference.o" \
  -L"$PPU_CUDA_LIB" -lcublas -lnvrtc -lcuda -lcudart -ldl -lpthread

echo "[2/4] Compiling PyTorch pybind11 extension _ext..."
TORCH_INCLUDES="$($PYTHON -c 'import torch.utils.cpp_extension as e, sysconfig; print(" ".join(["-I" + p for p in e.include_paths()] + ["-I" + sysconfig.get_path("include")]))')"
TORCH_LIBDIR="$($PYTHON -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "lib"))')"
EXT_SUFFIX="$($PYTHON -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
ABI_FLAG="$($PYTHON -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')"

g++ -std=c++17 -O3 -shared -fPIC \
  -D_GLIBCXX_USE_CXX11_ABI="$ABI_FLAG" \
  -DCUEQUIVARIANCE_OPS_WITH_CUBLAS=1 \
  $INC -I/usr/local/PPU_SDK/CUDA_SDK/include \
  $TORCH_INCLUDES \
  "$KIT/src/ppu_native/cuequivariance_ops_torch_ext.cpp" \
  -o "$OUT/cuequivariance_ops_torch_ext${EXT_SUFFIX}" \
  -L"$OUT" -Wl,--no-as-needed -lcue_ops \
  -L"$TORCH_LIBDIR" -ltorch -ltorch_cpu -lc10 -ltorch_python \
  -Wl,-rpath,'$ORIGIN/../../cuequivariance_ops/lib:$ORIGIN/../../torch/lib'

echo "[3/4] Assembling staged package trees from python/ + freshly built binaries..."
rm -rf "$STAGE"
mkdir -p "$STAGE/ops_pkg" "$STAGE/torch_pkg"
cp -a "$KIT/python/cuequivariance_ops" "$STAGE/ops_pkg/"
cp -a "$KIT/python/cuequivariance_ops_torch" "$STAGE/torch_pkg/"
mkdir -p "$STAGE/ops_pkg/cuequivariance_ops/lib" "$STAGE/torch_pkg/cuequivariance_ops_torch/_ext"
cp "$OUT/libcue_ops.so" "$STAGE/ops_pkg/cuequivariance_ops/lib/libcue_ops.so"
cp "$OUT/cuequivariance_ops_torch_ext${EXT_SUFFIX}" "$STAGE/torch_pkg/cuequivariance_ops_torch/_ext/cuequivariance_ops_torch_ext${EXT_SUFFIX}"
cp "$KIT/src/ppu_native/_ppu_triangle_attention.py" "$STAGE/torch_pkg/cuequivariance_ops_torch/_ext/_ppu_triangle_attention.py"
cp "$KIT/src/ppu_native/_ppu_tri_attn_triton.py" "$STAGE/torch_pkg/cuequivariance_ops_torch/_ext/_ppu_tri_attn_triton.py"

echo "[4/4] Packaging PEP-427 wheels..."
$PYTHON "$KIT/tools/package_ppu_wheels.py"
echo "DONE."

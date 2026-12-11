# `cue_ops_port` — a readable, compilable reconstruction of cuEquivariance 0.14.0 ops

This directory is the **source deliverable** for porting the proprietary
`libcue_ops.so` (from `cuequivariance-ops-cu13 == 0.14.0`, `LicenseRef-NvidiaProprietary`)
to a CUDA-compatible target — here: Alibaba T-Head **ZW810E**, under the assumption that
the target ships a CUDA-C++-compatible compiler but may lack TMA / `tcgen05` / `wgmma`.

There was no C++ source: everything below is reconstructed from

* the whole-module PTX dump of the shipped `.so` (`libcue_ops.ptx.all`, slices in
  `src/native/ptx/`),
* the shipped headers (copied verbatim into `src/native/include/`, so consumers see the
  original API),
* the Python front-end of the same wheel, which is what *builds* the int arrays the
  kernels consume,
* the demangled dynamic symbol table and (for `segmented_transpose`) the host disassembly.

Every non-trivial formula in the sources carries a citation of the form
`// PTX <file> <instruction pattern>` or `// HDR <header>`; anything that could not be
read off the binary is marked `INFERRED` / `AMBIGUOUS` in place and listed in §5.

---

## 1. Quick start

```bash
cd <repo root>

# (a) compile-check every translation unit for sm_90 and sm_80, no GPU needed
bash tests/compile_check.sh                  # writes tests/compile.log

# (b) GPU-free conformance tests
g++ -std=c++17 -O2 -I src/native/include -I src/native/src \
    -I "$CUDA_HOME/include" tests/tp_cpu_conformance.cpp -o /tmp/tp_conf && /tmp/tp_conf
python3 tests/run_generator_tests.py         # uniform_1d generator, 11 problems
python3 -m pytest -q tests/test_torch_fallback.py   # (optional) needs torch, no GPU

# (c) like-for-like comparison against the shipped kernels
python3 tests/compare_ptx_structure.py \
    --ours build/compile_check/fused_tensor_product_sm90.ptx \
    --theirs src/native/ptx/fwd_fallback_mode0_f32.ptx \
    --kernel 'fused_tensor_product_fwd_fallback_kernelIfffffLNS0_15ConnectionModeTE0ELi8E'

# (d) build the drop-in shared library
cmake -S src/native -B build/native -DPORT_BACKEND=generic -DPORT_ARCH=90
cmake --build build/native -j
./build/native/cue_ops_port_link_test        # resolves all 27 exported entry points
bash tests/export_diff.sh                    # 27/27 identical mangled names
```

`CUDA_HOME` used during the reconstruction:
`/home/linuxbrew/.linuxbrew/lib/python3.15/site-packages/nvidia/cu13` (nvcc 13.5).

---

## 2. What is reconstructed (and what is not)

| original symbol family | file | status |
|---|---|---|
| `fused_tensor_product_fwd` (5 dtypes) | `src/native/src/fused_tensor_product.cu` | ✔ full |
| `fused_tensor_product_bwd` (5 dtypes) | same | ✔ full |
| `fused_tensor_product_bwd_bwd` (5 dtypes) | same | ✔ full |
| `segmented_transpose` (4 dtypes) | `src/native/src/segmented_transpose.cu` | ✔ full |
| `run_indexed_linear_B/C`, `get_indexed_linear_*` | `src/native/src/indexed_linear.cu` | ✔ full (portable GEMM seam instead of cuBLAS) |
| `run_uniform_1d_cpu` + `run/compile/execute_uniform_1d_cuda` | `src/native/src/uniform1d_reference.cu`, `src/codegen/uniform1d_codegen.py` | ✔ full (JIT emitter + CPU interpreter). `run_uniform_1d_cpu` is complete; the three CUDA entry points delegate to NVRTC and return `kErrorNvrtcUnavailable == 10` (with a message) where NVRTC is missing — never a fake success |
| `run_fmha*`, `triangle_mxfp8_einsum_cutlass`, `gpu_timing_kernels` | — | ✘ out of scope (cuDNN/cuBLAS/CUTLASS wrappers) |

Kernels instantiated by the shipped `.so` for the two families we reconstruct:

```
55 = 11 modes x 5 dtype combos   fused_tensor_product_fwd_fallback_kernel
55                               fused_tensor_product_fallback_bwd_kernel
55                               fused_tensor_product_fallback_bwd_bwd_kernel
34 = 4 dtypes x (ILP 1,2,4[,8]) x 2 segmented_transpose_kernel  + 8 fallback
```

Our build produces **exactly the same mangled kernel names** (verified by
`tests/compare_ptx_structure.py`, which compares the mangled name, the `.param` block
sizes and the loop strides against the shipped PTX).

> The shipped `.so` also contains *fast-path* (`fused_tensor_product_fwd_kernel`,
> non-fallback) variants that use shared-memory staging and vectorised loads. They were
> not reconstructed — the fallback kernels are the reference semantics, and a port should
> start from those. Their PTX is available in `src/native/ptx/fwd_fast_mode0_f32.ptx` and
> `bwd_fast_mode0_f32.ptx` if you want them later.

---

## 3. File inventory

### `src/native/include/` — the original API, unchanged
Byte-identical copies of the wheel headers (`cmp`-verified). Paths are preserved so that
`#include "equivariance/fused_tensor_product.cuh"` etc. keep working.

```
common/common.hpp            kernelcatcher::tensor_product::tp_info<MathT>, ConnectionModeT
common/cudart.hpp            set_smem_optin<> and friends
common/error.hpp             type-support assertions
equivariance/common/dtypes.hh      Datatype enum
equivariance/fused_tensor_product.cuh  the 15 exported fwd/bwd/bwd_bwd signatures
equivariance/segmented_transpose.cuh   the 4 exported signatures
equivariance/indexed_linear.hh         the argument macros + workspace sizing
equivariance/uniform1d/api.hh          KC_UNIFORM_1D_*_ARGUMENTS
equivariance/uniform1d/batch_dimension.hh  the BatchDimension index algebra
```

### `src/native/src/`

| file | contents |
|---|---|
| `tp_params.h` | the three kernel parameter structs, **every field annotated with its byte offset, its PTX evidence and its meaning**, plus `static_assert`s that lock the layout to the `.param` sizes found in the binary (32 / 64 / 96 bytes) |
| `tp_mode_table.h` | what each `ConnectionModeT` means (per-operand subscript strings) + the subscript/index algebra. Header-only and host-compilable, so the conformance test can reuse it |
| `fused_tensor_product.cu` | the three fallback kernels for all 11 modes, generic over dtype/accumulator, plus the host launchers and the 15 explicit instantiations |
| `segmented_transpose.cu` | both kernels + host dispatch + 34 instantiations |
| `indexed_linear.cu` | `run_indexed_linear_B/C` on top of a portable `kc_gemm` seam, workspace sizing |
| `uniform1d_reference.cu` | `run_uniform_1d_cpu` (CPU interpreter) and the CUDA entry points (NVRTC-backed when available) |

### `src/codegen/uniform1d_codegen.py`
The JIT generator: `Problem` (1:1 with `KC_UNIFORM_1D_PROBLEM_ARGUMENTS`) →
`build_plan()` (pure-Python semantic plan) → `emit_cuda()` (CUDA C++ source). The emitter
is backend-templated (`CudaEmitter` / `Zw810eEmitter`) so a ZW810E-specific emitter can be
dropped in without touching the semantics.

### `src/native/CMakeLists.txt`
Builds `libcue_ops_port.so`. See §6.

### `src/native/ptx/`
The extracted PTX slices the reconstruction cites. Keep them: they are the only
ground truth, and `tests/compare_ptx_structure.py` diffs against them.
`src/native/tools/ptxslice.py` is the slicer that produced them (it indexes the 138 MB
module dump once, then extracts any kernel by name regex).

### `tests/`

| file | what it proves |
|---|---|
| `compile_check.sh` → `compile.log` | every `.cu` compiles to PTX for sm_90 **and** sm_80; the log records time, PTX size and kernel count per target |
| `tp_cpu_conformance.cpp` | GPU-free: for **all 11 modes**, the shipped contraction reproduces an independently hand-written formula; `tp_sub_offset`/`tp_sub_decompose` are inverses; and for `kUVW` the bwd (2a–2c) and bwd_bwd (3b,3d) identities match central finite differences |
| `compare_ptx_structure.py` | side-by-side structural diff against the shipped PTX (param sizes, mangled name, loop strides, accumulate pattern) |
| `run_generator_tests.py` | 11 `uniform_1d` problems: generator plan vs brute force, determinism, second-backend determinism, emitted-source `nvcc` compile, cross-check against the C++ interpreter, and **host execution** of the generated kernels (stubbed `blockIdx`/`threadIdx`) |
| `compile_emitted_uniform1d.log` | all 11 generated kernels compile to PTX for sm_90 (my own independent run, separate from the generator test) |
| `export_diff.sh` | the `.so` exports the same 27 public mangled names as `libcue_ops.so` |
| `link_test.cpp` | takes the address of all 27 entry points with the exact template arguments (compile/link-level ABI check) |
| `test_torch_fallback.py` | exercises `src/torch_fallback/zw810e_ops.py` (a companion pure-PyTorch fallback in this repo, **not** part of this deliverable) — 308 checks, incl. a per-`ConnectionModeT` fwd/bwd/gradcheck matrix and the upstream `cuequivariance` python oracle. Useful as an independent oracle for the port |
| `notes_segmented_transpose.md`, `notes_uniform1d.md` | per-fact verified/inferred tables with citations |

---

## 4. The math, in one page

`tp_info<MathT>` is a **segmented tensor product**: a path list grouped by target segment
(`path_csr_offsets`). Per path, `path_offsets_and_dims` holds 8 int32
(`a_off, b_off, w_off, o_off, u, v, w, -1`) and `path_cg_values` holds one Clebsch–Gordan
coefficient. One path evaluates to

```
out[f3 + <sub_o>] += cg * A[f0 + <sub_a>] * B[f1 + <sub_b>] * W[f2 + <sub_w>]        (1)
```

where `<sub_x>` is the row-major flat offset built from the index variables (u,v,w)
restricted to the letters of that operand's subscript, and the letters *not* in `sub_o`
are the contracted ones. `ConnectionModeT` is exactly a table of subscript strings:

| mode | in_a | in_b | weight | out | what it is |
|---|---|---|---|---|---|
| `kUVW` | `u` | `v` | `uvw` | `w` | full 3-operand product |
| `k1VW` | `` | `v` | `vw` | `w` | `in_a` is a scalar |
| `kU1W` | `u` | `` | `uw` | `w` | `in_b` is a scalar |
| `kUVU` | `u` | `v` | `uv` | `u` | output `u` |
| `kUVV` | `u` | `v` | `uv` | `v` | output `v` |
| `kUUW` | `u` | `u` | `uw` | `w` | both inputs `u` |
| `kUUU` | `u` | `u` | — | `u` | elementwise, 3 operands |
| `kUVUV` | `u` | `v` | — | `uv` | outer product, 3 operands |
| `k1V1V` | `` | `v` | — | `v` | scale a vector, 3 operands |
| `kU1U1` | `u` | `` | — | `u` | scale a vector, 3 operands |
| `kUUVV` | `u` | `uv` | — | `v` | matrix·vector, 3 operands |

The backward is the adjoint: the target operand takes the place of `out` and `grad_out`
joins the multiplicands; the double backward is the corresponding trilinear identity
(`3a`–`3d` in `fused_tensor_product.cu`).

`segmented_transpose` is unrelated to the above: it is an in-shared-memory permutation of
each `(size1, size2)` block of every segment, used to convert a segmented tensor between
the two layouts that the fused kernels and the Python side expect.

---

## 5. PTX-verified vs inferred

### Verified against the binary (instruction-level)

* `tp_info<MathT>` / `tp_data_sizes` field offsets and widths; `shared_x ? 0 : stride_x*blockIdx`
  slab selection; `gridDim.x == batch_size`, `blockDim.x == 256` (warp stride 8).
* the forward contract (1) for mode `kUVW`, including the rank-3 weight index
  `(k*v + j)*w + m` and the read-modify-write output.
* the *output-loop bound* per mode (`f4`/`f5`/`f6` according to the output subscript),
  and the scalar-operand modes reading their operand without a lane offset — this is what
  pins the subscript table down for modes 0–10.
* `fused_tensor_product_fwd_params` = 32 B, `bwd_params` = 64 B, `bwd_bwd_params` = 96 B,
  and the `.param` sizes of our own build match them exactly.
* the `bwd` kernel takes 3 `tp_info`s and the three grad pointers are independently
  null-checked; the `bwd_bwd` kernel takes 4 `tp_info`s and 11 pointers.
* the mangled kernel names (template parameter list and order) are byte-identical to the
  shipped ones, e.g.
  `_ZN13kernelcatcher14tensor_product40fused_tensor_product_fwd_fallback_kernelIfffffLNS0_15ConnectionModeTE0ELi8EEEvNS0_31fused_tensor_product_fwd_paramsIT_T0_T1_T2_EENS0_7tp_infoIT3_EENS0_13tp_data_sizesE`
* `segmented_transpose`: all 34 kernel names, the host wrappers, the `extern __shared__`
  declaration, the shared-memory sizing `2*align16(stride*sizeof)`, and the
  ILP selection rule (see `notes_segmented_transpose.md`).

### Inferred (documented in place, with the alternative reading)

* **The per-term structure of the double backward** (3a–3d). The PTX proves the *shape* of
  the computation (4 `tp_info`s, 11 pointers, 6 atomics + 9 stores for mode 0 vs 3+3 in the
  bwd) but the compiler fuses each target's two/three products into one basic block, so the
  individual terms are derived from the trilinear identity rather than read off the PTX.
  They are checked numerically by `tests/tp_cpu_conformance.cpp`.
* **The subscript table for modes 1, 2, 4, 5** — confirmed structurally (loop bounds,
  pointer count, code size) and taken verbatim from the Python front-end of the same
  wheel, but not re-derived symbolically from the PTX.
* **Who zeroes the output.** The forward kernel accumulates (`fma` on a loaded value), and
  the torch front-end passes `torch.empty`, so *something* must zero it; we do it in the
  host wrapper with `cudaMemsetAsync`. The zeroing itself is not visible in the PTX (it is
  host code), so treat this as inferred-but-required.
* **`segmented_transpose` template parameter `N`** — all 34 shipped instantiations have
  `N == 4` and no instruction depends on it; the adopted reading is "`N` = int32 fields per
  `segment_info` record" (`AMBIGUOUS` comment in the source).
* **`counts` semantics for `indexed_linear`** — read as "a partition of `Z` into `C`
  contiguous groups", which is the only reading consistent with the workspace layout
  `C*(3*sizeof(void*)+sizeof(int))` (= one batched-GEMM descriptor per group) and with the
  cuBLAS-based `setup_gemm_kernel`.
* **`indexed_linear`'s cuBLAS plumbing** is replaced by a portable `kc_gemm`; the cuBLAS
  call sequence, the `compute_type` encoding and the exact `transpose_B` stride choice are
  not bit-reproduced, only the mathematical contract.
* **`uniform_1d`**: the index algebra was confirmed against the `.so`'s
  `calculateBufferOffset`, but twelve finer points (index-buffer padding, the transposed
  `tr_idx` execution mode, kernel entry-name mangling, ...) are listed with
  `CONFIRMED(.so)` / `INFERRED` tags in `tests/notes_uniform1d.md` §6. The transposed
  (CSR-indptr) execution mode is *not* implemented; only the regular path is.

### Deliberate deviations (performance only)

* The binary splits each warp into two 16-lane halves, walks the contracted index with
  stride 2 and reduces with `shfl.sync.idx` (mode 0: `shl.b32 %r3, 65537, %r51` builds the
  `{l, l+16}` member mask). We let all 32 lanes walk the output index; same arithmetic,
  one fewer reduction. Detected and reported by `tests/compare_ptx_structure.py`
  (`lane stride differs as documented (32 vs 16)`).
* The binary hard-codes one loop nest per mode; we drive a single constexpr loop nest from
  the subscript table. In release SASS this collapses to the same shape.
* The binary mixes `atom.global.add.f32` with plain read-modify-write stores; we always
  read-modify-write after zeroing on the host (correct because each target element belongs
  to exactly one CSR group, so one warp owns it).

---

## 6. Building and porting

```bash
cmake -S src/native -B build/native -DPORT_BACKEND=cuda      # default
cmake -S src/native -B build/native -DPORT_BACKEND=generic   # reference paths only
cmake --build build/native -j
```

* `-DPORT_BACKEND=cuda` uses cuBLAS for `indexed_linear` and NVRTC for `uniform_1d` when
  the toolkit provides them (auto-detected; falls back silently if not).
* `-DPORT_BACKEND=generic` sets `KC_PORT_GENERIC_BACKEND=1` and keeps every accelerated
  hop on the portable reference path. **This is the configuration a ZW810E bring-up starts
  from.** The three seams a target has to fill are:

  1. `kc_gemm` in `src/native/src/indexed_linear.cu` — one grouped GEMM per group `c`
     (row-major, explicit leading dimensions, `alpha/beta`). Point it at cuBLAS, oneDNN,
     ACL or a hand-written kernel.
  2. `emit_cuda(problem, backend=...)` in `src/codegen/uniform1d_codegen.py` — subclass
     `CudaEmitter` (see the `Zw810eEmitter` scaffold) to emit target-specific loads/FMA.
  3. `run_uniform_1d_cuda` in `src/native/src/uniform1d_reference.cu` — swap NVRTC for the
     target's JIT (or pre-compile the emitted source).

  Nothing else in the library assumes `sm_90`: no kernel uses TMA, `tcgen05`, `wgmma`,
  `cp.async`, or cluster launch. Everything is plain `ld.global` / `fma` / `st.global` plus
  `shfl.sync` in `segmented_transpose`, so a CUDA-C++-compatible compiler should accept the
  sources unchanged (`tests/compile_check.sh` already proves sm_80 and sm_90).

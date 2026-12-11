# cuEquivariance 0.14.0 — CUDA kernel inventory

Static inventory of every CUDA kernel in the NVIDIA `cuequivariance_ops_cu13` 0.14.0 binary
(`libcue_ops.so`), produced without a GPU, from the PTX and SASS in the fat binary plus the
shipped C++ headers. It is the input for porting the operators to a non-NVIDIA NPU
(Alibaba T-Head ZW810E).

*Every number below is derived from the artefacts listed in §1; nothing is estimated or
recalled from memory. Where a quantity cannot be derived it is marked `unknown`.*

Legend for the kernel tables — dtype abbreviations:
`f` = `float`, `d` = `double`, `h` = `__half`, `bf` = `__nv_bfloat16`;
the last template argument in the `fused_tensor_product_*` tables is the `MathT`
(accumulation) type. `mode` = `ConnectionModeT` (§3.2).

---

## 1. Corpus and method

| artefact | what it is | size |
|---|---|---|
| `../decomp/libcue_ops.ptx.all` | `cuobjdump -ptx` of the fat binary, concatenated | 133 MB, 2228 kernel entries |
| `../decomp/libcue_ops.sm90.sass` | `cuobjdump -sass -arch sm_90` | 212 MB, 590 functions |
| `decomp/sass/libcue_ops.sm100.sass.xz` | `cuobjdump -sass -arch sm_100` (generated here) | 288 MB → 6.4 MB xz, 639 functions |
| `decomp/res_usage.all.txt` | `cuobjdump -res-usage` (all archs) | 6313 function records |
| `decomp/ptx/` | one `.ptx` file per kernel entry + `index.json` | 2228 files |
| `decomp/inventory/` | `kernels.csv`, `kernels.json`, `families.json`, `sass.json`, `sass.tsv` | see §10 |

Tools (see §10 for the exact commands): `tools/split_ptx.py`, `tools/sass_report.py`,
`tools/kernel_inventory.py`.

Method, and its limits:

* **PTX** gives the algorithm (control flow, address arithmetic, exact template arguments),
  the parameter list and its byte size, declared virtual registers, `.maxntid`, and whether
  the kernel touches dynamic (`extern`) shared memory.
* **SASS** (sm_90 and sm_100) gives the real instruction mix and feature use: MMA flavours,
  `tcgen05`, TMA, `cp.async`, `ldmatrix`, atomics/`red.global`, packed `F32x2`, f16/bf16
  conversions.
* **`cuobjdump -res-usage`** gives the authoritative per-arch register count, stack frame and
  *static* shared-memory size.
* No GPU was available, so nothing here is a measured runtime property. Instruction counts
  are **static** counts: the inner product loops are rolled (`.pragma "nounroll"` +
  backward branch), so a small static count can still mean a long-running loop.
* Dynamic shared memory (`extern .shared`) is a **launch-time** parameter; the binary does
  not record it. `res-usage` reports `SHARED:1024` for exactly those kernels and `SHARED:0`
  for the rest, i.e. 1024 B is a floor/alignment reservation, not the tile size.

---

## 2. Architecture coverage

| PTX arch | kernel entries | distinct symbols | notes |
|---|---|---|---|
| `sm_100` | 590 | 589 | baseline set; one duplicate (`cub::detail::EmptyKernel`) |
| `sm_120` | 590 | 589 | same 589 symbols |
| `sm_121a` | 590 | 589 | same 589 symbols |
| `sm_120f` | 294 | 294 | arch-conditional subset only (never mixed with the baseline) |
| `sm_107a` | 65 | 65 | arch-conditional subset only |
| `sm_100f` | 50 | 50 | arch-conditional subset only |
| `sm_107f` | 49 | 49 | arch-conditional subset only |

`cuobjdump -res-usage` reports **590 kernels for every one of `sm_75, sm_80, sm_86, sm_89,
sm_90, sm_100, sm_103, sm_107, sm_120, sm_121a`** (555 for `sm_75`), i.e. the whole 589-kernel
baseline is compiled for all those architectures, while the 409 symbols that only occur in the
`*f`/`sm_107a` slices are compiled per-family (Blackwell `sm_100f`, `sm_107a/f`, `sm_120f`).

Consequence for the port: the baseline 589 kernels are µarch-independent CUDA C++ — across
all 589 kernels the *static* instruction count differs between the sm_90 and sm_100 builds by
a median of 4 % (p95 12 %, max 33 %), i.e. the same source compiles to a comparable code
shape on both architectures — whereas the 409 arch-conditional kernels are the ones that were
deliberately specialised per architecture.

The sm_100 SASS dump contains 639 functions: the 590 baseline plus 49 of the 50 `sm_100f`
kernels (`cuobjdump` prints `code for sm_100` for both slices, so their arch label is
`sm_100` in `sass.json`).

---

## 3. Families

### 3.1 Summary

| family | #kernels | PTX archs | regs (sm_90) | regs (sm_100) | instrs (sm_90) | instrs (sm_100) | tensor cores | atomics/RED | static smem |
|---|---|---|---|---|---|---|---|---|---|
| `fmha_cudnn` | 443 | 7 | 18–255 | 18–254 | 97–2748 | 96–3873 | yes (69) | yes (55) | 0–1024 |
| `fused_tensor_product_bwd` | 110 | 3 | 24–48 | 22–48 | 696–1823 | 721–2011 | no | yes (110) | 1024–1024 |
| `fused_tensor_product_fwd` | 110 | 3 | 20–48 | 18–40 | 322–764 | 314–763 | no | no | 1024–1024 |
| `fused_tensor_product_bwd_bwd` | 110 | 3 | 28–56 | 23–56 | 1851–4096 | 1968–4007 | no | yes (110) | 1024–1024 |
| `fused_tensor_product_fallback_bwd` | 55 | 3 | 26–56 | 24–48 | 398–1925 | 391–1904 | no | yes (55) | 1024–1024 |
| `fused_tensor_product_fallback_fwd` | 55 | 3 | 19–48 | 26–48 | 116–482 | 115–484 | no | no | 1024–1024 |
| `fused_tensor_product_fallback_bwd_bwd` | 55 | 3 | 28–56 | 27–56 | 1143–4096 | 1106–4053 | no | yes (55) | 1024–1024 |
| `segmented_transpose` | 26 | 3 | 18–21 | 19–22 | 157–196 | 174–204 | no | no | 1024–1024 |
| `index_grouping` | 11 | 3 | 12–28 | 12–30 | 20–495 | 20–511 | no | no | 0–0 |
| `cub` | 11 | 3 | 4–255 | 4–254 | 3–4096 | 3–4087 | no | no | 0–31232 |
| `segmented_transpose_fallback` | 8 | 3 | 21–22 | 24–25 | 118–118 | 119–119 | no | no | 1024–1024 |
| `misc` | 2 | 3 | 10–14 | 10–14 | 23–25 | 23–25 | no | no | 0–0 |
| `indexed_linear` | 1 | 3 | 24–24 | 30–30 | 161–161 | 141–141 | no | no | 0–0 |
| `triangle_mxfp8` | 1 | 1 | – | – | – | 1612–1612 | yes (1) | yes (1) | 1024–1024 |

`triangle_mxfp8` has no `sm_90`/`sm_100` resource row because the single CUTLASS kernel exists
only in the `sm_100f` slice; its resources are taken from the `sm_100f` section of
`res-usage` (REG 89, SHARED 1024 B, CONSTANT[0] 3968) and its instruction count from the
sm_100 SASS dump (1612).

### 3.2 The two enums that drive the tensor-product families

From `common/common.hpp` (shipped header, i.e. official API):

```cpp
enum class ConnectionModeT : uint8_t {
  kUVW = 0,   // UVW
  k1VW = 1,   // UVW with U spherical harmonic
  kU1W = 2,   // UVW with V spherical harmonic
  kUVU = 3, kUVV = 4, kUUW = 5, kUUU = 6,
  kUVUV = 7,  // FullTP, no weight
  k1V1V = 8,  // FullTP, U spherical harmonic
  kU1U1 = 9,  // FullTP, V spherical harmonic
  kUUVV = 10, // Linear
};
```

All 11 values occur in the binary. They are **compile-time** template parameters (see the
kernel names), i.e. the library ships one kernel per (dtype set × mode × variant) and the
dispatcher picks by `switch`.

`tp_info<MathT>` (same header) is the only real "problem description" struct:

```cpp
template <typename MathT> struct __attribute__((aligned(16))) tp_info {
  const int32_t* __restrict__ path_csr_offsets;      // CSR offsets, one per "target" segment
  const int32_t* __restrict__ path_offsets_and_dims; // per path: offsets+dims of a,b,w,o
  const MathT*   __restrict__ path_cg_values;        // one Clebsch-Gordan coefficient per path
  int32_t num_target_segments;
  int32_t num_paths;
};
```

and `tp_data_sizes` carries `batch_size`, `shared_a/shared_b/shared_w` (bools), and
`stride_a/stride_b/stride_w/stride_o` (`int32_t`). Those strides explain why almost every
kernel family comes in pairs: the boolean `shared_*` flags are template parameters in the fast
path (110 = 55 × 2) and are runtime `selp` in the fallback (55).

### 3.3 Family membership rule

Classification is name-based only (`tools/kernel_inventory.py: FAMILIES`), first match wins:
`cub` → `fused_tensor_product_{fallback_}{fwd,bwd,bwd_bwd}` → `segmented_transpose{,_fallback}`
→ `indexed_linear` → `index_grouping` → `uniform_1d` → `fmha_cudnn` → `triangle_mxfp8` →
`misc`.

`uniform_1d_jit` **has zero kernels in the binary** — it is NVRTC-JIT-compiled at runtime
(`libcue_ops.so` contains `CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR`, `[NVRTC_CACHE] Loaded from
file:`, `NVRTC error encountered`). Nothing to port from the binary; the JIT source is not in
the artefact set → `unknown`.

---

## 4. Per-family detail

Kernel names are shortened: namespace stripped, dtype args abbreviated, template order
preserved. **The 40 first rows per family are shown; the complete list (998 rows, with
per-arch register counts, parameter sizes, tags and file paths) is
`decomp/inventory/kernels.csv`.**

### 4.1 `fused_tensor_product_fwd` (110 = 5 dtype sets × 11 modes × 2 `shared_b`)

| kernel | dtype args | mode | reg90 | reg100 | instr90 | instr100 | smem | archs |
|---|---|---|---|---|---|---|---|---|
| `fused_tensor_product_fwd_kernel<h,h,h,h,f,kUVW,8,F>` | h,h,h,h,f | kUVW | 24 | 23 | 476 | 495 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<h,h,h,h,f,kUVW,8,T>` | h,h,h,h,f | kUVW | 35 | 32 | 605 | 644 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<h,h,h,h,f,k1VW,8,F>` | h,h,h,h,f | k1VW | 22 | 21 | 449 | 464 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<h,h,h,h,f,k1VW,8,T>` | h,h,h,h,f | k1VW | 48 | 40 | 670 | 702 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<h,h,h,h,f,kU1W,8,F>` | h,h,h,h,f | kU1W | 21 | 22 | 433 | 449 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<h,h,h,h,f,kU1W,8,T>` | h,h,h,h,f | kU1W | 40 | 40 | 678 | 712 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<h,h,h,h,f,kUVU,8,F>` | h,h,h,h,f | kUVU | 22 | 22 | 451 | 474 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<h,h,h,h,f,kUVU,8,T>` | h,h,h,h,f | kUVU | 32 | 39 | 693 | 700 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<h,h,h,h,f,kUVV,8,F>` | h,h,h,h,f | kUVV | 22 | 22 | 440 | 456 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<h,h,h,h,f,kUVV,8,T>` | h,h,h,h,f | kUVV | 40 | 40 | 719 | 719 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<h,h,h,h,f,kUUW,8,F>` | h,h,h,h,f | kUUW | 22 | 21 | 445 | 456 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<h,h,h,h,f,kUUW,8,T>` | h,h,h,h,f | kUUW | 48 | 40 | 747 | 754 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<h,h,h,h,f,kUUU,8,F>` | h,h,h,h,f | kUUU | 21 | 22 | 383 | 412 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<h,h,h,h,f,kUUU,8,T>` | h,h,h,h,f | kUUU | 28 | 22 | 497 | 535 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<h,h,h,h,f,kUVUV,8,F>` | h,h,h,h,f | kUVUV | 32 | 32 | 464 | 482 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<h,h,h,h,f,kUVUV,8,T>` | h,h,h,h,f | kUVUV | 39 | 32 | 570 | 605 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<h,h,h,h,f,k1V1V,8,F>` | h,h,h,h,f | k1V1V | 21 | 22 | 381 | 405 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<h,h,h,h,f,k1V1V,8,T>` | h,h,h,h,f | k1V1V | 28 | 22 | 495 | 528 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<h,h,h,h,f,kU1U1,8,F>` | h,h,h,h,f | kU1U1 | 21 | 21 | 381 | 405 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<h,h,h,h,f,kU1U1,8,T>` | h,h,h,h,f | kU1U1 | 28 | 20 | 495 | 527 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<h,h,h,h,f,kUUVV,8,F>` | h,h,h,h,f | kUUVV | 32 | 40 | 587 | 600 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<h,h,h,h,f,kUUVV,8,T>` | h,h,h,h,f | kUUVV | 32 | 40 | 703 | 712 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<bf,bf,bf,bf,f,kUVW,8,F>` | bf,bf,bf,bf,f | kUVW | 24 | 23 | 482 | 501 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<bf,bf,bf,bf,f,kUVW,8,T>` | bf,bf,bf,bf,f | kUVW | 35 | 32 | 614 | 653 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<bf,bf,bf,bf,f,k1VW,8,F>` | bf,bf,bf,bf,f | k1VW | 22 | 21 | 455 | 470 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<bf,bf,bf,bf,f,k1VW,8,T>` | bf,bf,bf,bf,f | k1VW | 48 | 40 | 682 | 711 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<bf,bf,bf,bf,f,kU1W,8,F>` | bf,bf,bf,bf,f | kU1W | 21 | 22 | 439 | 455 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<bf,bf,bf,bf,f,kU1W,8,T>` | bf,bf,bf,bf,f | kU1W | 40 | 40 | 687 | 721 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<bf,bf,bf,bf,f,kUVU,8,F>` | bf,bf,bf,bf,f | kUVU | 22 | 22 | 457 | 480 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<bf,bf,bf,bf,f,kUVU,8,T>` | bf,bf,bf,bf,f | kUVU | 32 | 39 | 702 | 709 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<bf,bf,bf,bf,f,kUVV,8,F>` | bf,bf,bf,bf,f | kUVV | 22 | 22 | 446 | 462 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<bf,bf,bf,bf,f,kUVV,8,T>` | bf,bf,bf,bf,f | kUVV | 40 | 40 | 728 | 728 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<bf,bf,bf,bf,f,kUUW,8,F>` | bf,bf,bf,bf,f | kUUW | 22 | 21 | 451 | 462 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<bf,bf,bf,bf,f,kUUW,8,T>` | bf,bf,bf,bf,f | kUUW | 48 | 40 | 756 | 763 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<bf,bf,bf,bf,f,kUUU,8,F>` | bf,bf,bf,bf,f | kUUU | 21 | 22 | 389 | 418 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<bf,bf,bf,bf,f,kUUU,8,T>` | bf,bf,bf,bf,f | kUUU | 28 | 22 | 506 | 544 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<bf,bf,bf,bf,f,kUVUV,8,F>` | bf,bf,bf,bf,f | kUVUV | 32 | 32 | 470 | 488 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<bf,bf,bf,bf,f,kUVUV,8,T>` | bf,bf,bf,bf,f | kUVUV | 39 | 32 | 579 | 614 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<bf,bf,bf,bf,f,k1V1V,8,F>` | bf,bf,bf,bf,f | k1V1V | 21 | 22 | 387 | 411 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_kernel<bf,bf,bf,bf,f,k1V1V,8,T>` | bf,bf,bf,bf,f | k1V1V | 28 | 22 | 504 | 537 | 1024 | 90/100/120/121a |
| … 70 more | | | | | | | | |

Observations:

* Exactly 5 dtype sets, matching the `extern template` list in
  `equivariance/fused_tensor_product.cuh`: `(float,float,float,float,float)`,
  `(float,float,float,float,double)` (fp32 storage, fp64 accumulation),
  `(double,…,double)`, `(__half,…,float)`, `(__nv_bfloat16,…,float)`.
* The only non-type template arguments are the integer `8` and one `bool`; `8` is the staging
  vector width of §5.2, and no other value is instantiated in this build.
* `shared_b = true` costs 60–100 instructions and up to +28 registers (`kUUW`: 22 → 48 regs,
  470 → 764 instrs) — the shared-memory staging path for the second operand.
* Symmetric modes (`k1V1V`, `kU1U1`) are the cheapest (409/523 instrs), `kUUW` the most
  expensive (764).

### 4.2 `fused_tensor_product_fallback_fwd` (55 = 5 dtype sets × 11 modes)

| kernel | dtype args | mode | reg90 | reg100 | instr90 | instr100 | smem | archs |
|---|---|---|---|---|---|---|---|---|
| `fused_tensor_product_fwd_fallback_kernel<h,h,h,h,f,kUVW,8>` | h,h,h,h,f | kUVW | 31 | 40 | 268 | 267 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<h,h,h,h,f,k1VW,8>` | h,h,h,h,f | k1VW | 40 | 40 | 366 | 387 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<h,h,h,h,f,kU1W,8>` | h,h,h,h,f | kU1W | 40 | 40 | 365 | 388 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<h,h,h,h,f,kUVU,8>` | h,h,h,h,f | kUVU | 40 | 39 | 359 | 350 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<h,h,h,h,f,kUVV,8>` | h,h,h,h,f | kUVV | 48 | 39 | 378 | 412 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<h,h,h,h,f,kUUW,8>` | h,h,h,h,f | kUUW | 48 | 47 | 438 | 467 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<h,h,h,h,f,kUUU,8>` | h,h,h,h,f | kUUU | 23 | 30 | 125 | 127 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<h,h,h,h,f,kUVUV,8>` | h,h,h,h,f | kUVUV | 34 | 38 | 218 | 239 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<h,h,h,h,f,k1V1V,8>` | h,h,h,h,f | k1V1V | 19 | 26 | 116 | 117 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<h,h,h,h,f,kU1U1,8>` | h,h,h,h,f | kU1U1 | 19 | 27 | 116 | 115 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<h,h,h,h,f,kUUVV,8>` | h,h,h,h,f | kUUVV | 40 | 39 | 350 | 378 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<bf,bf,bf,bf,f,kUVW,8>` | bf,bf,bf,bf,f | kUVW | 31 | 40 | 268 | 267 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<bf,bf,bf,bf,f,k1VW,8>` | bf,bf,bf,bf,f | k1VW | 40 | 40 | 366 | 387 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<bf,bf,bf,bf,f,kU1W,8>` | bf,bf,bf,bf,f | kU1W | 40 | 40 | 365 | 388 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<bf,bf,bf,bf,f,kUVU,8>` | bf,bf,bf,bf,f | kUVU | 40 | 39 | 359 | 350 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<bf,bf,bf,bf,f,kUVV,8>` | bf,bf,bf,bf,f | kUVV | 48 | 39 | 378 | 412 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<bf,bf,bf,bf,f,kUUW,8>` | bf,bf,bf,bf,f | kUUW | 48 | 47 | 438 | 467 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<bf,bf,bf,bf,f,kUUU,8>` | bf,bf,bf,bf,f | kUUU | 23 | 30 | 125 | 127 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<bf,bf,bf,bf,f,kUVUV,8>` | bf,bf,bf,bf,f | kUVUV | 34 | 38 | 218 | 239 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<bf,bf,bf,bf,f,k1V1V,8>` | bf,bf,bf,bf,f | k1V1V | 19 | 26 | 116 | 117 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<bf,bf,bf,bf,f,kU1U1,8>` | bf,bf,bf,bf,f | kU1U1 | 19 | 27 | 116 | 115 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<bf,bf,bf,bf,f,kUUVV,8>` | bf,bf,bf,bf,f | kUUVV | 40 | 39 | 350 | 378 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<d,d,d,d,d,kUVW,8>` | d,d,d,d,d | kUVW | 35 | 40 | 282 | 284 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<d,d,d,d,d,k1VW,8>` | d,d,d,d,d | k1VW | 40 | 39 | 366 | 386 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<d,d,d,d,d,kU1W,8>` | d,d,d,d,d | kU1W | 40 | 39 | 367 | 388 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<d,d,d,d,d,kUVU,8>` | d,d,d,d,d | kUVU | 48 | 47 | 352 | 352 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<d,d,d,d,d,kUVV,8>` | d,d,d,d,d | kUVV | 48 | 40 | 385 | 408 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<d,d,d,d,d,kUUW,8>` | d,d,d,d,d | kUUW | 48 | 48 | 430 | 445 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<d,d,d,d,d,kUUU,8>` | d,d,d,d,d | kUUU | 23 | 32 | 121 | 122 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<d,d,d,d,d,kUVUV,8>` | d,d,d,d,d | kUVUV | 40 | 39 | 205 | 241 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<d,d,d,d,d,k1V1V,8>` | d,d,d,d,d | k1V1V | 21 | 30 | 116 | 121 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<d,d,d,d,d,kU1U1,8>` | d,d,d,d,d | kU1U1 | 21 | 30 | 116 | 121 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<d,d,d,d,d,kUUVV,8>` | d,d,d,d,d | kUUVV | 40 | 39 | 345 | 370 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<f,f,f,f,d,kUVW,8>` | f,f,f,f,d | kUVW | 37 | 40 | 288 | 292 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<f,f,f,f,d,k1VW,8>` | f,f,f,f,d | k1VW | 40 | 40 | 400 | 421 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<f,f,f,f,d,kU1W,8>` | f,f,f,f,d | kU1W | 40 | 40 | 399 | 422 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<f,f,f,f,d,kUVU,8>` | f,f,f,f,d | kUVU | 48 | 48 | 382 | 382 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<f,f,f,f,d,kUVV,8>` | f,f,f,f,d | kUVV | 48 | 40 | 423 | 438 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<f,f,f,f,d,kUUW,8>` | f,f,f,f,d | kUUW | 48 | 48 | 482 | 484 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fwd_fallback_kernel<f,f,f,f,d,kUUU,8>` | f,f,f,f,d | kUUU | 25 | 32 | 123 | 128 | 1024 | 90/100/120/121a |
| … 15 more | | | | | | | | |

The fallback is 1.6–2.8× smaller than the fast path (116–482 vs 322–764 instructions) and
uses **no shared memory at all** (`extern_shared = false` and `static_shared_bytes = 0` for
all 55 entries, verified in `index.json`), 19–48 registers. It still handles all 11 modes ⇒ it
is the reference algorithm; the fast path is an optimisation of it.

### 4.3 `fused_tensor_product_bwd` (110)

| kernel | dtype args | mode | reg90 | reg100 | instr90 | instr100 | smem | archs |
|---|---|---|---|---|---|---|---|---|
| `fused_tensor_product_bwd_kernel<h,h,h,h,f,kUVW,8,F>` | h,h,h,h,f | kUVW | 28 | 23 | 973 | 1061 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<h,h,h,h,f,kUVW,8,T>` | h,h,h,h,f | kUVW | 32 | 36 | 1633 | 1820 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<h,h,h,h,f,k1VW,8,F>` | h,h,h,h,f | k1VW | 25 | 23 | 913 | 1022 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<h,h,h,h,f,k1VW,8,T>` | h,h,h,h,f | k1VW | 32 | 39 | 1682 | 1868 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<h,h,h,h,f,kU1W,8,F>` | h,h,h,h,f | kU1W | 24 | 24 | 921 | 1021 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<h,h,h,h,f,kU1W,8,T>` | h,h,h,h,f | kU1W | 40 | 39 | 1671 | 1886 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<h,h,h,h,f,kUVU,8,F>` | h,h,h,h,f | kUVU | 26 | 24 | 890 | 1003 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<h,h,h,h,f,kUVU,8,T>` | h,h,h,h,f | kUVU | 40 | 40 | 1792 | 1990 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<h,h,h,h,f,kUVV,8,F>` | h,h,h,h,f | kUVV | 27 | 24 | 902 | 1001 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<h,h,h,h,f,kUVV,8,T>` | h,h,h,h,f | kUVV | 40 | 40 | 1802 | 1987 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<h,h,h,h,f,kUUW,8,F>` | h,h,h,h,f | kUUW | 24 | 24 | 933 | 1029 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<h,h,h,h,f,kUUW,8,T>` | h,h,h,h,f | kUUW | 39 | 39 | 1728 | 1893 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<h,h,h,h,f,kUUU,8,F>` | h,h,h,h,f | kUUU | 26 | 22 | 803 | 927 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<h,h,h,h,f,kUUU,8,T>` | h,h,h,h,f | kUUU | 27 | 24 | 1298 | 1494 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<h,h,h,h,f,kUVUV,8,F>` | h,h,h,h,f | kUVUV | 40 | 32 | 1142 | 1265 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<h,h,h,h,f,kUVUV,8,T>` | h,h,h,h,f | kUVUV | 40 | 40 | 1616 | 1822 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<h,h,h,h,f,k1V1V,8,F>` | h,h,h,h,f | k1V1V | 31 | 24 | 864 | 979 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<h,h,h,h,f,k1V1V,8,T>` | h,h,h,h,f | k1V1V | 27 | 27 | 1352 | 1554 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<h,h,h,h,f,kU1U1,8,F>` | h,h,h,h,f | kU1U1 | 27 | 22 | 856 | 978 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<h,h,h,h,f,kU1U1,8,T>` | h,h,h,h,f | kU1U1 | 27 | 24 | 1352 | 1544 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<h,h,h,h,f,kUUVV,8,F>` | h,h,h,h,f | kUUVV | 32 | 32 | 1048 | 1159 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<h,h,h,h,f,kUUVV,8,T>` | h,h,h,h,f | kUUVV | 39 | 38 | 1521 | 1723 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<bf,bf,bf,bf,f,kUVW,8,F>` | bf,bf,bf,bf,f | kUVW | 28 | 23 | 985 | 1073 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<bf,bf,bf,bf,f,kUVW,8,T>` | bf,bf,bf,bf,f | kUVW | 32 | 36 | 1654 | 1841 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<bf,bf,bf,bf,f,k1VW,8,F>` | bf,bf,bf,bf,f | k1VW | 25 | 23 | 925 | 1034 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<bf,bf,bf,bf,f,k1VW,8,T>` | bf,bf,bf,bf,f | k1VW | 32 | 39 | 1703 | 1889 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<bf,bf,bf,bf,f,kU1W,8,F>` | bf,bf,bf,bf,f | kU1W | 24 | 24 | 933 | 1033 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<bf,bf,bf,bf,f,kU1W,8,T>` | bf,bf,bf,bf,f | kU1W | 40 | 39 | 1692 | 1907 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<bf,bf,bf,bf,f,kUVU,8,F>` | bf,bf,bf,bf,f | kUVU | 26 | 24 | 902 | 1015 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<bf,bf,bf,bf,f,kUVU,8,T>` | bf,bf,bf,bf,f | kUVU | 40 | 40 | 1814 | 2011 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<bf,bf,bf,bf,f,kUVV,8,F>` | bf,bf,bf,bf,f | kUVV | 27 | 24 | 914 | 1013 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<bf,bf,bf,bf,f,kUVV,8,T>` | bf,bf,bf,bf,f | kUVV | 40 | 40 | 1823 | 2009 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<bf,bf,bf,bf,f,kUUW,8,F>` | bf,bf,bf,bf,f | kUUW | 24 | 24 | 945 | 1041 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<bf,bf,bf,bf,f,kUUW,8,T>` | bf,bf,bf,bf,f | kUUW | 39 | 39 | 1749 | 1914 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<bf,bf,bf,bf,f,kUUU,8,F>` | bf,bf,bf,bf,f | kUUU | 26 | 22 | 815 | 939 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<bf,bf,bf,bf,f,kUUU,8,T>` | bf,bf,bf,bf,f | kUUU | 27 | 26 | 1319 | 1517 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<bf,bf,bf,bf,f,kUVUV,8,F>` | bf,bf,bf,bf,f | kUVUV | 40 | 32 | 1154 | 1277 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<bf,bf,bf,bf,f,kUVUV,8,T>` | bf,bf,bf,bf,f | kUVUV | 40 | 40 | 1637 | 1843 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<bf,bf,bf,bf,f,k1V1V,8,F>` | bf,bf,bf,bf,f | k1V1V | 31 | 24 | 876 | 991 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_kernel<bf,bf,bf,bf,f,k1V1V,8,T>` | bf,bf,bf,bf,f | k1V1V | 27 | 27 | 1373 | 1575 | 1024 | 90/100/120/121a |
| … 70 more | | | | | | | | |

### 4.4 `fused_tensor_product_fallback_bwd` (55)

| kernel | dtype args | mode | reg90 | reg100 | instr90 | instr100 | smem | archs |
|---|---|---|---|---|---|---|---|---|
| `fused_tensor_product_fallback_bwd_kernel<h,h,h,h,f,kUVW,8>` | h,h,h,h,f | kUVW | 40 | 37 | 1117 | 1091 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<h,h,h,h,f,k1VW,8>` | h,h,h,h,f | k1VW | 48 | 46 | 1396 | 1456 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<h,h,h,h,f,kU1W,8>` | h,h,h,h,f | kU1W | 40 | 40 | 1415 | 1447 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<h,h,h,h,f,kUVU,8>` | h,h,h,h,f | kUVU | 48 | 48 | 1551 | 1600 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<h,h,h,h,f,kUVV,8>` | h,h,h,h,f | kUVV | 56 | 48 | 1535 | 1594 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<h,h,h,h,f,kUUW,8>` | h,h,h,h,f | kUUW | 56 | 48 | 1335 | 1392 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<h,h,h,h,f,kUUU,8>` | h,h,h,h,f | kUUU | 30 | 26 | 443 | 438 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<h,h,h,h,f,kUVUV,8>` | h,h,h,h,f | kUVUV | 48 | 39 | 1028 | 1077 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<h,h,h,h,f,k1V1V,8>` | h,h,h,h,f | k1V1V | 26 | 29 | 542 | 536 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<h,h,h,h,f,kU1U1,8>` | h,h,h,h,f | kU1U1 | 26 | 26 | 540 | 542 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<h,h,h,h,f,kUUVV,8>` | h,h,h,h,f | kUUVV | 44 | 46 | 977 | 1012 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<bf,bf,bf,bf,f,kUVW,8>` | bf,bf,bf,bf,f | kUVW | 40 | 37 | 1117 | 1091 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<bf,bf,bf,bf,f,k1VW,8>` | bf,bf,bf,bf,f | k1VW | 48 | 46 | 1396 | 1456 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<bf,bf,bf,bf,f,kU1W,8>` | bf,bf,bf,bf,f | kU1W | 40 | 40 | 1415 | 1447 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<bf,bf,bf,bf,f,kUVU,8>` | bf,bf,bf,bf,f | kUVU | 48 | 48 | 1551 | 1600 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<bf,bf,bf,bf,f,kUVV,8>` | bf,bf,bf,bf,f | kUVV | 56 | 48 | 1535 | 1594 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<bf,bf,bf,bf,f,kUUW,8>` | bf,bf,bf,bf,f | kUUW | 56 | 48 | 1335 | 1392 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<bf,bf,bf,bf,f,kUUU,8>` | bf,bf,bf,bf,f | kUUU | 30 | 26 | 443 | 438 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<bf,bf,bf,bf,f,kUVUV,8>` | bf,bf,bf,bf,f | kUVUV | 48 | 39 | 1028 | 1077 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<bf,bf,bf,bf,f,k1V1V,8>` | bf,bf,bf,bf,f | k1V1V | 26 | 29 | 542 | 536 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<bf,bf,bf,bf,f,kU1U1,8>` | bf,bf,bf,bf,f | kU1U1 | 26 | 26 | 540 | 542 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<bf,bf,bf,bf,f,kUUVV,8>` | bf,bf,bf,bf,f | kUUVV | 44 | 46 | 977 | 1012 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<d,d,d,d,d,kUVW,8>` | d,d,d,d,d | kUVW | 46 | 39 | 1299 | 1269 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<d,d,d,d,d,k1VW,8>` | d,d,d,d,d | k1VW | 48 | 47 | 1391 | 1426 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<d,d,d,d,d,kU1W,8>` | d,d,d,d,d | kU1W | 48 | 40 | 1413 | 1456 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<d,d,d,d,d,kUVU,8>` | d,d,d,d,d | kUVU | 48 | 48 | 1703 | 1733 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<d,d,d,d,d,kUVV,8>` | d,d,d,d,d | kUVV | 48 | 48 | 1733 | 1761 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<d,d,d,d,d,kUUW,8>` | d,d,d,d,d | kUUW | 56 | 48 | 1519 | 1498 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<d,d,d,d,d,kUUU,8>` | d,d,d,d,d | kUUU | 30 | 26 | 401 | 405 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<d,d,d,d,d,kUVUV,8>` | d,d,d,d,d | kUVUV | 48 | 40 | 1244 | 1280 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<d,d,d,d,d,k1V1V,8>` | d,d,d,d,d | k1V1V | 32 | 28 | 562 | 578 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<d,d,d,d,d,kU1U1,8>` | d,d,d,d,d | kU1U1 | 32 | 28 | 562 | 567 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<d,d,d,d,d,kUUVV,8>` | d,d,d,d,d | kUUVV | 48 | 40 | 933 | 971 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<f,f,f,f,d,kUVW,8>` | f,f,f,f,d | kUVW | 46 | 40 | 1337 | 1299 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<f,f,f,f,d,k1VW,8>` | f,f,f,f,d | k1VW | 48 | 40 | 1498 | 1566 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<f,f,f,f,d,kU1W,8>` | f,f,f,f,d | kU1W | 47 | 40 | 1527 | 1605 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<f,f,f,f,d,kUVU,8>` | f,f,f,f,d | kUVU | 48 | 48 | 1883 | 1904 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<f,f,f,f,d,kUVV,8>` | f,f,f,f,d | kUVV | 56 | 48 | 1925 | 1904 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<f,f,f,f,d,kUUW,8>` | f,f,f,f,d | kUUW | 56 | 48 | 1624 | 1599 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_kernel<f,f,f,f,d,kUUU,8>` | f,f,f,f,d | kUUU | 30 | 28 | 417 | 418 | 1024 | 90/100/120/121a |
| … 15 more | | | | | | | | |

### 4.5 `fused_tensor_product_bwd_bwd` (110)

| kernel | dtype args | mode | reg90 | reg100 | instr90 | instr100 | smem | archs |
|---|---|---|---|---|---|---|---|---|
| `fused_tensor_product_bwd_bwd_kernel<h,h,h,h,f,kUVW,8,F>` | h,h,h,h,f | kUVW | 30 | 26 | 2719 | 2937 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<h,h,h,h,f,kUVW,8,T>` | h,h,h,h,f | kUVW | 37 | 40 | 4096 | 3981 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<h,h,h,h,f,k1VW,8,F>` | h,h,h,h,f | k1VW | 29 | 23 | 2526 | 2740 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<h,h,h,h,f,k1VW,8,T>` | h,h,h,h,f | k1VW | 40 | 40 | 4096 | 3990 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<h,h,h,h,f,kU1W,8,F>` | h,h,h,h,f | kU1W | 29 | 24 | 2524 | 2735 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<h,h,h,h,f,kU1W,8,T>` | h,h,h,h,f | kU1W | 40 | 40 | 4096 | 3992 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<h,h,h,h,f,kUVU,8,F>` | h,h,h,h,f | kUVU | 29 | 24 | 2509 | 2739 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<h,h,h,h,f,kUVU,8,T>` | h,h,h,h,f | kUVU | 40 | 48 | 4096 | 3992 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<h,h,h,h,f,kUVV,8,F>` | h,h,h,h,f | kUVV | 29 | 23 | 2515 | 2723 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<h,h,h,h,f,kUVV,8,T>` | h,h,h,h,f | kUVV | 40 | 48 | 4096 | 3994 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<h,h,h,h,f,kUUW,8,F>` | h,h,h,h,f | kUUW | 29 | 24 | 2549 | 2755 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<h,h,h,h,f,kUUW,8,T>` | h,h,h,h,f | kUUW | 48 | 48 | 4096 | 3997 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<h,h,h,h,f,kUUU,8,F>` | h,h,h,h,f | kUUU | 29 | 24 | 2196 | 2480 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<h,h,h,h,f,kUUU,8,T>` | h,h,h,h,f | kUUU | 32 | 31 | 3657 | 3969 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<h,h,h,h,f,kUVUV,8,F>` | h,h,h,h,f | kUVUV | 48 | 39 | 3108 | 3380 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<h,h,h,h,f,kUVUV,8,T>` | h,h,h,h,f | kUVUV | 48 | 40 | 4096 | 3983 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<h,h,h,h,f,k1V1V,8,F>` | h,h,h,h,f | k1V1V | 29 | 24 | 2295 | 2561 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<h,h,h,h,f,k1V1V,8,T>` | h,h,h,h,f | k1V1V | 32 | 31 | 3751 | 3972 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<h,h,h,h,f,kU1U1,8,F>` | h,h,h,h,f | kU1U1 | 29 | 23 | 2300 | 2555 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<h,h,h,h,f,kU1U1,8,T>` | h,h,h,h,f | kU1U1 | 32 | 31 | 3751 | 3972 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<h,h,h,h,f,kUUVV,8,F>` | h,h,h,h,f | kUUVV | 32 | 40 | 3236 | 3481 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<h,h,h,h,f,kUUVV,8,T>` | h,h,h,h,f | kUUVV | 40 | 40 | 4096 | 3989 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<bf,bf,bf,bf,f,kUVW,8,F>` | bf,bf,bf,bf,f | kUVW | 30 | 26 | 2760 | 2976 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<bf,bf,bf,bf,f,kUVW,8,T>` | bf,bf,bf,bf,f | kUVW | 37 | 40 | 4096 | 3984 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<bf,bf,bf,bf,f,k1VW,8,F>` | bf,bf,bf,bf,f | k1VW | 29 | 23 | 2563 | 2779 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<bf,bf,bf,bf,f,k1VW,8,T>` | bf,bf,bf,bf,f | k1VW | 40 | 40 | 4096 | 3991 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<bf,bf,bf,bf,f,kU1W,8,F>` | bf,bf,bf,bf,f | kU1W | 29 | 24 | 2563 | 2774 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<bf,bf,bf,bf,f,kU1W,8,T>` | bf,bf,bf,bf,f | kU1W | 40 | 40 | 4096 | 3994 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<bf,bf,bf,bf,f,kUVU,8,F>` | bf,bf,bf,bf,f | kUVU | 29 | 24 | 2548 | 2778 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<bf,bf,bf,bf,f,kUVU,8,T>` | bf,bf,bf,bf,f | kUVU | 40 | 48 | 4096 | 3994 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<bf,bf,bf,bf,f,kUVV,8,F>` | bf,bf,bf,bf,f | kUVV | 29 | 23 | 2554 | 2762 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<bf,bf,bf,bf,f,kUVV,8,T>` | bf,bf,bf,bf,f | kUVV | 40 | 48 | 4096 | 3995 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<bf,bf,bf,bf,f,kUUW,8,F>` | bf,bf,bf,bf,f | kUUW | 29 | 24 | 2582 | 2794 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<bf,bf,bf,bf,f,kUUW,8,T>` | bf,bf,bf,bf,f | kUUW | 48 | 48 | 4096 | 3998 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<bf,bf,bf,bf,f,kUUU,8,F>` | bf,bf,bf,bf,f | kUUU | 29 | 24 | 2239 | 2519 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<bf,bf,bf,bf,f,kUUU,8,T>` | bf,bf,bf,bf,f | kUUU | 32 | 31 | 3735 | 3971 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<bf,bf,bf,bf,f,kUVUV,8,F>` | bf,bf,bf,bf,f | kUVUV | 48 | 39 | 3145 | 3419 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<bf,bf,bf,bf,f,kUVUV,8,T>` | bf,bf,bf,bf,f | kUVUV | 48 | 40 | 4096 | 3985 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<bf,bf,bf,bf,f,k1V1V,8,F>` | bf,bf,bf,bf,f | k1V1V | 29 | 24 | 2338 | 2600 | 1024 | 90/100/120/121a |
| `fused_tensor_product_bwd_bwd_kernel<bf,bf,bf,bf,f,k1V1V,8,T>` | bf,bf,bf,bf,f | k1V1V | 32 | 31 | 3829 | 3975 | 1024 | 90/100/120/121a |
| … 70 more | | | | | | | | |

The double-backward is the heaviest family: 1851–4096 instructions, 28–56 registers, 2 (f32)
to 4 (f64 math) gradient accumulators live at once.

### 4.6 `fused_tensor_product_fallback_bwd_bwd` (55)

| kernel | dtype args | mode | reg90 | reg100 | instr90 | instr100 | smem | archs |
|---|---|---|---|---|---|---|---|---|
| `fused_tensor_product_fallback_bwd_bwd_kernel<h,h,h,h,f,kUVW,8>` | h,h,h,h,f | kUVW | 40 | 44 | 2957 | 2891 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<h,h,h,h,f,k1VW,8>` | h,h,h,h,f | k1VW | 46 | 48 | 3868 | 3990 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<h,h,h,h,f,kU1W,8>` | h,h,h,h,f | kU1W | 45 | 48 | 3860 | 4009 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<h,h,h,h,f,kUVU,8>` | h,h,h,h,f | kUVU | 48 | 48 | 4096 | 4036 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<h,h,h,h,f,kUVV,8>` | h,h,h,h,f | kUVV | 48 | 54 | 4096 | 4041 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<h,h,h,h,f,kUUW,8>` | h,h,h,h,f | kUUW | 48 | 48 | 3945 | 4038 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<h,h,h,h,f,kUUU,8>` | h,h,h,h,f | kUUU | 32 | 30 | 1249 | 1222 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<h,h,h,h,f,kUVUV,8>` | h,h,h,h,f | kUVUV | 40 | 40 | 2713 | 2810 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<h,h,h,h,f,k1V1V,8>` | h,h,h,h,f | k1V1V | 30 | 28 | 1393 | 1390 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<h,h,h,h,f,kU1U1,8>` | h,h,h,h,f | kU1U1 | 28 | 28 | 1393 | 1386 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<h,h,h,h,f,kUUVV,8>` | h,h,h,h,f | kUUVV | 46 | 44 | 3006 | 3106 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<bf,bf,bf,bf,f,kUVW,8>` | bf,bf,bf,bf,f | kUVW | 40 | 44 | 2957 | 2891 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<bf,bf,bf,bf,f,k1VW,8>` | bf,bf,bf,bf,f | k1VW | 46 | 48 | 3868 | 3990 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<bf,bf,bf,bf,f,kU1W,8>` | bf,bf,bf,bf,f | kU1W | 45 | 48 | 3860 | 4009 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<bf,bf,bf,bf,f,kUVU,8>` | bf,bf,bf,bf,f | kUVU | 48 | 48 | 4096 | 4036 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<bf,bf,bf,bf,f,kUVV,8>` | bf,bf,bf,bf,f | kUVV | 48 | 54 | 4096 | 4041 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<bf,bf,bf,bf,f,kUUW,8>` | bf,bf,bf,bf,f | kUUW | 48 | 48 | 3945 | 4038 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<bf,bf,bf,bf,f,kUUU,8>` | bf,bf,bf,bf,f | kUUU | 32 | 30 | 1249 | 1222 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<bf,bf,bf,bf,f,kUVUV,8>` | bf,bf,bf,bf,f | kUVUV | 40 | 40 | 2713 | 2810 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<bf,bf,bf,bf,f,k1V1V,8>` | bf,bf,bf,bf,f | k1V1V | 30 | 28 | 1393 | 1390 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<bf,bf,bf,bf,f,kU1U1,8>` | bf,bf,bf,bf,f | kU1U1 | 28 | 28 | 1393 | 1386 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<bf,bf,bf,bf,f,kUUVV,8>` | bf,bf,bf,bf,f | kUUVV | 46 | 44 | 3006 | 3106 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<d,d,d,d,d,kUVW,8>` | d,d,d,d,d | kUVW | 40 | 43 | 3431 | 3390 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<d,d,d,d,d,k1VW,8>` | d,d,d,d,d | k1VW | 48 | 48 | 3886 | 4023 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<d,d,d,d,d,kU1W,8>` | d,d,d,d,d | kU1W | 48 | 48 | 3894 | 4029 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<d,d,d,d,d,kUVU,8>` | d,d,d,d,d | kUVU | 48 | 48 | 4096 | 4038 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<d,d,d,d,d,kUVV,8>` | d,d,d,d,d | kUVV | 56 | 56 | 4096 | 4042 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<d,d,d,d,d,kUUW,8>` | d,d,d,d,d | kUUW | 48 | 56 | 4096 | 4042 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<d,d,d,d,d,kUUU,8>` | d,d,d,d,d | kUUU | 32 | 32 | 1173 | 1122 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<d,d,d,d,d,kUVUV,8>` | d,d,d,d,d | kUVUV | 48 | 40 | 3072 | 3187 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<d,d,d,d,d,k1V1V,8>` | d,d,d,d,d | k1V1V | 32 | 30 | 1470 | 1472 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<d,d,d,d,d,kU1U1,8>` | d,d,d,d,d | kU1U1 | 32 | 30 | 1469 | 1467 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<d,d,d,d,d,kUUVV,8>` | d,d,d,d,d | kUUVV | 48 | 48 | 2937 | 3045 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<f,f,f,f,d,kUVW,8>` | f,f,f,f,d | kUVW | 40 | 44 | 3534 | 3535 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<f,f,f,f,d,k1VW,8>` | f,f,f,f,d | k1VW | 48 | 48 | 4096 | 4038 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<f,f,f,f,d,kU1W,8>` | f,f,f,f,d | kU1W | 48 | 48 | 4096 | 4039 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<f,f,f,f,d,kUVU,8>` | f,f,f,f,d | kUVU | 48 | 48 | 4096 | 4051 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<f,f,f,f,d,kUVV,8>` | f,f,f,f,d | kUVV | 56 | 48 | 4096 | 4053 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<f,f,f,f,d,kUUW,8>` | f,f,f,f,d | kUUW | 48 | 56 | 4096 | 4050 | 1024 | 90/100/120/121a |
| `fused_tensor_product_fallback_bwd_bwd_kernel<f,f,f,f,d,kUUU,8>` | f,f,f,f,d | kUUU | 32 | 32 | 1217 | 1168 | 1024 | 90/100/120/121a |
| … 15 more | | | | | | | | |

### 4.7 `segmented_transpose` (26) + `segmented_transpose_fallback` (8)

| kernel | dtype args | mode | reg90 | reg100 | instr90 | instr100 | smem | archs |
|---|---|---|---|---|---|---|---|---|
| `segmented_transpose_kernel<h,4,1,F>` | h | – | 19 | 21 | 187 | 174 | 1024 | 90/100/120/121a |
| `segmented_transpose_kernel<h,4,2,F>` | h | – | 20 | 22 | 157 | 178 | 1024 | 90/100/120/121a |
| `segmented_transpose_kernel<h,4,4,F>` | h | – | 20 | 22 | 157 | 178 | 1024 | 90/100/120/121a |
| `segmented_transpose_kernel<h,4,8,F>` | h | – | 20 | 22 | 157 | 178 | 1024 | 90/100/120/121a |
| `segmented_transpose_kernel<h,4,1,T>` | h | – | 18 | 21 | 187 | 174 | 1024 | 90/100/120/121a |
| `segmented_transpose_kernel<h,4,2,T>` | h | – | 20 | 22 | 157 | 178 | 1024 | 90/100/120/121a |
| `segmented_transpose_kernel<h,4,4,T>` | h | – | 20 | 22 | 157 | 178 | 1024 | 90/100/120/121a |
| `segmented_transpose_kernel<h,4,8,T>` | h | – | 20 | 22 | 157 | 178 | 1024 | 90/100/120/121a |
| `segmented_transpose_kernel<bf,4,1,F>` | bf | – | 19 | 21 | 187 | 174 | 1024 | 90/100/120/121a |
| `segmented_transpose_kernel<bf,4,2,F>` | bf | – | 20 | 22 | 157 | 178 | 1024 | 90/100/120/121a |
| `segmented_transpose_kernel<bf,4,4,F>` | bf | – | 20 | 22 | 157 | 178 | 1024 | 90/100/120/121a |
| `segmented_transpose_kernel<bf,4,8,F>` | bf | – | 20 | 22 | 157 | 178 | 1024 | 90/100/120/121a |
| `segmented_transpose_kernel<bf,4,1,T>` | bf | – | 18 | 21 | 187 | 174 | 1024 | 90/100/120/121a |
| `segmented_transpose_kernel<bf,4,2,T>` | bf | – | 20 | 22 | 157 | 178 | 1024 | 90/100/120/121a |
| `segmented_transpose_kernel<bf,4,4,T>` | bf | – | 20 | 22 | 157 | 178 | 1024 | 90/100/120/121a |
| `segmented_transpose_kernel<bf,4,8,T>` | bf | – | 20 | 22 | 157 | 178 | 1024 | 90/100/120/121a |
| `segmented_transpose_kernel<d,4,1,F>` | d | – | 19 | 19 | 196 | 204 | 1024 | 90/100/120/121a |
| `segmented_transpose_kernel<d,4,2,F>` | d | – | 21 | 20 | 157 | 178 | 1024 | 90/100/120/121a |
| `segmented_transpose_kernel<d,4,1,T>` | d | – | 19 | 20 | 196 | 204 | 1024 | 90/100/120/121a |
| `segmented_transpose_kernel<d,4,2,T>` | d | – | 20 | 22 | 157 | 178 | 1024 | 90/100/120/121a |
| `segmented_transpose_kernel<f,4,1,F>` | f | – | 19 | 19 | 186 | 174 | 1024 | 90/100/120/121a |
| `segmented_transpose_kernel<f,4,2,F>` | f | – | 20 | 20 | 157 | 178 | 1024 | 90/100/120/121a |
| `segmented_transpose_kernel<f,4,4,F>` | f | – | 20 | 20 | 157 | 178 | 1024 | 90/100/120/121a |
| `segmented_transpose_kernel<f,4,1,T>` | f | – | 18 | 19 | 186 | 174 | 1024 | 90/100/120/121a |
| `segmented_transpose_kernel<f,4,2,T>` | f | – | 20 | 22 | 157 | 178 | 1024 | 90/100/120/121a |
| `segmented_transpose_kernel<f,4,4,T>` | f | – | 20 | 22 | 157 | 178 | 1024 | 90/100/120/121a |

| kernel | dtype args | mode | reg90 | reg100 | instr90 | instr100 | smem | archs |
|---|---|---|---|---|---|---|---|---|
| `segmented_transpose_fallback_kernel<h,4,F>` | h | – | 21 | 25 | 118 | 119 | 1024 | 90/100/120/121a |
| `segmented_transpose_fallback_kernel<h,4,T>` | h | – | 22 | 24 | 118 | 119 | 1024 | 90/100/120/121a |
| `segmented_transpose_fallback_kernel<bf,4,F>` | bf | – | 21 | 25 | 118 | 119 | 1024 | 90/100/120/121a |
| `segmented_transpose_fallback_kernel<bf,4,T>` | bf | – | 22 | 24 | 118 | 119 | 1024 | 90/100/120/121a |
| `segmented_transpose_fallback_kernel<d,4,F>` | d | – | 22 | 25 | 118 | 119 | 1024 | 90/100/120/121a |
| `segmented_transpose_fallback_kernel<d,4,T>` | d | – | 22 | 24 | 118 | 119 | 1024 | 90/100/120/121a |
| `segmented_transpose_fallback_kernel<f,4,F>` | f | – | 21 | 25 | 118 | 119 | 1024 | 90/100/120/121a |
| `segmented_transpose_fallback_kernel<f,4,T>` | f | – | 22 | 24 | 118 | 119 | 1024 | 90/100/120/121a |

Coverage is exactly `4 dtypes × {false,true} × stride ∈ {1,2,4,8}` for the fast path, but the
fast path only exists for `float` (strides 1,2,4), `__half`/`__nv_bfloat16` (1,2,4,8) and
`double` (1,2) — i.e. 13 instantiations × 2 contiguity flags = 26. The fallback covers all
4 dtypes × 2 contiguity flags = 8. All are 157–204 instructive, 18–25 registers, one 128-thread
block dimension (hard-coded stride 128, §5.3).

### 4.8 `fmha_cudnn` (443)

| kernel | dtype args | mode | reg90 | reg100 | instr90 | instr100 | smem | archs |
|---|---|---|---|---|---|---|---|---|
| `compute_dot_do_o` | – | – | 22 | 18 | 122 | 116 | 1024 | 90/100/120/121a |
| `cudnn_fmha::` | – | – |  | 30 |  | 255 | 1024 | 100/100f/107f |
| `cudnn_fmha::sm107::mask_check` | – | – |  |  |  |  | 0 | 107a |
| `mask_check` | – | – |  | 26 |  | 174 | 1024 | 100/100f/107f |
| `compute_dot_do_o<false>` | – | – |  | 24 |  | 144 | 1024 | 100/100f/107f |
| `compute_dot_do_o<true>` | – | – |  | 23 |  | 144 | 1024 | 100/100f/107f |
| `convert_dBias<` | – | – |  | 18 |  | 314 | 1024 | 100/100f/107f |
| `convert_dBias<` | – | – |  | 18 |  | 314 | 1024 | 100/100f/107f |
| `convert_dq<` | – | – |  | 18 |  | 97 | 1024 | 100/100f/107f |
| `convert_dq<` | – | – |  | 18 |  | 97 | 1024 | 100/100f/107f |
| `cudnn_fmha::bwd::fp16::compute_dot_do_o<false>` | – | – | 24 | 22 | 144 | 144 | 1024 | 90/100/120/121a |
| `cudnn_fmha::bwd::fp16::compute_dot_do_o<true>` | – | – | 23 | 22 | 144 | 143 | 1024 | 90/100/120/121a |
| `cudnn_fmha::bwd::fp16::convert_dq<false>` | – | – | 18 | 18 | 97 | 96 | 1024 | 90/100/120/121a |
| `cudnn_fmha::bwd::fp16::convert_dq<true>` | – | – | 18 | 18 | 97 | 96 | 1024 | 90/100/120/121a |
| `cudnn_fmha::bwd::fp16::cudnn_sm80_bprop_fmha_fp16_64x64xD<false, 128, ` | – | – | 255 | 250 | 2572 | 2294 | 1024 | 90/100/120/121a |
| `cudnn_fmha::bwd::fp16::cudnn_sm80_bprop_fmha_fp16_64x64xD<false, 128, ` | – | – | 255 | 254 | 2748 | 2313 | 1024 | 90/100/120/121a |
| `cudnn_fmha::bwd::fp16::cudnn_sm80_bprop_fmha_fp16_64x64xD<false, 32, ` | – | – | 189 | 220 | 1948 | 1706 | 1024 | 90/100/120/121a |
| `cudnn_fmha::bwd::fp16::cudnn_sm80_bprop_fmha_fp16_64x64xD<false, 32, ` | – | – | 220 | 202 | 2111 | 1764 | 1024 | 90/100/120/121a |
| `cudnn_fmha::bwd::fp16::cudnn_sm80_bprop_fmha_fp16_64x64xD<false, 64, ` | – | – | 219 | 230 | 2126 | 1893 | 1024 | 90/100/120/121a |
| `cudnn_fmha::bwd::fp16::cudnn_sm80_bprop_fmha_fp16_64x64xD<false, 64, ` | – | – | 252 | 236 | 2290 | 1912 | 1024 | 90/100/120/121a |
| `cudnn_fmha::bwd::fp16::cudnn_sm80_bprop_fmha_fp16_64x64xD<true, 128, ` | – | – | 255 | 250 | 2572 | 2294 | 1024 | 90/100/120/121a |
| `cudnn_fmha::bwd::fp16::cudnn_sm80_bprop_fmha_fp16_64x64xD<true, 128, ` | – | – | 255 | 254 | 2748 | 2313 | 1024 | 90/100/120/121a |
| `cudnn_fmha::bwd::fp16::cudnn_sm80_bprop_fmha_fp16_64x64xD<true, 32, ` | – | – | 189 | 220 | 1948 | 1706 | 1024 | 90/100/120/121a |
| `cudnn_fmha::bwd::fp16::cudnn_sm80_bprop_fmha_fp16_64x64xD<true, 32, ` | – | – | 220 | 202 | 2111 | 1764 | 1024 | 90/100/120/121a |
| `cudnn_fmha::bwd::fp16::cudnn_sm80_bprop_fmha_fp16_64x64xD<true, 64, ` | – | – | 219 | 230 | 2126 | 1893 | 1024 | 90/100/120/121a |
| `cudnn_fmha::bwd::fp16::cudnn_sm80_bprop_fmha_fp16_64x64xD<true, 64, ` | – | – | 252 | 236 | 2290 | 1912 | 1024 | 90/100/120/121a |
| `cudnn_fmha::bwd::sm120::bprop_fmha_sm120<cudnn_fmha::bwd::sm120::BwdKernelTrai…` | – | – |  |  |  |  | 1024 | 120f |
| `cudnn_fmha::bwd::sm120::bprop_fmha_sm120<cudnn_fmha::bwd::sm120::BwdKernelTrai…` | – | – |  |  |  |  | 1024 | 120f |
| `cudnn_fmha::bwd::sm120::bprop_fmha_sm120<cudnn_fmha::bwd::sm120::BwdKernelTrai…` | – | – |  |  |  |  | 1024 | 120f |
| `cudnn_fmha::bwd::sm120::bprop_fmha_sm120<cudnn_fmha::bwd::sm120::BwdKernelTrai…` | – | – |  |  |  |  | 1024 | 120f |
| `cudnn_fmha::bwd::sm120::bprop_fmha_sm120<cudnn_fmha::bwd::sm120::BwdKernelTrai…` | – | – |  |  |  |  | 1024 | 120f |
| `cudnn_fmha::bwd::sm120::bprop_fmha_sm120<cudnn_fmha::bwd::sm120::BwdKernelTrai…` | – | – |  |  |  |  | 1024 | 120f |
| `cudnn_fmha::bwd::sm120::bprop_fmha_sm120<cudnn_fmha::bwd::sm120::BwdKernelTrai…` | – | – |  |  |  |  | 1024 | 120f |
| `cudnn_fmha::bwd::sm120::bprop_fmha_sm120<cudnn_fmha::bwd::sm120::BwdKernelTrai…` | – | – |  |  |  |  | 1024 | 120f |
| `cudnn_fmha::bwd::sm120::bprop_fmha_sm120<cudnn_fmha::bwd::sm120::BwdKernelTrai…` | – | – |  |  |  |  | 1024 | 120f |
| `cudnn_fmha::bwd::sm120::bprop_fmha_sm120<cudnn_fmha::bwd::sm120::BwdKernelTrai…` | – | – |  |  |  |  | 1024 | 120f |
| `cudnn_fmha::bwd::sm120::bprop_fmha_sm120<cudnn_fmha::bwd::sm120::BwdKernelTrai…` | – | – |  |  |  |  | 1024 | 120f |
| `cudnn_fmha::bwd::sm120::bprop_fmha_sm120<cudnn_fmha::bwd::sm120::BwdKernelTrai…` | – | – |  |  |  |  | 1024 | 120f |
| `cudnn_fmha::bwd::sm120::bprop_fmha_sm120<cudnn_fmha::bwd::sm120::BwdKernelTrai…` | – | – |  |  |  |  | 1024 | 120f |
| `cudnn_fmha::bwd::sm120::bprop_fmha_sm120<cudnn_fmha::bwd::sm120::BwdKernelTrai…` | – | – |  |  |  |  | 1024 | 120f |
| … 403 more | | | | | | | | |

This family is *vendored cuDNN SDPA code*, not cuEquivariance code: names live in namespace
`cudnn_fmha` and the sub-kernels are

| sub-kernel | count | compiled for |
|---|---|---|
| `cudnn_fmha::fwd::warp_tiled::fprop<…>` | 180 | baseline (`sm_100/120/121a`) |
| `bprop_fmha_sm120<…>` | 108 | baseline |
| `cudnn_sm107_fprop_sdpa[_single_qtile]` | 64 | `sm_107a` |
| `cudnn_sm100_fprop_sdpa_128x128xD` | 29 | `sm_100f` |
| `cudnn_sm80_bprop_fmha_fp16_64x64xD` | 14 | baseline |
| `cudnn_sm100_bprop_fmha_fp16_128x64xD` | 12 | `sm_100f` |
| `cudnn_sm80_fprop_sdpa_fp16_64x64xD` | 12 | baseline |
| `compute_dot_do_o<…>` | 11 | baseline |
| `convert_dq<qkv_type_t>`, `convert_dBias<…>`, `mask_check`, `native_sm80_fprop_fmha_{tf32,fp32}_64x32x32` | 10 | baseline |

69 of them use tensor cores (`mma_sync`, plus `ldmatrix` 28, `cp.async` 30) and 34 use `MUFU`
(softmax exp). This is the only part of the library that is deeply NVIDIA-specific; the
`sm_100f` variants additionally use `tcgen05` MMA/TMEM/TMA.

### 4.9 `indexed_linear` (1)

| kernel | dtype args | mode | reg90 | reg100 | instr90 | instr100 | smem | archs |
|---|---|---|---|---|---|---|---|---|
| `setup_gemm_kernel` | – | – | 24 | 30 | 161 | 141 | 0 | 90/100/120/121a |

One kernel only. Per the shipped header the actual GEMM is **cuBLAS**
(`indexed_linear.hh` says the functions require `CUEQUIVARIANCE_OPS_WITH_CUBLAS`, and the
signatures are documented as `ptr_A Zu / ptr_B Cuv or Cvu / ptr_C Zv`). `setup_gemm_kernel`
therefore only *builds* the batched-GEMM descriptors; see §5.6.

### 4.10 `index_grouping` (11)

| kernel | dtype args | mode | reg90 | reg100 | instr90 | instr100 | smem | archs |
|---|---|---|---|---|---|---|---|---|
| `segmentOffsetsKernel` | – | – | 12 | 12 | 20 | 20 | 0 | 90/100/120/121a |
| `scatterPermABC<i>` | i | – | 28 | 28 | 210 | 208 | 0 | 90/100/120/121a |
| `scatterIndptrAMC<i>` | i | – | 28 | 28 | 211 | 210 | 0 | 90/100/120/121a |
| `iotaWithinLaneKernel<i>` | i | – | 16 | 16 | 118 | 119 | 0 | 90/100/120/121a |
| `gatherStridedLanesKernel<i>` | i | – | 26 | 26 | 195 | 194 | 0 | 90/100/120/121a |
| `computeIndptrBatchedKernel<i>` | i | – | 27 | 26 | 495 | 502 | 0 | 90/100/120/121a |
| `scatterPermABC<l>` | l | – | 28 | 28 | 210 | 208 | 0 | 90/100/120/121a |
| `scatterIndptrAMC<l>` | l | – | 28 | 28 | 211 | 210 | 0 | 90/100/120/121a |
| `iotaWithinLaneKernel<l>` | l | – | 16 | 16 | 127 | 127 | 0 | 90/100/120/121a |
| `gatherStridedLanesKernel<l>` | l | – | 26 | 26 | 195 | 194 | 0 | 90/100/120/121a |
| `computeIndptrBatchedKernel<l>` | l | – | 28 | 30 | 491 | 511 | 0 | 90/100/120/121a |

Five templated kernels instantiated for `int` and `long` (`computeIndptrBatchedKernel`,
`gatherStridedLanesKernel`, `iotaWithinLaneKernel`, `scatterIndptrAMC`, `scatterPermABC`) plus
the non-template `segmentOffsetsKernel(int*, int*, int, int)` — 11 kernels;
20–495 instructions, no shared memory, no atomics. Pure index arithmetic used to build the
CSR-like structures consumed by the TP kernels.

### 4.11 `cub` (11)

| kernel | dtype args | mode | reg90 | reg100 | instr90 | instr100 | smem | archs |
|---|---|---|---|---|---|---|---|---|
| `EmptyKernel` | – | – | 4 | 4 | 3 | 3 | 0 | 90/100/120/121a |
| `DeviceScanInitKernel<i>` | i | – | 12 | 8 | 24 | 16 | 0 | 90/100/120/121a |
| `DeviceSegmentedRadixSortKernel<i,i,i,F>` | i,i,i | – | 255 | 254 | 4096 | 4087 | 31232 | 90/100/120/121a |
| `DeviceSegmentedRadixSortKernel<i,i,i,F>` | i,i,i | – | 255 | 254 | 4096 | 4087 | 31232 | 90/100/120/121a |
| `DeviceSegmentedRadixSortKernel<i,i,i,T>` | i,i,i | – | 96 | 80 | 2567 | 2573 | 27200 | 90/100/120/121a |
| `DeviceSegmentedRadixSortKernel<i,i,i,T>` | i,i,i | – | 96 | 80 | 2567 | 2573 | 27200 | 90/100/120/121a |
| `DeviceSegmentedRadixSortKernel<l,l,i,F>` | l,l,i | – | 168 | 155 | 4030 | 3670 | 30464 | 90/100/120/121a |
| `DeviceSegmentedRadixSortKernel<l,l,i,F>` | l,l,i | – | 168 | 155 | 4030 | 3670 | 30464 | 90/100/120/121a |
| `DeviceSegmentedRadixSortKernel<l,l,i,T>` | l,l,i | – | 79 | 80 | 2249 | 1812 | 27200 | 90/100/120/121a |
| `DeviceSegmentedRadixSortKernel<l,l,i,T>` | l,l,i | – | 79 | 80 | 2249 | 1812 | 27200 | 90/100/120/121a |
| `DeviceScanKernel<u,i,i,F>` | u,i,i | – | 72 | 107 | 1257 | 1756 | 13328 | 90/100/120/121a |

Bundled CUB 3.0.402 (`cub::_V_300402_SM_750_800_860_890_900_1000_1030_1070_1200_1210`):
8 `DeviceSegmentedRadixSortKernel` instantiations (int/long keys × begin/end, 2249–4096
instructions, 26–31 KB static shared memory), 1 `DeviceScanKernel`, 1 `DeviceScanInitKernel`
and `EmptyKernel` (3 instructions). Replaceable by any segmented sort/scan on the target.

### 4.12 `misc` (2)

| kernel | dtype args | mode | reg90 | reg100 | instr90 | instr100 | smem | archs |
|---|---|---|---|---|---|---|---|---|
| `measure_clock_rate_kernel` | – | – | 10 | 10 | 23 | 23 | 0 | 90/100/120/121a |
| `sleep_kernel` | – | – | 14 | 14 | 25 | 25 | 0 | 90/100/120/121a |

`measure_clock_rate_kernel` spins on `%globaltimer` for 10 µs and writes the `%clock64`
delta; `sleep_kernel` is a `nanosleep`-style delay. Both are diagnostics.

### 4.13 `triangle_mxfp8` (1)

A single CUTLASS SM100 device kernel
(`cutlass::device_kernel<GemmUniversal<… MainloopSm100TmaUmmaWarpSpecializedBlockScaled<8,2,2,…>,
float_e4m3_t, float_ue8m0_t …>>`), 1612 SASS instructions, 89 registers, 1024 B static shared
memory, `sm_100f` only, and the only non-cuDNN kernel in the binary that uses `tcgen05` MMA +
TMEM + TMA + an `atom` epilogue. MXFP8 block-scaled GEMM: e4m3 data with ue8m0
(power-of-two) per-block scales.

---

## 5. PTX-derived structural findings

Each excerpt is verbatim from the corresponding file in `decomp/ptx/sm_100/` (only line
numbers removed). Register names, constants and the `.pragma "nounroll"` markers are the
compiler's, so they can be trusted as evidence of *what the code does*.

### 5.1 The reference algorithm: `fused_tensor_product_fwd_fallback_kernel<float,…,kUVW,8>`

File: `decomp/ptx/sm_100/_ZN13kernelcatcher14tensor_product40fused_tensor_product_fwd_fallback_kernelIfffffLNS0_15ConnectionModeTE0ELi8EEEvNS0_31fused_tensor_product_fwd_paramsIT_T0_T1_T2_EEN__aba959e89132.ptx`
(244 lines, 3 parameters / 96 B, no shared memory, 32 registers).

One warp (32 threads) handles one "target segment"; `%ctaid.x` selects the segment and
`%tid.x >> 5` the warp. Paths of that segment come from the CSR array:

    $L__BB1_2:
    .pragma "nounroll";
    mul.wide.u32 %rd27, %r49, 4;
    add.s64 %rd25, %rd14, %rd27;

    {
    .reg .u64 %tmp;
    createpolicy.fractional.L2::evict_last.b64 %tmp;
    ld.global.L2::cache_hint.L1::evict_last.u32 %r50, [%rd25], %tmp;
    }

    add.s64 %rd26, %rd25, 4;

    {
    .reg .u64 %tmp;
    createpolicy.fractional.L2::evict_last.b64 %tmp;
    ld.global.L2::cache_hint.L1::evict_last.u32 %r18, [%rd26], %tmp;
    }

    setp.ge.s32 %p4, %r50, %r18;
    @%p4 bra $L__BB1_22;
    $L__BB1_3:
    .pragma "nounroll";
    shl.b32 %r29, %r50, 3;
    mul.wide.s32 %rd31, %r29, 4;
    add.s64 %rd28, %rd15, %rd31;

    {
    .reg .u64 %tmp;
    createpolicy.fractional.L2::evict_last.b64 %tmp;
    ld.global.L2::cache_hint.L1::evict_last.v4.u32 {%r19, %r20, %r21, %r22}, [%rd28], %tmp;
    }

    add.s64 %rd29, %rd28, 16;

    {
    .reg .u64 %tmp;
    createpolicy.fractional.L2::evict_last.b64 %tmp;
    ld.global.L2::cache_hint.L1::evict_last.v4.u32 {%r23, %r24, %r25, %r26}, [%rd29], %tmp;

`%r50` is the path index; the loop runs `path_csr_offsets[ctaid] … path_csr_offsets[ctaid+1]`.
`%rd14` is `path_offsets_and_dims`: 8 `int32` per path, read as two `v4` loads (`%r19..%r26`),
i.e. **two offsets and two dimensions per path** ("a" and "b" on the input side, "w"/"o" on
the weight/output side). `%r27` is `path_cg_values[path]`, the CG coefficient.

The dot product, the CG multiply and the accumulate step:

    .pragma "nounroll";
    ld.global.b32 %r37, [%rd66];
    cvt.s64.s32 %rd46, %r57;
    add.s64 %rd47, %rd11, %rd46;
    shl.b64 %rd48, %rd47, 2;
    add.s64 %rd49, %rd4, %rd48;
    ld.global.b32 %r38, [%rd49];
    fma.rn.f32 %r59, %r37, %r38, %r59;
    add.s32 %r58, %r58, 1;
    setp.ne.b32 %p10, %r58, 0;
    add.s64 %rd66, %rd66, 4;
    add.s32 %r57, %r57, %r25;
    @%p10 bra $L__BB1_10;
    $L__BB1_11:
    fma.rn.f32 %r60, %r9, %r59, %r60;
    add.s32 %r56, %r56, 2;
    setp.lt.s32 %p11, %r56, %r23;
    @%p11 bra $L__BB1_8;
    $L__BB1_12:
    shfl.sync.idx.b32 %r39|%p12, %r60, %r2, 31, %r3;
    add.f32 %r40, %r60, %r39;
    cvt.s64.s32 %rd50, %r51;
    add.s64 %rd51, %rd13, %rd50;
    shl.b64 %rd52, %rd51, 2;
    add.s64 %rd53, %rd7, %rd52;
    ld.global.b32 %r41, [%rd53];
    fma.rn.f32 %r42, %r40, %r27, %r41;
    st.global.b32 [%rd53], %r42;
    add.s32 %r51, %r51, 16;
    setp.lt.s32 %p13, %r51, %r25;
    @%p13 bra $L__BB1_6;

Reading this literally:

* `%r59` (inner accumulator) = `Σ_k a[..] * b[..]` — one `fma.rn.f32` per (output element,
  contraction index) pair; `%r57` is the `b` index, advanced by `%r25` (the contraction
  extent) per step, i.e. `b` is *strided*, `a` is contiguous `+4 B`.
* The loop counters are strength-reduced: `%r58` counts up from `-dim_k` to 0
  (`setp.ne %r58, 0`), so the trip count is exactly `dim_k`.
* `%r60` = `Σ_i a[..] * %r59` over `i < %r23` — that is the CG-weighted accumulation
  `out += cg * Σ_k a·b` performed as `fma(cg, dot, out)` at line 162 for the per-lane part.
* `shfl.sync.idx.b32 %r39, %r60, %r2, 31, %r3` with `%r2 = lane+16` and lane mask
  `0x10001 << lane` (built at `mov.b32 %r36, 65537; shl.b32 %r3, %r36, %r51`) is a *pairwise*
  lane reduction, not a full-warp tree: lanes 0–15 combine with lanes 16–31.
* Finally the result is **accumulated into global memory**: `ld.global.b32` → `fma.rn.f32` →
  `st.global.b32` (lines 173–175). The fallback kernel is therefore *not idempotent* — `out`
  must be pre-zeroed or already hold a partial sum.
* Every global load in this kernel carries `createpolicy.fractional.L2::evict_last` +
  `ld.global.L2::cache_hint.L1::evict_last` (§ the two `{ ... }` blocks): the kernel tells
  the L2 to evict these lines last.

The second half of the same kernel (`$L__BB1_13` … `$L__BB1_20`, entered only for `lane == 16`)
is a copy of the same loop with a different `a` index (`mul.lo.s32 %r8, %r52, %r24`), i.e. the
non-contiguous variant of the same math; the `shfl` result there is dead.

### 5.2 The fast path: `fused_tensor_product_fwd_kernel<float,…,kUVW,8,false>`

Same math, different memory strategy (516 lines, 3 parameters / 96 B, dynamic shared memory,
24 registers, 509 SASS instructions of which only **3 are FFMA**):

    $L__BB0_48:
    .pragma "nounroll";
    ld.shared.b32 %r102, [%r146];
    fma.rn.f32 %r148, %r102, 0f00000000, %r148;
    add.s32 %r147, %r147, 2;
    add.s32 %r146, %r146, 8;
    setp.lt.s32 %p46, %r147, %r87;
    @%p46 bra $L__BB0_48;
    $L__BB0_49:
    shfl.sync.idx.b32 %r103|%p47, %r148, %r17, 31, %r18;
    add.f32 %r104, %r148, %r103;
    add.s32 %r105, %r143, %r86;
    shl.b32 %r106, %r105, 2;
    add.s32 %r107, %r13, %r106;
    ld.shared.b32 %r108, [%r107];
    fma.rn.f32 %r109, %r104, %r15, %r108;
    st.shared.b32 [%r107], %r109;
    add.s32 %r143, %r143, 16;
    setp.lt.s32 %p48, %r143, %r89;

i.e. **the accumulator lives in shared memory**: `ld.shared` → `fma` → `st.shared`, with
`shfl.sync.idx` (mask `0x10001 << n`) plus `bar.sync` for the cross-warp exchange, then a final
pass that stores to global. Combined with the earlier part of the kernel (`ld.global.v4.u32` →
`st.shared.v4.u32` staging, `bar.sync 0` at line 274) the fast path is:

1. cooperatively stage the A/B/W tiles for the current path into shared memory with 16 B
   vector loads;
2. `bar.sync 0`;
3. accumulate the rank-1 CG-weighted product into shared-memory accumulators
   (`ld.shared`/`fma`/`st.shared`), pairwise lane reduction via `shfl`;
4. `bar.sync`, then write the tile out.

Template argument `8` is the vector width of the staging (`v4` × 2 = 8 floats), and
`shared_b` select this staging for the second operand. The block size is **not** hard-coded
here — the PTX reads `%ntid.x` in 10 places — so the launcher chooses it.

### 5.3 `segmented_transpose_kernel<float,4,true,4>` — the copy pattern

File: `decomp/ptx/sm_100/_ZN13kernelcatcher14tensor_product26segmented_transpose_kernelIfLi4ELb1ELi4EEEvPT_PKS2_PKiill.ptx`
(166 lines, 6 parameters / 44 B, dynamic shared memory, 20 registers, 157 SASS instructions).
Signature from the header: `(dst, src, segment_info, num_segments, batch_size, stride, input_contiguous_as_info)`.

Phase 1 — the whole batch row is staged into shared memory with 16 B vectors, 512 B per
thread-iteration:

    $L__BB0_3:
    .pragma "nounroll";
    cvt.u32.u64 %r12, %rd24;
    add.s64 %rd15, %rd24, %rd2;
    shl.b64 %rd16, %rd15, 2;
    add.s64 %rd13, %rd4, %rd16;

    ld.global.v4.u32 {%r8, %r9, %r10, %r11}, [%rd13];

    shl.b32 %r13, %r12, 2;
    mov.b32 %r14, _ZN13kernelcatcher14tensor_product8smem_tmpE;
    add.s32 %r15, %r14, %r13;
    cvt.u64.u32 %rd14, %r15;

    st.shared.v4.u32 [%rd14], {%r8, %r9, %r10, %r11};

    add.s64 %rd24, %rd24, 512;
    setp.gt.s64 %p3, %rd6, %rd24;
    @%p3 bra $L__BB0_3;
    $L__BB0_4:
    bar.sync 0;

Phase 2 — `bar.sync 0` — then one of **three specialisations** selected by the segment
descriptor read at line 69 (`{offset, ?, dim0, dim1}`):

    $L__BB0_13:
    .pragma "nounroll";
    div.s32 %r24, %r56, %r19;
    mul.lo.s32 %r25, %r24, %r19;
    sub.s32 %r26, %r56, %r25;
    add.s32 %r27, %r24, %r17;
    mad.lo.s32 %r28, %r26, %r18, %r27;
    shl.b32 %r29, %r28, 2;
    mov.b32 %r30, _ZN13kernelcatcher14tensor_product8smem_tmpE;
    add.s32 %r31, %r30, %r29;
    ld.shared.b32 %r32, [%r31];
    st.shared.b32 [%r55], %r32;
    add.s32 %r56, %r56, 128;
    add.s32 %r55, %r55, 512;
    setp.lt.s32 %p8, %r56, %r4;
    @%p8 bra $L__BB0_13;

* `dim1 == 1` (case at line 71, stride-128 loop at `$L__BB0_9`): in-place-looking block move
  in shared memory (`ld.shared`/`st.shared` at a byte offset `%r1 = align16(row_bytes)`).
* `dim1 != 1 && dim0 != 1` (case at line 89, `$L__BB0_13`): the real transpose —
  `div.s32 %r24, %r56, %r19` / `sub.s32 %r26, %r56, %r25` split the linear index into
  `(row, col)`, then `mad.lo.s32 %r28, %r26, %r18, %r27` re-composes it with the *other*
  extent ⇒ the index map of a 2-D transpose; shared-memory source strides `+4 B`,
  destination strides `+512 B` (= 128 threads × 4 B).
* `dim0 == 1` (case at line 116, `$L__BB0_16`): plain strided copy.

All three loops advance by **128**, which is the block dimension: the fast path is a
128-thread kernel with a hard-coded stride (the PTX never reads `%ntid.x`). `%r1 = align16`
is the output alignment padding, so rows are 16 B aligned rather than tightly packed.

`segmented_transpose_fallback_kernel<…>` is 118 instructions for all 4 dtypes and does the
same job without shared memory.

### 5.4 `fused_tensor_product_bwd_kernel` / `bwd_bwd_kernel` — gradient accumulation

Both backward families accumulate into global memory with an atomic add instead of storing,
because several paths contribute to the same gradient element:

    mul.wide.s32 %rd80, %r10, 4;
    add.s64 %rd81, %rd2, %rd80;
    atom.global.add.f32 %r137, [%rd81], %r273;
    add.s32 %r10, %r10, %r19;
    setp.lt.s32 %p59, %r10, %r133;
    mov.b32 %r274, %r21;
    @%p59 bra $L__BB0_55;

Distribution of the accumulation flavour, counted per extracted PTX file:

| family | n | `atom.global.add.f32` | `.f16.noftz` | `.bf16.noftz` | `atom.global.add.f64` | generic `atom.add.noftz.*` | none |
|---|---|---|---|---|---|---|---|
| `fused_tensor_product_bwd` | 110 | 44 | 22 | 22 | 22 | – | – |
| `fused_tensor_product_fallback_bwd` | 55 | 22 | – | – | 11 | 11 f16 + 11 bf16 | – |
| `fused_tensor_product_bwd_bwd` | 110 | 44 | 22 | 22 | 22 | – | – |
| `fused_tensor_product_fallback_bwd_bwd` | 55 | 22 | – | – | 11 | 11 bf16 | 11 (`__half`) |

None of the 220 forward kernels (110 fast + 55 fallback + 55 fallback fwd) contains an atomic.
`atom.global.add.f32` is lowered by `ptxas` to `REDG.E.ADD.F32.FTZ.RN.STRONG.GPU`
(1252 occurrences in the sm_90 dump).

Three consequences:

* **The accumulation precision equals the storage precision** for `__half`/`__nv_bfloat16`
  (`atom.global.add.f16.noftz` / `.bf16.noftz`), while the dot products themselves are fp32
  (§5.1). A port that accumulates gradients in fp32 is *more* accurate than the reference and
  will not be bit-identical to it.
* The fallback's f16/bf16 variants use the **generic-address** form
  (`atom.add.noftz.bf16`, no `.global`), which `ptxas` lowers to a compare-and-swap loop —
  `ATOM.E.CAS.STRONG.GPU` ×3 per site in the sm_90 SASS (verified for
  `fused_tensor_product_fallback_bwd_kernel<__half,…>`). That is a spin loop, not a hardware
  reduction.
* The 11 `__half` fallback `bwd_bwd` kernels do not accumulate at all (plain stores), and the
  gradient buffers must be zero-initialised for every other backward kernel.

### 5.5 What the tensor-product op must compute (statement of the contract)

Putting §5.1–5.4 together, and cross-checking with the header's `tp_info` /
`ConnectionModeT`:

```
for each target segment s in [0, num_target_segments):
    for each path p in CSR(s):                      # path_csr_offsets[s] .. [s+1]
        (off_a, dim_a, off_b, dim_b, off_w, dim_w, off_o, dim_o) = path_offsets_and_dims[8p..8p+7]
        cg = path_cg_values[p]
        for each batch b:
            out[b, off_o + i] += cg * Σ_k  a[b, off_a + f(i,k)] * b_in[b, off_b + g(i,k)]
                                                            ( * w[p]  when the mode has a weight )
```

* `mode` is a compile-time switch that decides which of `a`, `b`, `w` are actually read and
  how `f(i,k)` / `g(i,k)` are formed (`kUVW` vs `kUUU` etc.). The 11 modes are the 11
  kernels; the port can either keep the template or use a runtime switch.
* `shared_a/shared_b/shared_w` decide whether the corresponding operand is per-batch or a
  single shared slice (`selp` on the batch offset, visible at the very top of §5.1's excerpt:
  `mul.lo.s64 %rd22, %rd21, %rd20; selp.b64 %rd5, %rd22, 0, %p1`).
* Weightless modes (`kUVUV`) and the `kUUVV` "Linear" mode are special cases of the same
  contract with `w == 1` / a different index map.

The port must reproduce: the CSR path enumeration, the 8-int descriptor per path, the CG
multiply, the batch/strided addressing, and the accumulate-into-output semantics.

(The pseudocode is the *mathematical* contract. The actual mapping to the grid is per-kernel:
the fallback maps one warp to a target segment and `%ctaid.x` to the batch index, the fast
path uses `%ntid.x`-sized blocks over the staged tiles — see §5.1, §5.2.)

### 5.6 `indexed_linear::setup_gemm_kernel` — the epilogue-free "kernel"

File: `decomp/ptx/sm_100/_ZN13kernelcatcher12equivariance14indexed_linear17setup_gemm_kernelENS1_10GemmParamsEPKiPKvS6_Pviiibbmmmc.ptx`
(147 lines, 14 parameters, 24 registers, 161 SASS instructions, no shared memory, no atomics).

    mad.lo.s64 %rd47, %rd25, %rd46, %rd22;
    mul.wide.s32 %rd48, %r1, 8;
    add.s64 %rd49, %rd8, %rd48;
    st.global.b64 [%rd49], %rd47;
    mul.wide.s32 %rd50, %r3, %r4;
    mad.lo.s64 %rd51, %rd24, %rd50, %rd21;
    add.s64 %rd52, %rd9, %rd48;
    st.global.b64 [%rd52], %rd51;
    mul.wide.s32 %rd53, %r3, %r5;
    mad.lo.s64 %rd54, %rd26, %rd53, %rd23;
    add.s64 %rd55, %rd10, %rd48;
    st.global.b64 [%rd55], %rd54;
    mul.wide.s32 %rd56, %r1, 4;

One thread per index `i = ctaid*ntid + tid` (`%r1`), reading `counts[i]` (`%r2`) and
`counts[i+?]` (`%r3`) and writing, per index, into 6 arrays: three `b64` **pointers**
(`ptr + offset`, `mad.lo.s64`) for A/B/C, two `b32` **leading dimensions**, and flags
(`selp` from the two `bool` parameters). The real GEMM is then issued by cuBLAS
(`run_indexed_linear_B` / `_C` in the header). ⇒ For the port there is nothing to
reverse-engineer mathematically: either implement a batched strided GEMM on the NPU and keep
this descriptor setup, or fuse it away.

---

## 6. Porting implications for ZW810E (evidence → action)

1. **The tensor-product core is portable scalar code.** 0 of 495 `fused_tensor_product_*`
   kernels contain a single MMA instruction; they are FFMA + shared memory + `__shfl`.
   There is no tensor-core dependency to emulate for the main operator.
2. **Two implementations must be matched, not one.** The fallback (no shared memory, 1 warp
   per segment, direct global loads, read-modify-write accumulate) and the fast path
   (dynamic shared memory staging, 16 B vector loads, shared-memory accumulators,
   `shfl` pairwise reduce, dynamic block size). The fallback is the reference; the fast path
   is the performance target.
3. **Block sizes.** Fast path: read from `%ntid.x`, i.e. launcher-chosen (`unknown` here).
   `segmented_transpose*`: 128 threads hard-coded (stride 128 in the PTX).
   TP fallback: 8 warps hard-coded (stride 8 over `%tid.x >> 5`).
4. **Dynamic shared memory is a launch parameter and is not in the binary** → the port must
   derive its tile sizes from the same formula the NVIDIA launcher uses, or from the fast
   path's staging structure (§5.2: `v4` × 2 = 8 elements per thread per path).
5. **Atomics are required** for `bwd`/`bwd_bwd`, and in the *storage* type for
   `__half`/`__nv_bfloat16` (`atom.global.add.f16.noftz` / `.bf16.noftz`, §5.4). Ordering is
   undefined and 22 fallback kernels even emulate bf16/f16 adds with CAS loops; a deterministic
   port needs a different reduction (per-path partials + tree reduction) and will not be
   bit-identical.
6. **fp32 accumulate, fp16/bf16 storage.** `MathT` is `float` for all `__half`/`__nv_bfloat16`
   instantiations, and `double` only for the `double`/`(float,double)` instantiations.
   Conversions are `F2FP.BF16.F32.PACK` / `F2FP.F16.F32.PACK` (3995 + 4187 in sm_100 SASS) —
   i.e. the fast path *rounds to storage type at the end*, nothing more exotic.
7. **L2 cache hints**: `createpolicy.fractional.L2::evict_last` + `ld.global.L2::cache_hint`
   on the fallback's loads, `ld.global.L1::evict_last` — NPU-side hint, droppable.
8. **`indexed_linear` needs a batched strided GEMM** (cuBLAS on the NVIDIA side) plus the
   descriptor kernel of §5.6; the "epilogue" is just `coefficient`-scaled accumulation.
9. **The FMHA family (443 kernels) is vendored cuDNN** and is where all the NVIDIA-specific
   machinery lives (`mma.sync`, `ldmatrix`, `cp.async`, `tcgen05`/TMA on `sm_100f`). If the
   port needs attention, this is a separate work package — or a different algorithm.
10. **`cub` (11 kernels) and `index_grouping` (11 kernels) are infrastructure**: segmented
    radix sort + scan + index arithmetic. Replace with target-native primitives.

---

## 7. Unknowns

* Dynamic shared-memory size per kernel (launch parameter; only the 1024 B floor is visible).
* Launch block/grid dimensions for the fast-path TP kernels (`%ntid.x` ⇒ runtime).
* Whether the fast path's `Li8` vector width is a hard requirement or a tuning choice — only
  the value 8 exists in this build.
* `uniform_1d_jit`: zero kernels in the binary; NVRTC source not available here.
* Runtime behaviour (occupancy, achieved bandwidth) — no GPU, static analysis only.
* The CUTLASS MXFP8 kernel's template arguments are truncated in the mangled name
  (1645 chars, `c++filt` cannot demangle it) → only the leading types are known.

---

## 8. Artefacts

| path | content |
|---|---|
| `decomp/ptx/<arch>/<kernel>.ptx` | 2228 entries in 2225 single-kernel PTX files |
| `decomp/ptx/index.json` | per-entry metadata (params, registers, shared symbols, sha1) |
| `decomp/inventory/kernels.csv` | 998 rows × 28 columns, the master table |
| `decomp/inventory/kernels.json` | same, with nested per-arch resource dicts and feature flags |
| `decomp/inventory/families.json` | the §3.1 table plus tag counts and dtype/mode sets |
| `decomp/inventory/sass.json`, `sass.tsv` | per-function SASS report (instrs, regs, tags, histograms) |
| `decomp/res_usage.all.txt` | raw `cuobjdump -res-usage` for all archs |
| `decomp/sass/libcue_ops.sm100.sass.xz` | sm_100 SASS dump generated for this inventory (288 MB → 6.4 MB) |
| `decomp/sass/libcue_ops.sm90.sass.xz` | compressed copy of the prepared sm_90 dump (212 MB → 5.6 MB) |

Reproduction: `decomp/inventory/README.md`.

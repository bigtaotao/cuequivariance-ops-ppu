# cuEquivariance 0.14.0 — Native Ops API Surface

Authoritative catalogue of every symbol exported by `cuequivariance_ops/lib/libcue_ops.so`
(cu13 wheel, `0.14.0`), the nanobind extension that consumes it, and the Python callers that
reach each symbol.

Wheel identity: `cuequivariance_ops/VERSION` = `0.14.0`; `cuequivariance_ops_torch/VERSION` =
`0.14.0`. `libcue_ops.so` SONAME = `libcue_ops.so` (`readelf -d`). No RPATH/RUNPATH in either
shared object.

All paths in tables are wheel-relative. Absolute paths are in §8.

---

## 1. Layer model (who does what)

```
python user code
  └─ cuequivariance_ops_torch.<module>.py      shape checks, dtype dispatch, workspace/cache,
     │                                          autograd, backend selection policy, torch.compile
     │                                          registration  ── orchestration lives HERE
     ├─ torch.ops.cuequivariance.<op>           (custom_op, eager path)
     └─ cuequivariance_ops_torch._ext           nanobind C++ binding
          └─ libcue_ops.so (DT_NEEDED)          kernel launch only (+ C++-side dtype switch,
                                                backend predicates, cub workspace query)
```

* `libcue_ops.so` contains **no Python ABI**: `nm -D libcue_ops.so | grep -c PyInit` → `0`.
* `cuequivariance_ops_torch/_ext/…so` exports **exactly two** dynamic symbols:
  `all` (version node) and `PyInit_cuequivariance_ops_torch_ext@@all`
  (`nm -D --defined-only` → 2 lines). Everything else in that 176 MiB object is hidden/local.
* Orchestration split, stated as fact from the code:
  * **Python does** — output allocation and shape derivation (`uniform_1d.py:114-132`),
    dtype→operator-name dispatch (`utils.py:177-201`), workspace sizing
    (`indexed_linear.py:19-22`), fake/meta + autograd registration
    (`fused_tensor_product.py:234-238`, `segmented_transpose.py:60-64`,
    `triangle_attention.py:1096`, `:1291`), backend policy gates
    (`triangle_attention.py:86-121`, `:308-556`), and capability caching so Dynamo can trace
    (`triangle_attention.py:84-85` comment).
  * **C++ does** — kernel launch, dtype switch inside the binding, CUDA-free backend predicates
    (`should_use_*`, `select_fmha_fwd_backend`), cub temp/workspace queries, and the SM120
    dispatch plan table. No tensor allocation, no autograd, no caching of graphs.

---

## 2. Entry layer

### 2.1 `libcue_ops.so` is loaded with `ctypes.CDLL`, not imported

`cuequivariance_ops/__init__.py:16,31-40`:

```
16  PREFERRED_LOAD_FLAG = ctypes.RTLD_LOCAL
31  def load_library():
32      try:
33          ctypes.CDLL(
34              os.path.join(root_dir(), "lib/libcue_ops.so"), mode=PREFERRED_LOAD_FLAG
35          )
36      except Exception as e:
37          print(f"Error while loading libcue_ops.so: {e}", file=sys.stderr)
40  load_library()
```

* Mechanism: `ctypes.CDLL` (plain C ABI, `dlopen` with `RTLD_LOCAL`). **Not** `ctypes.PyDLL`
  (no GIL handling requested), **not** `torch.ops`, **not** nanobind.
* `RTLD_LOCAL` means the C++ symbols are *not* added to the global symbol scope. They reach the
  extension anyway because the extension declares `libcue_ops.so` in its `DT_NEEDED`
  (`readelf -d` on the ext `.so` → `NEEDED libcue_ops.so`), and glibc reuses the already-loaded
  object by SONAME for that dependency edge (inferred from loader semantics; the observable
  contract is the comment below).
* Import order is load-bearing — `cuequivariance_ops_torch/__init__.py:11-12`:
  `# This import is needed to get libcue_ops.so loaded!` / `import cuequivariance_ops`.
  Importing `_ext` first has no RPATH to fall back on, so the preload is the only reason
  resolution succeeds without `LD_LIBRARY_PATH`.
* Failure mode is non-fatal by design: the `except` at `__init__.py:36-37` only prints to
  stderr, so a broken `libcue_ops.so` surfaces later as an unresolved-symbol import error of
  `_ext`, not at `import cuequivariance_ops`.

### 2.2 The extension is nanobind, and only exposes a module object

Evidence:

| Claim | Evidence |
|---|---|
| Built with nanobind | `strings` on the ext `.so`: `Critical nanobind error: `, `nanobind: leaked %zu functions!`, `__nb_internals_%s_%s__`, `nanobind.nb_type_%zu`, `N8nanobind12python_errorE`; comment at `_ext/__init__.py:15-19` ("…this will run the function *before* nanobind's clean-up" + link to nanobind issue 69) |
| No `nb_*` in the dynamic symbol table | `nm -D … \| grep -c nb_` → `0`; `nm` (full symtab) → `0`. nanobind statics are local. |
| Exactly one init function | `nm -D --defined-only … \| grep PyInit` → `PyInit_cuequivariance_ops_torch_ext@@all` only |
| Links the CUDA stack directly | `readelf -d`: `libcue_ops.so, libtorch.so, libc10.so, libnvrtc.so.13, libc10_cuda.so, libtorch_python.so, libcuda.so.1, libcublas.so.13, libcublasLt.so.13, libtorch_cpu.so, libtorch_cuda.so` |
| Calls into `libcue_ops.so` statically, not via `dlsym` | `nm -D -u` on the ext `.so` lists **52** undefined `kernelcatcher::*` / `cudnn_fmha::*` symbols, each versioned `@all` |

Import shim is a pure star-import — `_ext/__init__.py:12`:
`from .cuequivariance_ops_torch_ext import *  # light-weight wrapper`.
Two import styles exist and are equivalent: `import cuequivariance_ops_torch._ext as ops`
(most modules) and `import cuequivariance_ops_torch._ext.cuequivariance_ops_torch_ext as ops`
(`indexed_linear.py:15`, `_sm107_guard.py:13`).

### 2.3 Python-visible `ext` surface actually consumed by this wheel

Enumerated by `grep -rhoE '\bops\.[A-Za-z_][A-Za-z0-9_]*' --include='*.py'` over all 186 files,
restricted to the extension (excluding `torch.ops.*` and unrelated `ops =` locals such as
`onnx.py:465`).

| `ext` attribute | Kind | Consumed at |
|---|---|---|
| `has_sm100f_support()` | predicate | `triangle_attention.py:86` |
| `has_sm107f_support()` | predicate | `triangle_attention.py:87`, `_sm107_guard.py:16` |
| `has_sm107_support()` | predicate | `_sm107_guard.py:15` only |
| `has_sm107a_support()` | predicate | `triangle_attention.py:88` |
| `has_sm120f_support()` | predicate | `triangle_attention.py:120` |
| `sm107a_profiles()` | `→ list[(int,float)]` | `triangle_attention.py:91` (bound to `sm107_fwd_profiles` in C++) |
| `knobs()` | `→ str` | `trimul_sm107_inference_torch.py:154` |
| `ConnectionMode.<kUVW…kUUVV>` | enum (11 values) | `fused_tensor_product.py:288,373,477` |
| `tp_info_fp32` / `tp_info_fp64` | class | via `make_tensor_product_info` return |
| `make_tensor_product_info(csr, offs, cg)` | factory | `fused_tensor_product.py:227` |
| `make_clebsch_gordan_tensor_fp{16,32,64}` / `_bf16` | factory | not used by this wheel |
| `fused_tensor_product_{fwd,bwd,bwd_bwd}_<dt5>` | callable, 5 dtype slots | `fused_tensor_product.py:263,335,430` (name built at `utils.py:200-201`) |
| `segmented_transpose(dst, src, seg, flag, stream)` | callable (dtype-generic) | `segmented_transpose.py:28` |
| `uniform_1d.Datatype.{kFloat64,kFloat32,kFloat16,kBFloat16,kInt32,kInt64}` | enum | `uniform_1d.py:140-150` |
| `uniform_1d.Dimension.{kScalar,kOneDimensional}` | enum | `uniform_1d.py:154,156` |
| `uniform_1d.BatchDimension.{kBatched,kShared,kIndexed}` | enum | `uniform_1d.py:161-165` |
| `uniform_1d.run(name, datatype, 4×int, 12×list, batch_size, tensors, stream)` | callable (21 positional args) | `uniform_1d.py:179-203` |
| `indexed_linear_workspace_size(C)` | `→ int` | `indexed_linear.py:21` |
| `indexed_linear_B(out, A, B, counts, ws, transpose_B, Z, C, u, v, coef, stream)` | callable | `indexed_linear.py:81` |
| `indexed_linear_C(out, A, B, counts, ws, Z, C, u, v, coef, stream)` | callable | `indexed_linear.py:150` |
| `sleep.run_gpu(seconds, elapsed, input, stream)` | callable | `_sleep.py:25` |
| `sleep.run_cpu(seconds, elapsed, input)` | callable | `_sleep.py:32` |
| `tri_mul_mxfp8_einsum_cutlass(out, payload_u8, scale, stream)` | callable | `triangle_mxfp8_einsum_torch.py:39` |
| `triangle_attention(o, lse, max, q, k, v, mask, s_kv, bias, scale, tf32, cc, stream, fast)` | callable | `triangle_attention.py:1262` |
| `triangle_attention_bwd(13 tensors…, scale, tf32, cc, stream)` | callable | `triangle_attention.py:1070` |
| `triangle_attention_bwd_sm100` / `triangle_attention_bwd_sm120` | callable | **registered but unused by this wheel's python** (only `triangle_attention_bwd` at `:1070`) |
| `zero_invalid_triangle_attention_rows(o, lse, max, lengths, stream)` | callable | `triangle_attention.py:1285` |
| `select_fmha_fwd_backend` | callable | **registered but unused by this wheel's python** |
| `trimul_cutedsl.{zhifan_sm90, trimul_sm107, apb_block_sm100}` | CUBIN launchers | `trimul_cutedsl_torch.py:49+`, `trimul_sm107_inference_torch.py:152` |

Sub-module nesting visible to Python: `ext.uniform_1d` (enums + `run`), `ext.sleep`
(`run_cpu`/`run_gpu`), `ext.trimul_cutedsl`, `ext.trimul_post_a5_contract_ln2_vjp`, otherwise
flat. Name-table dump of the `.so` confirms these are real registered attributes, not
`__getattr__` tricks (`strings`/`dd` around file offset 15,570,000–15,600,000 shows
`uniform_1d → Datatype → kFloat64 … kFloat64/kScalar/kOneDimensional/BatchDimension/…
kBatched/kShared/kIndexed/run`).

`fused_tensor_product_*` dtype suffixes come from `utils.py:177-201`: `fp64 fp32 fp16 bf16
int16 int8 int32 int64`, joined with `_`, appended to the base name — e.g.
`fused_tensor_product_fwd_fp16_fp16_fp16_fp16_fp32`. Those five-slot names are **not** present
as plain strings in the `.so`; the binding builds them (inferred from their absence in `strings`
while the base names are present and from the `getattr` contract at `utils.py:201`).

### 2.4 The `all` symbol version

Every exported symbol carries `@@all`; `sed 's/@@all//'` strips it. `readelf -V`:

```
Version definition section '.gnu.version_d' contains 2 entries:
  000000: Rev: 1  Flags: BASE   Index: 1  Cnt: 1  名称：libcue_ops.so
  0x001c: Rev: 1  Flags: 无     Index: 2  Cnt: 1  名称：all
```

So `all` is the **single non-base version node** defined by the linker's version script (the
`{ global: …; local: *; };` idiom with the node named `all`). The bare `A all` line that `nm -D`
prints is that version node's own pseudo-symbol — type `A` = absolute, size 0, not code, not
data. It is the only reason the raw dump has 109 lines instead of 108. The same version name is
used by the extension's imports (`…@all`, 52 undefined entries).

---

## 3. Symbol inventory

`nm -D --defined-only libcue_ops.so` → **109 lines**. Decomposition:

| Bucket | Count |
|---|---|
| `A all` version node (§2.4) | 1 |
| Real functions, `kernelcatcher::*` | 35 |
| Real functions + 1 data object, `cudnn_fmha::*` | 62 (61 functions + `kFwdPlans`) |
| Compiler-generated / STL instantiations (§6) | 11 |
| **Total** | **109** |

Type histogram: `T` 62, `W` 45, `A` 1, `u` 1. All template instantiations are `W` (weak), so a
port may override them; all `*_for_dtype` and predicate entry points are strong `T`.

`kernelcatcher` breakdown: `tensor_product` 19, `uniform_1d` 4, `indexed_linear` 4,
`gpu_utilities` 4, `utils` 3, `triangle_mxfp8_einsum_cutlass` 1.

Mangled names below are truncated with `…` where the tail is mechanical; the full string is
reproducible with the command in §8.

---

### 3.1 `kernelcatcher::tensor_product` — fused tensor product (19 symbols)

Declared in `equivariance/fused_tensor_product.cuh`; `tp_info<MathT>`, `ConnectionModeT` and
`tp_data_sizes` are header-only types (`common/common.hpp:23-55`,
`equivariance/fused_tensor_product.cuh:18-27`) and produce no symbols.

| # | Demangled (compact) | Mangled (truncated) | Declared | Python caller |
|---|---|---|---|---|
| 1 | `fused_tensor_product_fwd<__half,__half,__half,__half,float>(half*, const half*, const half*, const half*, ConnectionModeT, const tp_info<float>&, const tp_data_sizes&, cudaStream_t)` | `_ZN13kernelcatcher14tensor_product24fused_tensor_product_fwdI6__halfS2_S2_S2_fEE…` | `equivariance/fused_tensor_product.cuh:30` (inst. `:277`) | `fused_tensor_product.py:283` in op `cuequivariance::fused_tensor_product` (`:234`), name via `:263` |
| 2 | `…_fwd<__nv_bfloat16×4,float>` | `…_fwdI13__nv_bfloat16S2_S2_S2_fEE…` | `:30` (inst. `:286`) | same, `:283` |
| 3 | `…_fwd<float,float,float,float,float>` | `…_fwdIfffffEE…` | `:30` (inst. `:249`) | same, `:283` |
| 4 | `…_fwd<float,float,float,float,double>` | `…_fwdIffffdEE…` | `:30` (inst. `:258`) | same, `:283` |
| 5 | `…_fwd<double,double,double,double,double>` | `…_fwdIdddddEE…` | `:30` (inst. `:267`) | same, `:283` |
| 6 | `fused_tensor_product_bwd<__half×4,float>(half*, half*, half*, const half*, const half*, const half*, const half*, ConnectionModeT, const tp_info<float>&×3, const tp_data_sizes&, cudaStream_t)` | `…24fused_tensor_product_bwdI6__halfS2_S2_S2_fEEvPT_PT0_PT1_PKT2_PKS3…` | `:40` (inst. `:219`) | `fused_tensor_product.py:365` in op `cuequivariance::fused_tensor_product_bwd` (`:296`), name via `:335` |
| 7 | `…_bwd<__nv_bfloat16×4,float>` | `…_bwdI13__nv_bfloat16S2_S2_S2_fEE…` | `:40` (inst. `:233`) | same, `:365` |
| 8 | `…_bwd<float,float,float,float,float>` | `…_bwdIfffffEE…` | `:40` (inst. `:174`) | same, `:365` |
| 9 | `…_bwd<float,float,float,float,double>` | `…_bwdIffffdEE…` | `:40` (inst. `:189`) | same, `:365` |
| 10 | `…_bwd<double,double,double,double,double>` | `…_bwdIdddddEE…` | `:40` (inst. `:204`) | same, `:365` |
| 11 | `fused_tensor_product_bwd_bwd<__half×4,float>(7 out ptrs, 4 const in ptrs, ConnectionModeT, const tp_info<float>&×4, const tp_data_sizes&, cudaStream_t)` | `…28fused_tensor_product_bwd_bwdI6__halfS2_S2_S2_fEEvPT_PT0_PT1_PT2…` | `:55` (inst. `:134`) | `fused_tensor_product.py:465` in op `cuequivariance::fused_tensor_product_bwd_bwd` (`:391-392`), name via `:430` |
| 12 | `…_bwd_bwd<__nv_bfloat16×4,float>` | `…_bwd_bwdI13__nv_bfloat16S2_S2_S2_fEE…` | `:55` (inst. `:153`) | same, `:465` |
| 13 | `…_bwd_bwd<float,float,float,float,float>` | `…_bwd_bwdIfffffEE…` | `:55` (inst. `:74`) | same, `:465` |
| 14 | `…_bwd_bwd<float,float,float,float,double>` | `…_bwd_bwdIffffdEE…` | `:55` (inst. `:94`) | same, `:465` |
| 15 | `…_bwd_bwd<double,double,double,double,double>` | `…_bwd_bwdIdddddEE…` | `:55` (inst. `:114`) | same, `:465` |
| 16 | `segmented_transpose<float>(float*, const float*, const int32_t*, int32_t, int64_t, int64_t, bool, cudaStream_t)` | `_ZN13kernelcatcher14tensor_product19segmented_transposeIfEEvPT_PKS2_PKiillbP11CUstream_st` | `equivariance/segmented_transpose.cuh:16` (inst. `:25`) | `segmented_transpose.py:28` in op `cuequivariance::segmented_transpose` (`:16`) |
| 17 | `segmented_transpose<double>` | `…segmented_transposeIdEE…` | `:16` (inst. `:27`) | same, `:28` |
| 18 | `segmented_transpose<__nv_bfloat16>` | `…segmented_transposeI13__nv_bfloat16EE…` | `:16` (inst. `:29`) | same, `:28` |
| 19 | `segmented_transpose<__half>` | `…segmented_transposeI6__halfEE…` | `:16` (inst. `:37`) | same, `:28` |

Notes:
* Only **five** dtype combinations exist, and exactly the five the headers instantiate — the
  `extern template` lists and the dynamic symbol table agree 1:1 (`:74/:94/:114/:134/:153`,
  `:174/:189/:204/:219/:233`, `:249/:258/:267/:277/:286`). There is no `int16`/`fp8` fused TP.
* `MathT` is the 5th template argument and the `tp_info<MathT>` type: `<float×4, double>` exists
  (accumulate in double, store float) — this is the `cg_tensor_fp64` path
  (`fused_tensor_product.py:226`, `:270-274`).
* The Python dispatch is by **dtype tuple**, not by mode: `mode`/`ConnectionModeT` is a runtime
  argument (`fused_tensor_product.py:288`). Op-4 vs op-3 changes the *third* dtype slot to
  `in2.dtype` vs `out.dtype` (`:269` fwd, `:341` bwd) — so `U1W`-style modes reuse the same
  instantiation.

---

### 3.2 `kernelcatcher::equivariance::uniform_1d` (4 symbols)

Declared via macros in `equivariance/uniform1d/api.hh`: `KC_UNIFORM_1D_PROBLEM_ARGUMENTS`
(`:22-32`, 19 args) and `KC_UNIFORM_1D_CPU_ARGUMENTS` (`:34-36`, +3 args).

| # | Demangled (compact) | Mangled (truncated) | Declared | Python caller |
|---|---|---|---|---|
| 1 | `int run_uniform_1d_cpu(const std::string&, Datatype, int, int, int, int, const std::vector<Dimension>&, const std::vector<int>&, const std::vector<std::vector<BatchDimension>>&, const std::vector<std::vector<int>>&, const std::vector<int>&, const std::vector<Datatype>&, const std::vector<std::vector<int>>&, const std::vector<int>&×5, const std::vector<double>&, const std::vector<int>&, const std::vector<void*>&, const std::vector<size_t>&, bool)` | `_ZN13kernelcatcher12equivariance10uniform_1d18run_uniform_1d_cpuE…` | `:38` | `uniform_1d.py:179` → `ext.uniform_1d.run` (C++ picks CPU vs CUDA; both symbols are `U` in the ext `.so`) |
| 2 | `int run_uniform_1d_cuda(<same 22>, bool ignore_first_batch_size_in_cache_key, void* stream)` | `…19run_uniform_1d_cudaE…` | `:40-42` | `uniform_1d.py:179` (always passes `stream`, `:202` → CUDA path taken by this wheel) |
| 3 | `int64_t compile_uniform_1d_cuda(<19 problem args>)` | `…23compile_uniform_1d_cudaE…` | `:44` | **none** — not referenced by the ext `.so`, not called by any py file |
| 4 | `int execute_uniform_1d_cuda(int64_t handle, int first_batch_size, const std::vector<void*>&, const std::vector<size_t>&, bool zero_output_buffers, void* stream)` | `…23execute_uniform_1d_cudaEliRKSt6vectorIPvSaIS3_EERKS2_ImSaImEEbS3_` | `:46-51` | **none** |

Notes:
* `return int` on all four — the only error channel; there is no exception/`cudaError` return.
* `compile_`/`execute_` form a **handle-based AOT pair** (`int64_t handle` ↔ `execute`), i.e. the
  kernel can be compiled once and replayed per batch. Exported for C++ consumers/tests only in
  this distribution — no Python path reaches it (`nm -D -u` on the ext `.so` has no
  `compile_uniform_1d_cuda`/`execute_uniform_1d_cuda`).
* `Dimension` (`kScalar=0`, `kOneDimensional=1`, `api.hh:20`) and `BatchDimension`
  (`kBatched=0`, `kShared=1`, `kIndexed=2`, `uniform1d/batch_dimension.hh:37-50`) are the enums
  Python mirrors 1:1 (`uniform_1d.py:152-166`).
* Python's `BATCH_DIM_*` constants are a *different* encoding (`0/1/-1/-2`, `uniform_1d.py:20-23`)
  and are translated at `:159-166`; `-1` (indexed) maps to `kIndexed`, `-2` (auto) is resolved
  to shared/batched at `:31-77` **before** the call.

---

### 3.3 `kernelcatcher::equivariance::indexed_linear` (4 symbols)

Declared in `equivariance/indexed_linear.hh`. Guarded by `CUEQUIVARIANCE_OPS_WITH_CUBLAS`
(`:14-17`):

```
14  #ifndef CUEQUIVARIANCE_OPS_WITH_CUBLAS
15  #pragma message( \
16      "indexed_linear functions require cuBLAS support. Set CUEQUIVARIANCE_OPS_WITH_CUBLAS=1 …"
```

i.e. the header warns at compile time that these four functions **exist but return error codes**
when the library was built without cuBLAS. In this wheel they are real `T` symbols, so this build
has cuBLAS enabled (inferred from their presence + `libcublas.so.13` in the ext `.so`'s
`DT_NEEDED`).

| # | Demangled (compact) | Mangled (truncated) | Declared | Python caller |
|---|---|---|---|---|
| 1 | `size_t get_indexed_linear_cub_temp_bytes(int C, void* stream)` | `_ZN13kernelcatcher12equivariance14indexed_linear33get_indexed_linear_cub_temp_bytesEiPv` | `:35` | **none** — not referenced by the ext `.so` |
| 2 | `size_t get_indexed_linear_workspace_size(int C, void* stream)` | `…33get_indexed_linear_workspace_sizeEiPv` | `:36` | `indexed_linear.py:21` → `ops.indexed_linear_workspace_size(counts.numel())` (1 arg; binding defaults `stream`, inferred) |
| 3 | `int run_indexed_linear_B(bool transpose_B, const void* ptr_A, const void* ptr_B, const int* counts, void* ptr_C, Datatype dtype_A, Datatype dtype_B, Datatype dtype_D, int Z, int C, int u, int v, double coefficient, int compute_type, void* workspace, size_t workspace_size, void* stream)` | `…20run_indexed_linear_BEbPKvS3_PKiPvNS_5utils8DatatypeES8_S8_iiiidiS6_mS6_` | `:47-51` | `indexed_linear.py:81` in op `cuequivariance::indexed_linear_B` (`:167`) |
| 4 | `int run_indexed_linear_C(const void* ptr_A, const void* ptr_B, const int* counts, void* ptr_C, Datatype×3, int Z, int C, int u, int v, double coefficient, int compute_type, void* workspace, size_t workspace_size, void* stream)` | `…20run_indexed_linear_CEPKvS3_PKiPvNS_5utils8DatatypeES8_S8_iiiidiS6_mS6_` | `:53-56` | `indexed_linear.py:150` in op `cuequivariance::indexed_linear_C` (`:187-188`) |

Notes:
* Python's argument order differs from C++: `ops.indexed_linear_B(out, A, B, counts, ws,
  transpose_B, Z, C, u, v, coef, stream)` (`indexed_linear.py:81-94`) vs the C++ order above —
  the binding reorders and supplies `dtype_A/dtype_B/dtype_D/workspace_size/compute_type`
  (inferred; the nanobind signature in the name table carries only `ptr_A, ptr_B, transpose_B`
  plus the shape scalars).
* `transpose_B` is the only layout flag: B is `Cuv` when false, `Cvu` when true
  (`indexed_linear.hh:48` comment).
* Workspace math is header-inline, hence no symbol: `indexed_linear_fixed_workspace_size(C) =
  C * (3*sizeof(void*) + sizeof(int))` (`:25-28`) and `…_for_cub_temp(C, bytes) = fixed + bytes +
  256` (`:30-33`, `kIndexedLinearCubTempAlignment = 256` `:22`,
  `kIndexedLinearCubTempFallbackBytes = 1024` `:23`).
* Return channel is `int` (0 = ok). `ptr_C` is pre-zeroed by Python (`indexed_linear.py:70`,
  `:141`) — the kernel accumulates.

---

### 3.4 `kernelcatcher::triangle_mxfp8_einsum_cutlass` (1 symbol)

| # | Demangled | Mangled | Declared | Python caller |
|---|---|---|---|---|
| 1 | `int run_forward(const void* payload_u8, const void* scale_u8, void* out_bf16, int64_t dim, int64_t batch, int64_t seq, void* stream)` | `_ZN13kernelcatcher29triangle_mxfp8_einsum_cutlass11run_forwardEPKvS2_PvlllS3_` | `triangle_mxfp8_einsum_cutlass/tri_mul_mxfp8_cutlass.h:21-27` | `triangle_mxfp8_einsum_torch.py:39` in op `cuequivariance::tri_mul_mxfp8_einsum_cutlass` (`:17`) |

Note: the header is the **only** place `KC_TRIMUL_MXFP8_CUTLASS_API` (`__attribute__((visibility(
"default")))`, `:13-17`) is applied explicitly — the rest of the file set relies on the version
script. Output dtype is fixed bf16; `channels` is halved by the caller
(`triangle_mxfp8_einsum_torch.py:31-35`), and `direction` (`outgoing`/`incoming`) is validated in
Python but **not passed** to C++ (`:27-28` vs `:39`) — the layout difference is expressed by the
caller's tensor views (inferred).

---

### 3.5 `kernelcatcher::gpu_utilities` (4 symbols)

Declared in `gpu_timing_kernels.hh`; `sleep.hh` is a deprecated alias header that `#warning`s and
re-exports `run_sleep`/`run_synchronize` into `kernelcatcher::sleep` (`sleep.hh:12-40`).

| # | Demangled | Mangled | Declared | Python caller |
|---|---|---|---|---|
| 1 | `int run_sleep(float* seconds, float* elapsed_ticks, void* stream)` | `_ZN13kernelcatcher13gpu_utilities9run_sleepEPfS1_Pv` | `gpu_timing_kernels.hh:28` | `_sleep.py:25` → `ops.sleep.run_gpu(seconds, elapsed_ticks, input, stream)`; and `_sleep.py:32` → `ops.sleep.run_cpu(seconds, elapsed_ticks, input)` |
| 2 | `int run_synchronize(float* elapsed_seconds, void* stream)` | `…15run_synchronizeEPfPv` | `:29` | **none** — not referenced by the ext `.so` |
| 3 | `int record_event(uint32_t* event_handle, void* stream, bool copy_before)` | `…12record_eventEPjPvb` | `:34` | **none** |
| 4 | `int event_elapsed(const uint32_t* start, const uint32_t* end, float* elapsed_ms, void* stream)` | `…13event_elapsedEPKjS2_PfPv` | `:38-41` | **none** |

Notes:
* `run_cpu` takes 3 arrays and no stream, yet only `run_sleep` is referenced by the binding — so
  either it calls `run_sleep` with a null stream or the CPU sleep is done inline in C++
  (inferred; `run_synchronize` is *not* referenced at all, so it is not the CPU path).
* `input_tensor` in both `run_gpu`/`run_cpu` has no C++ counterpart in `run_sleep(float*, float*,
  void*)`; it is a keep-alive/ordering argument (inferred from arity).
* Attribution: adapted from JAX's removed GPU-events implementation
  (`gpu_timing_kernels.hh:9-20`, Apache-2.0).
* Event handles are 64-bit stored as `2 × uint32_t` (`:33` comment).

---

### 3.6 `kernelcatcher::utils` (3 symbols)

| # | Demangled | Mangled | Declared | Python caller |
|---|---|---|---|---|
| 1 | `void push_range(const char* name)` | `_ZN13kernelcatcher5utils10push_rangeEPKc` | `common/nvtx.hpp:17` | **none** (internal NVTX) |
| 2 | `void pop_range()` | `_ZN13kernelcatcher5utils9pop_rangeEv` | `common/nvtx.hpp:20` | **none** |
| 3 | `kernelcatcher::utils::impl::generate_next_color(const std::string&)` — return type not encodable (non-template), **not recoverable from the binary** | `_ZN13kernelcatcher5utils4impl19generate_next_colorERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE` | **no header ships it** | **none** |

Notes:
* `push_range`/`pop_range` are the backing functions of `range_guard` (`nvtx.hpp:22-27`); their
  `T` visibility means every CUDA translation unit of the library references them (inferred) —
  they are exported because they are cross-TU, not because a consumer calls them.
* `generate_next_color` lives in the nested `impl` namespace and has **no declaration in any
  shipped header**. It takes `std::string const&`; because it is not a template, the mangled name
  carries **no return type** — a port cannot recover it from the `.so` alone. Name, namespace and
  its `push_range`/`pop_range` neighbours make it an NVTX colour cycler (inferred) returning a
  string; reproduce it only if NVTX colour stability matters.

---

### 3.7 `cudnn_fmha` — triangle attention, templated entries (15 of 40)

Declared in `equivariance/run_fmha.h`, `run_fmha_sm100.h`, `run_fmha_sm107.h`,
`run_fmha_sm120.h`. Types: `strides_t` = `int64_t strides[5]` (`equivariance/utils.h:81-102`),
`Datatype` and `FwdBackend` in `run_fmha_cudafree.h:22-31`.

| # | Demangled (compact) | Mangled (truncated) | Declared | Python caller |
|---|---|---|---|---|
| 1 | `void run_fmha<float>(float* q,k,v,o, bool* mask, float* tri_bias, float* lse, float* max, uint32 B,I,H,S_qo,S_kv,D, float bmm_scale, bool use_tf32, void* stream)` | `_ZN10cudnn_fmha8run_fmhaIfEEvPT_S2_S2_S2_PbPfS4_S4_jjjjjjfbPv` | `run_fmha.h:16` (inst. `:64`) | `triangle_attention.py:1262` (`ops.triangle_attention`) |
| 2 | `run_fmha<__half>` | `…8run_fmhaI6__halfEE…` | `:16` (inst. `:82`) | same |
| 3 | `run_fmha<__nv_bfloat16>` | `…8run_fmhaI13__nv_bfloat16EE…` | `:16` (inst. `:100`) | same |
| 4 | `void run_fmha_bwd<float>(float* do,o,lse,q,k,v, bool* mask, float* tri_bias, float* dq,dk,dv, float* d_tri_bias, float* do_o_dot, float* dq_fp32_buf, uint32×6, float scale, bool tf32, void* stream)` | `_ZN10cudnn_fmha12run_fmha_bwdIfEEvPT_S2_PfS2_S2_S2_PbS3_…` | `run_fmha.h:39` (inst. `:166`) | `triangle_attention.py:1070` (`ops.triangle_attention_bwd`) |
| 5 | `run_fmha_bwd<__half>` | `…12run_fmha_bwdI6__halfEE…` | `:39` (inst. `:118`) | same |
| 6 | `run_fmha_bwd<__nv_bfloat16>` | `…12run_fmha_bwdI13__nv_bfloat16EE…` | `:39` (inst. `:142`) | same |
| 7 | `void run_fmha_sm100<__half>(half* q,k,v,o, bool* mask, int* actual_s_kv, half* tri_bias, float* lse, float* max, uint32×6, const strides_t& q,k,v,o, float scale, void* stream)` | `_ZN10cudnn_fmha14run_fmha_sm100I6__halfEE…` | `run_fmha_sm100.h:29` (inst. `:73`) | `triangle_attention.py:1262` (sm100f branch) |
| 8 | `run_fmha_sm100<__nv_bfloat16>` | `…14run_fmha_sm100I13__nv_bfloat16EE…` | `:29` (inst. `:51`) | same |
| 9 | `void run_fmha_bwd_sm100<__half>(half* q,k,v,o, bool* mask, int* s_kv, half* tri_bias, float* lse, half* dO, dq,dk,dv,d_tri_bias, float* do_o_dot, dq_tmp, d_tri_bias_tmp, uint32×6, const strides_t& q,k,o,do, float scale, void* stream)` | `_ZN10cudnn_fmha18run_fmha_bwd_sm100I6__halfEE…` | `run_fmha_sm100.h:96` (inst. `:154`) | `triangle_attention.py:1070` (sm100f branch) |
| 10 | `run_fmha_bwd_sm100<__nv_bfloat16>` | `…18run_fmha_bwd_sm100I13__nv_bfloat16EE…` | `:96` (inst. `:125`) | same |
| 11 | `void run_fmha_sm107<__nv_bfloat16>(…, const strides_t&×4, float scale, bool fast, void* stream)` | `_ZN10cudnn_fmha14run_fmha_sm107I13__nv_bfloat16EE…` | `run_fmha_sm107.h:50` (inst. `:73`) | `triangle_attention.py:1262` (sm107a branch) |
| 12 | `void run_fmha_sm120<__half>(half* q,k,v,o, bool* mask, int* s_kv, half* tri_bias, float* lse, float* max, uint32×6, const strides_t&×4, float scale, void* stream)` | `_ZN10cudnn_fmha14run_fmha_sm120I6__halfEE…` | `run_fmha_sm120.h:39` (inst. `:83`) | `triangle_attention.py:1262` (sm120f branch) |
| 13 | `run_fmha_sm120<__nv_bfloat16>` | `…14run_fmha_sm120I13__nv_bfloat16EE…` | `:39` (inst. `:61`) | same |
| 14 | `void run_fmha_bwd_sm120<__half>(half* dO,o, float* lse, half* q,k,v, bool* mask, int* s_kv, half* tri_bias, half* dq,dk,dv, float* d_tri_bias, do_o_dot, dq_fp32_buf, uint32×6, const strides_t&×5, float scale, void* stream)` | `_ZN10cudnn_fmha18run_fmha_bwd_sm120I6__halfEE…` | `run_fmha_sm120.h:106` (inst. `:165`) | `triangle_attention.py:1070` (sm120f branch) |
| 15 | `run_fmha_bwd_sm120<__nv_bfloat16>` | `…18run_fmha_bwd_sm120I13__nv_bfloat16EE…` | `:106` (inst. `:136`) | same |

Notes:
* `run_fmha_sm107` exists for **bf16 only** — the header instantiates only `__nv_bfloat16`
  (`run_fmha_sm107.h:73`), matching the doc comment "BF16 forward on CC 10.7" (`:47`). No FP16
  sm107 symbol exists.
* `run_fmha<float>` (generic FP32) has **no** sm100/sm107/sm120 counterpart: `run_fmha_sm100`
  and `run_fmha_sm120` are instantiated for `__half` and `__nv_bfloat16` only. FP32 therefore
  always takes the generic path.
* Python does not choose among #1–#15 by name. The nanobind layer performs the switch: the ext
  `.so` has `U` references to all 15 plus `select_fmha_fwd_backend`, `should_use_sm100f_fwd/bwd`,
  `should_use_sm107a_fwd`, `should_use_sm120f_fwd/bwd` and the three `validate_fmha_*`. Python
  supplies the policy inputs instead: `device_cc` (a `list[int]`, matching
  `std::optional<std::vector<int>>`), `use_tf32`, `fast`, `scale`
  (`triangle_attention.py:1262-1277`, `:1070-1091`).

---

### 3.8 `cudnn_fmha` — CUDA-free ABI and predicates (25 of 40)

All in `equivariance/run_fmha_cudafree.h` unless stated. These take `Datatype` + `void*` and are
the stable C ABI (the header's own words: "CUDA-free wrappers … can be called from non-CUDA
code", `:196`).

| # | Demangled (compact) | Mangled (truncated) | Declared | Python caller |
|---|---|---|---|---|
| 1 | `FwdBackend select_fmha_fwd_backend(int bits, bool is_bf16, uint32 D, uint32 S_kv, float bmm_scale, int device_major, int device_minor)` | `_ZN10cudnn_fmha23select_fmha_fwd_backendEibjjfii` | `:36-42` | registered as `ext.select_fmha_fwd_backend`; **unused by this wheel's python** |
| 2 | `void run_fmha_for_dtype(Datatype, void* q,k,v,o, bool* mask, float* tri_bias, float* lse, float* max, uint32×6, float scale, bool tf32, void* stream)` | `_ZN10cudnn_fmha18run_fmha_for_dtypeENS_8DatatypeEPvS1_S1_S1_PbPfS3_S3_jjjjjjfbS1_` | `:44-62` | **none** (no `U` ref in ext `.so`) |
| 3 | `void run_fmha_bwd_for_dtype(Datatype, void* dO,o, float* lse, void* q,k,v, bool* mask, float* tri_bias, void* dq,dk,dv, float* d_tri_bias, float* do_o_dot, float* dq_fp32, uint32×6, float scale, bool tf32, void* stream, bool zero_init_dbias_dq_buf)` | `_ZN10cudnn_fmha22run_fmha_bwd_for_dtypeENS_8DatatypeEPvS1_PfS1_S1_S1_PbS2_S1_S1_S1_S2_S2_S2_jjjjjjfbS1_b` | `:64-89` | **none** |
| 4 | `void validate_fmha_fwd_params(int bits, uint32 D, bool use_tf32, bool use_sm100f)` | `_ZN10cudnn_fmha24validate_fmha_fwd_paramsEijbb` | `:93-97` | called by the binding (`U`); no python name in use |
| 5 | `void validate_fmha_bwd_params(int bits, bool use_tf32)` | `…24validate_fmha_bwd_paramsEib` | `:99-101` | same |
| 6 | `void validate_fmha_extents(int64 B,I,H,S_qo,S_kv,D)` | `…21validate_fmha_extentsEllllll` | `:104-105` | same |
| 7 | `bool should_use_sm100f_fwd(int bits, bool has_tri_bias_same_type, uint32 D, uint32 S_kv, bool mask_or_lengths_supported, void* stream, std::optional<std::vector<int>> device_cc)` | `…21should_use_sm100f_fwdEibjjbPvSt8optionalISt6vectorIiSaIiEEE` | `:109-117` | via binding; policy mirrored in python `_can_run_sm100f` (`triangle_attention.py:392`) |
| 8 | `bool should_use_sm100f_bwd(int bits, bool same_type, uint32 D, bool has_dbias_fp32_buf, void* stream, optional cc)` | `…21should_use_sm100f_bwdEibjbPvS…` | `:119-126` | via binding |
| 9 | `bool should_use_sm120f_fwd(int bits, bool same_type, uint32 D, uint32 S_kv, void* stream, optional cc)` | `…21should_use_sm120f_fwdEibjjPvS…` | `:136-143` | via binding |
| 10 | `bool should_use_sm120f_bwd(int bits, bool same_type, uint32 D, uint32 S_kv, void* stream, optional cc)` | `…21should_use_sm120f_bwdEibjjPvS…` | `:147-153` | via binding |
| 11 | `bool should_use_sm107a_fwd(int bits, bool is_bf16, bool same_type, uint32 D, uint32 S_kv, float bmm_scale, void* stream, optional cc)` | `…21should_use_sm107a_fwdEibbjjfPvS…` | `:160-169` | via binding |
| 12 | `bool is_rubin_without_sm107f_support(void* stream)` | `_ZN10cudnn_fmha31is_rubin_without_sm107f_supportEPv` | `:129` | **none** (python re-implements the guard as `has_sm107f_support()`, `_sm107_guard.py:41-46`) |
| 13 | `void run_fmha_sm107_for_dtype(Datatype, void* q,k,v,o, bool* mask, int* actual_s_kv, void* tri_bias, float* lse, float* max, uint32×6, const uint64_t qo_strides[5], const uint64_t kv_strides[5], float scale, void* stream, bool fast)` | `…24run_fmha_sm107_for_dtypeENS_8DatatypeEPvS1_S1_S1_PbPiS1_PfS4_jjjjjjPKmS6_fS1_b` | `:173-194` | **none** |
| 14 | `void run_fmha_sm100_for_dtype(Datatype, void* q,k,v,o, bool* mask, int* actual_s_kv, void* tri_bias, float* lse, float* max, uint32×6, const uint64_t qo[5], const uint64_t kv[5], float scale, void* stream)` | `…24run_fmha_sm100_for_dtypeENS_8DatatypeEPvS1_S1_S1_PbPiS1_PfS4_jjjjjjPKmS6_fS1_` | `:197-217` | **none** |
| 15 | `bool has_vectorizable_qkv_strides(const uint64_t qo_strides[5], const uint64_t kv_strides[5], uint32 element_bytes)` | `_ZN10cudnn_fmha28has_vectorizable_qkv_stridesEPKmS1_j` | `:222-223` | **none** |
| 16 | `void run_fmha_sm120_for_dtype(Datatype, …, const uint64_t qo[5], kv[5], float scale, void* stream)` | `…24run_fmha_sm120_for_dtypeENS_8DatatypeEPvS1_S1_S1_PbPiS1_PfS4_jjjjjjPKmS6_fS1_` | `:226-246` | **none** |
| 17 | `void run_fmha_bwd_sm120_for_dtype(Datatype, void* dO,o, float* lse, void* q,k,v, bool* mask, int* s_kv, void* tri_bias, void* dq,dk,dv, float* d_tri_bias, float* do_o_dot, uint32×6, const uint64_t qo[5], kv[5], float scale, void* stream)` | `…24run_fmha_bwd_sm120_for_dtypeENS_8DatatypeEPvS1_PfS1_S1_S1_PbPiS1_S1_S1_S1_S2_S2_jjjjjjPKmS6_fS1_` | `:249-274` | **none** |
| 18 | `void run_fmha_bwd_sm100_for_dtype(Datatype, void* q,k,v,o, bool* mask, int* s_kv, void* tri_bias, float* lse, void* dO, void* dq,dk,dv, void* d_tri_bias, float* do_o_dot, float* dq_fp32, float* dbias_fp32, uint32×6, const uint64_t qo[5], kv[5], float scale, bool zero_init, void* stream)` | `…28run_fmha_bwd_sm100_for_dtypeENS_8DatatypeEPvS1_S1_S1_PbPiS1_PfS1_S1_S1_S1_S1_S4_S4_S4_jjjjjjPKmS6_fbS1_` | `:276-304` | **none** |
| 19 | `bool needs_fp32_bias_fwd(int bits, uint32 D, uint32 S_kv, void* stream)` | `_ZN10cudnn_fmha19needs_fp32_bias_fwdEijjPv` | `:309-313` | **none** (used inside libcue_ops) |
| 20 | `bool needs_fp32_bias_bwd(int bits, uint32 D, uint32 S_kv, bool has_dbias_fp32_buf, void* stream)` | `…19needs_fp32_bias_bwdEijjbPv` | `:318-323` | **none** |
| 21 | `bool needs_fp32_dq_bwd(int bits, uint32 D, uint32 S_kv, void* stream)` | `_ZN10cudnn_fmha17needs_fp32_dq_bwdEijjPv` | `:327-330` | **none** |
| 22 | `bool needs_fp32_dbias_bwd(int bits, uint32 D, bool has_dbias_fp32_buf, void* stream)` | `…20needs_fp32_dbias_bwdEijbPv` | `:334-337` | **none** |
| 23 | `std::vector<std::pair<uint32_t,float>> sm107_fwd_profiles()` | `_ZN10cudnn_fmha18sm107_fwd_profilesEv` | `run_fmha_sm107.h:25` | `triangle_attention.py:91` → `ext.sm107a_profiles()` |
| 24 | `sm107_fwd_footprint_t sm107_fwd_footprint(uint32 B,I,H,D,S_qo,S_kv, bool fast, sm107_mask_mode_t mask_mode)` | `…19sm107_fwd_footprintEjjjjjjbNS_17sm107_mask_mode_tE` | `run_fmha_sm107.h:37-45` | **none** |
| 25 | `void zero_invalid_triangle_attention_rows_sm100(uint16_t* out, float* lse, float* max, const int* actual_s_kv, uint32 B,I,H,S,D, int64 out_stride_b,i,h,s, uint64 stats_row_elements, int64 len_stride_b,i, void* stream)` | `_ZN10cudnn_fmha42zero_invalid_triangle_attention_rows_sm100EPtPfS1_PKijjjjjllllmllPv` | `run_fmha_sm100.h:9-26` | `triangle_attention.py:1285` (guarded by `use_native_row_zeroing`, `:1278-1284`) |

Notes:
* The `*_for_dtype` family is the **portable C ABI**: identical shape to the templates but with
  `Datatype` + `void*` and explicit `uint64_t[5]` stride arrays. Nothing in the Python wheel
  calls them (`nm -D -u` on the ext `.so`: `grep -c for_dtype` → 0), so they are the surface a
  non-Python consumer (JAX / C++) would bind.
* `run_fmha_for_dtype` vs `run_fmha_sm100_for_dtype` differ in the *layout contract*: the generic
  one takes no strides, the sm100/sm120 ones take `qo_strides[5]`/`kv_strides[5]` **and** require
  `has_vectorizable_qkv_strides` to hold (`run_fmha_cudafree.h:219-223`).
* `needs_fp32_*` are pure predicates about the *current device* (they take `void* stream` only to
  query the device), used internally to decide buffer dtypes; Python re-derives the same answers
  inline (`triangle_attention.py:1045-1068`).
* `zero_invalid_triangle_attention_rows_sm100` takes `uint16_t*` (type-erased 16-bit) so it works
  for both fp16 and bf16 — matching the raw `Pt` in the mangled name.

---

### 3.9 `cudnn_fmha::sm120::dispatch` (21 symbols) + `fwd::sm120::kFwdPlans`

**No shipped header declares any of these** (`grep -rn "namespace sm120" cuequivariance_ops/` →
only binary hits). They are the SM120 plan-selection layer consumed by
`run_fmha_sm120` / `run_fmha_bwd_sm120` (inferred: they are the only `sm120`-named non-template
symbols, `select_plan`/`kFwdPlans` are plan-table machinery, and the ext `.so` never references
them directly), plus its tracing/formatting helpers.

| # | Demangled | Mangled (truncated) |
|---|---|---|
| 1 | `DispatchPlan select_plan(const DispatchProblem&)` | `_ZN10cudnn_fmha5sm1208dispatch11select_planERKNS1_15DispatchProblemE` |
| 2 | `MaskKind normalize_mask(bool, bool)` | `…14normalize_maskEbb` |
| 3 | `PlanDescriptor plan_descriptor(PlanId)` | `…15plan_descriptorENS1_6PlanIdE` |
| 4 | `TraceMode parse_trace_mode(std::string_view)` | `…16parse_trace_modeESt17basic_string_viewIcSt11char_traitsIcEE` |
| 5 | `PlanId parse_forced_plan(std::string_view)` | `…17parse_forced_planE…` |
| 6 | `void trace_dispatch_plan(const ProblemDesc&, const DispatchPlan&)` | `…19trace_dispatch_planERKNS1_11ProblemDescERKNS1_12DispatchPlanE` |
| 7 | `std::string format_dispatch_plan(const ProblemDesc&, const DispatchPlan&) [abi:cxx11]` | `…20format_dispatch_planB5cxx11ERKNS1_11ProblemDescERKNS1_12DispatchPlanE` |
| 8 | `DqMode frontend_bwd_dq_mode(uint32×6)` | `…20frontend_bwd_dq_modeEjjjjjj` |
| 9 | `bool has_vectorizable_strides(const int64_t*, uint32)` | `…24has_vectorizable_stridesEPKlj` |
| 10 | `bool has_canonical_row_major_strides(const int64_t*, uint32×5)` | `…31has_canonical_row_major_stridesEPKljjjjj` |
| 11 | `bool sequence_extents_fit_signed_int(uint32, uint32)` | `…31sequence_extents_fit_signed_intEjj` |
| 12 | `uint32 detail::dynamic_smem_footprint(const PlanDescriptor&)` | `…6detail22dynamic_smem_footprintERKNS1_14PlanDescriptorE` |
| 13 | `const char* plan_name(PlanId)` | `…9plan_nameENS1_6PlanIdE` |
| 14-20 | `const char* to_string(BoundsMode \| ElementKind \| MaskLoadPolicy \| Pass \| DqMode \| BiasMode \| MaskKind)` | `…9to_stringENS1_10BoundsModeE`, `…11ElementKindE`, `…14MaskLoadPolicyE`, `…4PassE`, `…6DqModeE`, `…8BiasModeE`, `…8MaskKindE` |
| 21 | `uint32 PlanDescriptor::dynamic_smem_bytes() const` | `_ZNK10cudnn_fmha5sm1208dispatch14PlanDescriptor18dynamic_smem_bytesEv` |

Data object: `cudnn_fmha::fwd::sm120::kFwdPlans` — type `u` (GNU unique global), **0xca8 = 3240
bytes** at `0x9114c80`, mangled `_ZN10cudnn_fmha3fwd5sm1209kFwdPlansE@@all`. It is the only
non-function, non-version symbol in the library (the forward plan catalogue).

Runtime knobs referenced by this layer, per `run_fmha_sm120.h:26-27`:
`CUEQ_TRIATTN_TRACE_DISPATCH=1` (print each selected plan once). The presence of
`parse_forced_plan` / `parse_trace_mode` implies a forced-plan env var and a trace-mode env var
as well (inferred from the function names; neither string is in a shipped header).

---

## 4. Headers ↔ `.so` reconciliation

### 4.1 Declared in a shipped header but **not** exported

| Symbol | Declared at | Status |
|---|---|---|
| `void cudnn_fmha::report_cuda_error(cudaError_t, const char*, int, const char*)` | `equivariance/utils.h:216` | absent from dynsym. Note `nm libcue_ops.so` → **no symbols** (`.symtab` stripped), so it is inlined/LTO'd or only an unexported local — unrecoverable from the binary |
| `kernelcatcher::tensor_product::tp_info<MathT>` | `common/common.hpp:23-35` | type only, no symbol |
| `kernelcatcher::tensor_product::ConnectionModeT` | `common/common.hpp:37-55` | enum, no symbol |
| `kernelcatcher::tensor_product::tp_data_sizes` | `equivariance/fused_tensor_product.cuh:18-27` | POD, no symbol |
| `kernelcatcher::symmetric_tensor_contraction::clebsch_gordan_tensor<DataT>` | `common/common.hpp:63-69` | **type only — no function, no symbol anywhere** |
| `kernelcatcher::batch_linear::{MatrixLayout, IndexOffset, GemvModeT, WeightSharedModeT, batch_linear_info<DataT>}` | `common/common.hpp:72-97` | **types only — no `batch_linear` function is exported** |
| `indexed_linear_fixed_workspace_size`, `indexed_linear_workspace_size_for_cub_temp` | `equivariance/indexed_linear.hh:25-33` | `inline` → no symbol (expected) |
| `cudnn_fmha::sm107_fwd_profile<HeadDim>`, `sm107_fwd_config`, `sm107_mask_config`, `sm107_query_rows_per_cta`, … | `equivariance/sm107_dispatch.h:66-312` | `constexpr` → no symbol (expected) |
| `grid_yz`, `folded_batch_grid`, `generic_offset_width`, `sm120_offset_width`, `transposed_row_strides` | `equivariance/utils.h:105-164` | `inline` → no symbol |
| `range_guard` ctor/dtor | `common/nvtx.hpp:22-27` | implicitly inline; only `push_range`/`pop_range` are exported |

### 4.2 Exported but **no shipped header declares it**

| Symbol | Why it matters |
|---|---|
| all 21 `cudnn_fmha::sm120::dispatch::*` (§3.9) | SM120 dispatch is a binary-only contract; a port cannot re-derive signatures from the wheel |
| `cudnn_fmha::fwd::sm120::kFwdPlans` (3240 B) | plan catalogue is binary data, not source |
| `kernelcatcher::utils::impl::generate_next_color` | NVTX colour helper, header missing |
| `run_indexed_linear_*`'s `compute_type` / `workspace_size` semantics | declared, but the *values* (cublas compute type enum) are not in any header |

### 4.3 Do the headers' guarantees hold?

| Header claim | Verified against `.so` |
|---|---|
| 5 fused-TP dtype combos (`:74/:94/:114/:134/:153` etc.) | yes, exactly 5 fwd + 5 bwd + 5 bwd_bwd |
| 4 `segmented_transpose` instantiations (`:25-38`) | yes, exactly 4 |
| `run_fmha` for `float/__half/__nv_bfloat16` (`:64/:82/:100`) | yes, 3 |
| `run_fmha_bwd` for the same 3 (`:118/:142/:166`) | yes, 3 |
| `run_fmha_sm100`/`bwd_sm100` for `__half/__nv_bfloat16` | yes, 2 + 2 |
| `run_fmha_sm107` bf16 only | yes, 1 |
| `run_fmha_sm120`/`bwd_sm120` for `__half/__nv_bfloat16` | yes, 2 + 2 |
| `CUEQUIVARIANCE_OPS_WITH_CUBLAS` warning ⇒ functions may be stubs | they are real `T` symbols here ⇒ cuBLAS was on at build time (inferred) |
| `fused_tensor_product_bwd_bwd` declared | yes, exported for all 5 combos |
| `batch_linear` / `symmetric_tensor_contraction` declared | **types only; zero exported functions** — these legacy families are dead in 0.14.0's `.so` |

`symmetric_tensor_contraction` on the Python side survives only as a **deprecated stub that
raises** `ImportError` (`deprecated.py:16-22`, exported at `__init__.py:18-24`, `:51`), and
`TensorProductUniform1d` / `TensorProductUniform4x1d` / `…3x1dIndexed` likewise point users at
`uniform_1d` / `indexed_linear` (`deprecated.py:25-78`). No C++ `symmetric_tensor_contraction`
or `batch_linear` code path exists in this wheel.

---

## 5. Porting-relevant invariants (all from the signatures above)

1. Almost every kernel entry ends with `void* stream` (a `cudaStream_t` passed as `void*`). The
   documented exceptions: `compile_uniform_1d_cuda` (no stream), `select_fmha_fwd_backend` and
   all `validate_fmha_*` (no stream), and the five `should_use_*` predicates, which put
   `void* stream` *before* the trailing `std::optional<std::vector<int>> device_cc`.
2. Streams are raw integer handles from Python: `torch.cuda.current_stream().cuda_stream`
   (`fused_tensor_product.py:261`, `segmented_transpose.py:26`, `indexed_linear.py:93`,
   `_sleep.py:29`, `triangle_attention.py:1055`, `uniform_1d.py:202`).
3. Error signalling is heterogeneous: `int` return (`uniform_1d` ×3, `indexed_linear` ×2,
   `triangle_mxfp8::run_forward`, `gpu_utilities` ×4), `int64_t` return
   (`compile_uniform_1d_cuda`), `size_t` return (the two `indexed_linear` size queries), `bool`
   return (predicates) vs `void` + throw (all `fused_tensor_product*`, `segmented_transpose`, all
   `cudnn_fmha::run_*`, all `validate_*`; `run_fmha_cudafree.h:93-105` are `void`).
4. Dtype is a **template** parameter for `kernelcatcher::tensor_product` and a **runtime enum**
   (`Datatype`) for `uniform_1d`, `indexed_linear`, and every `*_for_dtype`.
5. `bool` appears in C++ signatures (`transpose_B`, `input_contiguous_as_info`, `copy_before`,
   `use_tf32`, `fast`, `zero_init_dbias_dq_buf`) — ABI-visible as 1 byte with no extension.
6. `std::optional<std::vector<int>>` is passed **by value** in all five `should_use_*`
   predicates — a libstdc++-specific ABI dependency (the ext `.so` and `libcue_ops.so` must be
   built against the same `libstdc++`).
7. `std::string` / `std::vector` appear by `const&` in the `uniform_1d` and
   `generate_next_color` signatures — the only `libstdc++`-typed ABI in the whole surface.

---

## 6. Appendix A — compiler-generated / STL instantiations (11)

Listed so the 109-line count reconciles exactly. None is an API; all are `W` (weak).

| Mangled | Demangled |
|---|---|
| `_ZNSt12_Destroy_auxILb0EE9__destroyIPN13kernelcatcher12equivariance10uniform_1d11IndexBufferEEEvT_S7_` | `void std::_Destroy_aux<false>::__destroy<kernelcatcher::equivariance::uniform_1d::IndexBuffer*>(IndexBuffer*, IndexBuffer*)` |
| `_ZNSt12_Destroy_auxILb0EE9__destroyIPN13kernelcatcher12equivariance10uniform_1d7ProductEEEvT_S7_` | `void std::_Destroy_aux<false>::__destroy<…::Product*>(Product*, Product*)` |
| `_ZNSt6vectorIN13kernelcatcher5utils14BatchDimensionESaIS2_EE17_M_realloc_insertIJRKS2_EEEvN9__gnu_cxx17__normal_iteratorIPS2_S4_EEDpOT_` | `std::vector<BatchDimension>::_M_realloc_insert<const BatchDimension&>` |
| `_ZNSt6vectorIN13kernelcatcher5utils8DatatypeESaIS2_EE17_M_realloc_insertIJRKS2_EEEv…` | `std::vector<Datatype>::_M_realloc_insert<const Datatype&>` |
| `_ZNSt6vectorIS_IN13kernelcatcher5utils14BatchDimensionESaIS2_EESaIS4_EE17_M_realloc_insertIJRKS4_EEEv…` | `std::vector<std::vector<BatchDimension>>::_M_realloc_insert<const std::vector<BatchDimension>&>` |
| `_ZNSt6vectorIS_IN13kernelcatcher5utils14BatchDimensionESaIS2_EESaIS4_EED1Ev` | `std::vector<std::vector<BatchDimension>>::~vector()` (D1, complete object) |
| `…EED2Ev` | same, D2 (base object) |
| `_ZSt16__do_uninit_copyIN9__gnu_cxx17__normal_iteratorIPKSt6vectorIN13kernelcatcher5utils14BatchDimensionESaIS5_EES2_IS7_SaIS7_EEEEPS7_ET0_T_SF_SE_` | `std::__do_uninit_copy<__normal_iterator<const vector<BatchDimension>*, vector<vector<BatchDimension>>>, vector<BatchDimension>*>` |
| `_ZZN10cudnn_fmha14run_fmha_sm100I13__nv_bfloat16EE…ENKUlS3_E1_clIFvNS_32AttentionDescriptorWithHeadsPerKEN3tma11cudaTmaDescESF_SF_SF_SF_S7_S7_fS6_S6_PKcPKiEEEDaS3_` | `run_fmha_sm100<bf16>::{lambda(auto:1*)#3}::operator()<void(*)(AttentionDescriptorWithHeadsPerK, tma::cudaTmaDesc ×5, strides_t ×2, float, float*, float*, const char*, const int*)>` |
| `_ZZN10cudnn_fmha14run_fmha_sm100I6__halfEE…` | same lambda, `__half` specialisation |
| `_ZZNSt9once_flag18_Prepare_executionC4IZSt9call_onceIZN13kernelcatcher6device15fill_once_tableINS4_12properties_tELi64EE3getIRFS6_iEEES6_iOT_EUlvE_JEEvRS_SC_DpOT0_EUlvE_EERSB_ENUlvE_4_FUNEv` | `std::once_flag::_Prepare_execution::_Prepare_execution<…call_once(fill_once_table<device::properties_t,64>::get<…>)>` thunk |

Two entries deserve a port note:

* The two `_Destroy_aux<…>::__destroy<IndexBuffer*>` / `<Product*>` lines prove
  `uniform_1d::IndexBuffer` and `uniform_1d::Product` are **complete types in the .so**, even
  though no header exposes them — the uniform-1d IR is private to the implementation.
* `kernelcatcher::device::fill_once_table<properties_t, 64>` appears only through the `call_once`
  thunk: a 64-entry per-device property table initialised once per process. `fill_once_table` and
  `device::properties_t` have **no header and no other symbol** — an internal device-capability
  cache (inferred). This is the single most port-hostile internal: a non-CUDA backend must
  replace its notion of "device properties" wholesale.

---

## 7. Appendix B — symbols with no Python caller (46 of 97)

Arithmetic that closes: 97 real symbols = **43** with a direct Python call site + **8** called only
from inside the nanobind binding (no Python-visible name) + **46** with no caller at all.

**(a) 43 with a direct Python call site:** 19 `tensor_product`/`segmented_transpose`,
`run_uniform_1d_cpu` + `run_uniform_1d_cuda` (both behind `ext.uniform_1d.run`), 3
`indexed_linear`, `run_forward` (mxfp8), `run_sleep`, 15 `cudnn_fmha` template instantiations,
`sm107_fwd_profiles`, `zero_invalid_triangle_attention_rows_sm100`.

**(b) 8 binding-internal** (present as `U` in the ext `.so`, no Python name of their own):
`validate_fmha_fwd_params`, `validate_fmha_bwd_params`, `validate_fmha_extents`,
`should_use_sm100f_fwd`, `should_use_sm100f_bwd`, `should_use_sm120f_fwd`,
`should_use_sm120f_bwd`, `should_use_sm107a_fwd`.

**(c) 46 with no caller at all:**

| Symbol | Why unreachable |
|---|---|
| `compile_uniform_1d_cuda`, `execute_uniform_1d_cuda` | handle-based AOT pair; neither is `U` in the ext `.so` |
| `get_indexed_linear_cub_temp_bytes` | not `U` in the ext `.so` |
| `run_synchronize`, `record_event`, `event_elapsed` | only `run_sleep` is linked |
| `push_range`, `pop_range`, `utils::impl::generate_next_color` | internal NVTX |
| `run_fmha_for_dtype`, `run_fmha_bwd_for_dtype` | C ABI for non-Python consumers |
| `run_fmha_sm100_for_dtype`, `run_fmha_bwd_sm100_for_dtype` | same |
| `run_fmha_sm107_for_dtype` | same |
| `run_fmha_sm120_for_dtype`, `run_fmha_bwd_sm120_for_dtype` | same |
| `select_fmha_fwd_backend` | `U` in the ext `.so` and registered as `ext.select_fmha_fwd_backend`, but **no py file calls it** |
| `has_vectorizable_qkv_strides` | internal to the sm100/sm120 launchers |
| `needs_fp32_bias_fwd`, `needs_fp32_bias_bwd`, `needs_fp32_dq_bwd`, `needs_fp32_dbias_bwd` | internal (Python re-derives them at `triangle_attention.py:1045-1068`) |
| `is_rubin_without_sm107f_support` | Python re-implements it (`_sm107_guard.py:38-46`) |
| `sm107_fwd_footprint` | only `sm107_fwd_profiles` is exposed |
| all 21 `sm120::dispatch::*` | internal to `run_fmha_sm120*` |
| `fwd::sm120::kFwdPlans` (data object) | internal plan table |

Additionally **registered in nanobind but unused by this wheel's python**:
`ext.triangle_attention_bwd_sm100`, `ext.triangle_attention_bwd_sm120`,
`ext.make_clebsch_gordan_tensor_{fp16,fp32,fp64,bf16}` (confirmed unused by
`grep -rn 'make_clebsch_gordan_tensor' --include='*.py'` → no hits).

---

## 8. Appendix C — reference paths and reproduction commands

Absolute paths (read-only inputs):

```
ops wheel     /home/lyt/work/cueq/x/cuequivariance_ops_cu13-0.14.0-py3-none-manylinux_2_24_x86_64.manylinux_2_28_x86_64/
torch wheel   /home/lyt/work/cueq/x/cuequivariance_ops_torch_cu13-0.14.0-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64/
upstream      /home/lyt/work/cueq/ZW810E-CUEQ-KIT/src/upstream-0.14.0/          (python-only; ships no C++ sources)
lib cue ops   …/cuequivariance_ops/lib/libcue_ops.so
nanobind ext  …/cuequivariance_ops_torch/_ext/cuequivariance_ops_torch_ext.cpython-313-x86_64-linux-gnu.so   (184,439,680 B)
```

Reproduce every table above:

```sh
OPS=/home/lyt/work/cueq/x/cuequivariance_ops_cu13-0.14.0-py3-none-manylinux_2_24_x86_64.manylinux_2_28_x86_64
TOR=/home/lyt/work/cueq/x/cuequivariance_ops_torch_cu13-0.14.0-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64

# 1. full symbol dump (109 lines)
nm -D --defined-only $OPS/cuequivariance_ops/lib/libcue_ops.so \
  | sed 's/@@all//' | awk '{print $2"\t"$3}' | c++filt

# 2. version node evidence for the bare `all`
readelf -V $OPS/cuequivariance_ops/lib/libcue_ops.so | sed -n '/Version definition/,/Version needs/p'

# 3. what the nanobind layer actually links (52 undefined C++ entries)
nm -D -u $TOR/cuequivariance_ops_torch/_ext/cuequivariance_ops_torch_ext*.so \
  | grep -E 'kernelcatcher|cudnn_fmha' | sed 's/^ *U //;s/@all$//' | c++filt

# 4. the extension exports exactly two dynsyms
nm -D --defined-only $TOR/cuequivariance_ops_torch/_ext/cuequivariance_ops_torch_ext*.so

# 5. nanobind name table (enums / submodules / kwargs)
dd if=$TOR/cuequivariance_ops_torch/_ext/cuequivariance_ops_torch_ext*.so \
   bs=1 skip=15560000 count=90000 2>/dev/null | tr -c '[:print:]' '\n' \
   | grep -E '^[a-z_][a-z0-9_]*$' | sort -u
```

Note on `upstream-0.14.0`: it contains only `cuequivariance/`, `cuequivariance_jax/`,
`cuequivariance_torch/`, `docs/`, `skills/`, `LICENSES`, `README.md`, `CHANGELOG.md`, `VERSION` —
**no `.h/.hh/.cuh/.cu` files at all** (verified by `find`). The entire C++ surface documented here
exists only inside the binary wheel; the wheel's `cuequivariance_ops/{equivariance,common}/`
headers are the sole textual source, and they are incomplete (see §4.2).

# Part 1 - core tensor algebra ops

Scope: `fused_tensor_product` (incl. `FusedTensorProductOp3/Op4`, `tensor_product_info_as_ctype`,
`int_mappings_to_mode`), `segmented_transpose`, `indexed_linear`, `fused_layer_norm` /
`layer_norm_transpose`, `gated_gemm` / `fused_sigmoid_gated_dual_gemm`, `uniform_1d`,
`deprecated.py`, `tensorrt.py`, `onnx.py`, `_sleep.py`.

Source roots used throughout (abbreviated in citations):

| Alias | Path |
|---|---|
| `TW/` | `/home/lyt/work/cueq/x/cuequivariance_ops_torch_cu13-0.14.0-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64/cuequivariance_ops_torch/` |
| `OW/` | `/home/lyt/work/cueq/x/cuequivariance_ops_cu13-0.14.0-py3-none-manylinux_2_24_x86_64.manylinux_2_28_x86_64/cuequivariance_ops/` |
| `UP/` | `/home/lyt/work/cueq/ZW810E-CUEQ-KIT/src/upstream-0.14.0/` |

`OW/lib/libcue_ops.so` is the only binary that carries these kernels; symbol names below were read
with `nm -D --defined-only OW/lib/libcue_ops.so | c++filt`. The torch extension
`TW/_ext/cuequivariance_ops_torch_ext.cpython-313-x86_64-linux-gnu.so` is a **nanobind** module
(`TW/_ext/__init__.py` comment "light-weight wrapper", nanobind clean-up at exit); it binds the
`libcue_ops.so` symbols and is re-exported as `cuequivariance_ops_torch._ext` (aliased `ops` or
`ext` in the python files).

## 0. Conventions shared by every op in this family

### 0.1 Symbol resolution convention (`get_operator_from_module`)

`TW/utils.py:177-201`:

```python
def get_operator_from_module(module, operator_base_str, dtypes):
    def _get_dtype(dtype):
        if dtype is torch.float64: return "fp64"
        if dtype is torch.float32: return "fp32"
        if dtype is torch.float16: return "fp16"
        if dtype is torch.bfloat16: return "bf16"
        ...
    dtypes = [_get_dtype(dt) for dt in dtypes]
    return getattr(module, operator_base_str + "_" + "_".join(dtypes))
```

So a native op that is instantiated per dtype is exposed as
`ops.<base>_<d0>_<d1>_<d2>_<d3>_<d4>` (one `_`-joined token per template parameter, `fp64/fp32/fp16/bf16`),
and an unrecognised dtype raises `Exception("Unreconginzied torch data type.")` (typo in the original,
`TW/utils.py:198`). Any port must reproduce this name mangling or replace the call sites.

> Note on `strings`: short dtype tokens such as `fp32` do not appear as standalone literals in the
> `.so` because the linker merges them as suffixes of e.g. `cg_tensor_fp32`. Absence from
> `strings` output is therefore **not** evidence of absence of a binding name.

### 0.2 Operand layout convention

All native "segmented" ops (fused tensor product, segmented transpose, uniform 1d) address buffers as

```
operand :: [batch, stride]        # contiguous, dim0 = batch, dim1 = flattened segments
```

with `stride = sum over segments of (product of the segment's dims)`. Segments are laid out
back-to-back in increasing `offset`, offsets become the `path_offsets` / `segment_info` /
`buffer_num_segments` metadata. There is **no** per-segment stride array: a segment is a dense
row-major block of size `prod(dims)` inside the second axis.

`indexed_linear` instead uses `A :: [Z, u]` where `Z` is a *row* axis enumerated by an integer
`counts` vector, and `coefficient` scaling (`TW/indexed_linear.py:30-63`).

### 0.3 `math_dtype` / cg-value storage convention

Coefficient (Clebsch-Gordan) tensors are float (`float32` or `float64`) but are stored in module
buffers **bitcast to int** so that `module.to(dtype)` cannot round them
(`TW/fused_tensor_product.py:173-190`):

```python
if math_dtype == torch.float32:   int_type = torch.int32
elif math_dtype == torch.float64: int_type = torch.int64
...
self.register_buffer("path_cg_values", path_cg_values.to(dtype=math_dtype).view(dtype=int_type),
                     persistent=False)
```

`tensor_product_info_as_ctype` (`TW/fused_tensor_product.py:221-231`) views them back to float before
handing them to C++:

```python
float_type = torch.float32 if path_cg_values.dtype == torch.int32 else torch.float64
return ops.make_tensor_product_info(path_csr_offsets, path_offsets,
                                    path_cg_values.view(dtype=float_type))
```

This is why every serialised form of the op (ONNX attributes, TensorRT autotune) declares the cg
inputs as **int32** metadata (see §8.3, §9.3). Only `float32`/`float64` are legal `math_dtype`
(`TW/fused_tensor_product.py:178-184` raises `ValueError` otherwise).

### 0.4 Native dtype instantiation visible in `libcue_ops.so`

| Family | Instantiations (`DataA,DataB,DataW,DataOut,Math`) |
|---|---|
| `fused_tensor_product_fwd` | `<float,float,float,float,float>`, `<float,float,float,float,double>`, `<double,double,double,double,double>`, `<__half,__half,__half,__half,float>`, `<__nv_bfloat16,__nv_bfloat16,__nv_bfloat16,__nv_bfloat16,float>` |
| `fused_tensor_product_bwd` | same five |
| `fused_tensor_product_bwd_bwd` | same five |
| `segmented_transpose` | `float`, `double`, `__nv_bfloat16`, `__half` |
| `indexed_linear` | runtime `Datatype` dispatch (not templated at ABI level) |
| `uniform_1d` | runtime `Datatype` dispatch + runtime codegen |

Consequences (important for the port):

* All four data operands of a fused tensor product **must share one dtype**; there is no mixed
  `A=fp16, out=fp32` instantiation.
* fp16/bf16 **require** `math_dtype == float32`: `<bf16,bf16,bf16,bf16,double>` does not exist,
  so `FusedTensorProductOp3(..., math_dtype=torch.float64)` on bf16 inputs fails with
  `AttributeError` from `get_operator_from_module` *(inferred from the instantiation list)*.
* fp32 data supports both `math=fp32` (`fffff`) and `math=fp64` (`ffffd`).

---

## 1. `fused_tensor_product` (fused segmented tensor product)

### 1.1 Public surface

| Python entry point | Signature (verbatim, incl. defaults) | Location |
|---|---|---|
| `fused_tensor_product` | `(in0, in1, in2, tp_path_csr_offsets_fwd, tp_path_csr_offsets_dgrad_in0, tp_path_csr_offsets_dgrad_in1, tp_path_csr_offsets_dgrad_in2, tp_path_offsets_fwd, tp_path_offsets_dgrad_in0, tp_path_offsets_dgrad_in1, tp_path_offsets_dgrad_in2, tp_path_cg_values_fwd, tp_path_cg_values_dgrad_in0, tp_path_cg_values_dgrad_in1, tp_path_cg_values_dgrad_in2, connection_mode: int, output_stride: int) -> torch.Tensor` | `TW/fused_tensor_product.py:878-916` |
| `FusedTensorProductOp4.__init__` | `(self, operand_segment_modes: list[str], operand_segment_offsets: list[list[int]], operand_segment_shapes: list[list[list[int]]], path_indices: list[list[int]], path_coefficients: list[float], math_dtype: torch.dtype = torch.float32)` | `TW/fused_tensor_product.py:980-983` |
| `FusedTensorProductOp4.forward` | `(self, in0, in1, in2) -> torch.Tensor` | `TW/fused_tensor_product.py:1082-1086` |
| `FusedTensorProductOp3.__init__` | same six arguments/defaults as Op4 | `TW/fused_tensor_product.py:1194-1197` |
| `FusedTensorProductOp3.forward` | `(self, in0, in1) -> torch.Tensor` | `TW/fused_tensor_product.py:1281-1285` |
| `tensor_product_info_as_ctype` | `(path_csr_offsets: torch.Tensor, path_offsets: torch.Tensor, path_cg_values: torch.Tensor)` | `TW/fused_tensor_product.py:221-225` |
| `int_mappings_to_mode` | `dict[int, str]`, built at import | `TW/fused_tensor_product.py:49-55` |
| `mode_mappings_to_int` | `dict[str, int]`, built at import | `TW/fused_tensor_product.py:48` |
| `mode_is_op4` | `(mode: int) -> bool` (`return mode >= len(op3_mode_mappings)`) | `TW/fused_tensor_product.py:58-59` |

`__all__ = ["FusedTensorProductOp3", "FusedTensorProductOp4"]` at `TW/fused_tensor_product.py:1349`;
the module-level `fused_tensor_product`, `int_mappings_to_mode` and `tensor_product_info_as_ctype`
are re-exported from the package (`TW/__init__.py:26-32`, `TW/__init__.py:44-49`).
`fused_tensor_product` itself is a thin forwarder to
`torch.ops.cuequivariance.fused_tensor_product` (`TW/fused_tensor_product.py:912-916`).

Also present but not public: `sort_tensor_product_info_for_operand` (`:62`), `path_offsets_to_csr`
(`:74`), `make_tensor_product_info` (`:92`), `make_tensor_product_infos` (`:116`),
`TensorProductPathData` (`:162`), `update_batch_size` (`:199`), `get_batch_size` (`:213`).

### 1.2 Mode strings (the descriptor contract)

The operator is *not* described by shapes to the kernel: it is described by a **subscript mode
string**, exactly as used by `cue.SegmentedTensorProduct` subscripts
(`UP/cuequivariance/cuequivariance/segmented_polynomials/subscripts.py:19-24`: `_` is an alias for
`,`; the **last** operand is the output, an optional `+...` suffix names the coefficient modes).

Op3 modes (`TW/fused_tensor_product.py:36-41`) — 3 operands (2 inputs + output):

| mode string | enum name | operand modes (in0 / in1 / out) | `dims_dict` `(u_op_idx, v_op_idx)` | fusable source (`UP/.../segmented_polynomial_fused_tp.py:152-166`) |
|---|---|---|---|---|
| `u_u_u` | `UUU` | `u` / `u` / `u` | `(0, -1)` | yes |
| `u_v_uv` | `UVUV` | `u` / `v` / `uv` | `(0, 1)` | yes |
| `u_uv_v` | `UUVV` | `u` / `uv` / `v` | `(0, 2)` | yes |
| `u__u` | `U1U1` | `u` / *(scalar)* / `u` | `(0, 1)` | yes |
| `_v_v` | `1V1V` | *(scalar)* / `v` / `v` | `(0, 1)` | yes |

Op4 modes (`TW/fused_tensor_product.py:25-34`) — 4 operands (3 inputs + output):

| mode string | enum name | operand modes (in0 / in1 / in2 / out) | `dims_dict` `(u, v, w)` | fusable |
|---|---|---|---|---|
| `u__u_u` | `UVU` | `u` / *(scalar)* / `u` / `u` | `(0, 1, -1)` | yes (`u__u` family) |
| `u__uw_w` | `U1W` | `u` / *(scalar)* / `uw` / `w` | `(0, 1, 3)` | yes |
| `u__uv_v` | `U1W` | `u` / *(scalar)* / `uv` / `v` | `(0, 1, 3)` | — |
| `_v_vw_w` | `1VW` | *(scalar)* / `v` / `vw` / `w` | `(0, 1, 3)` | yes |
| `u_v_uv_u` | `UVU` | `u` / `v` / `uv` / `u` | `(0, 1, -1)` | yes |
| `u_v_uv_v` | `UVV` | `u` / `v` / `uv` / `v` | `(0, 1, -1)` | yes |
| `u_u_uw_w` | `UUW` | `u` / `u` / `uw` / `w` | `(0, -1, 3)` | yes |
| `u_v_uvw_w` | `UVW` | `u` / `v` / `uvw` / `w` | `(0, 1, 3)` | yes |

`dims_dict` is hard-coded in each class (`TW/fused_tensor_product.py:995-1004` for Op4,
`:1209-1214` for Op3) and encodes *which operand supplies the `u`/`v`/`w` dimension* used by the
kernel. `-1` means "this dimension is not carried by any single operand".

### 1.3 int ↔ enum mapping (`int_mappings_to_mode`) — non-contiguous by construction

```python
all_mode_mappings = {**op3_mode_mappings, **op4_mode_mappings}     # :45
mode_mappings_to_int = {}; int_mappings_to_mode = {}; int_mode = 0
for mode in all_mode_mappings.values():                            # :48-55
    mode_mappings_to_int[mode] = int_mode
    int_mappings_to_mode[int_mode] = mode
    int_mode += 1
```

Because op4 contains **duplicate enum names** (`UVU` twice, `U1W` twice), the loop burns index
slots for the duplicates and overwrites the forward map. The resulting tables are:

| int | `int_mappings_to_mode[int]` | `mode_mappings_to_int[name]` (final) |
|---|---|---|
| 0 | `UUU` | 0 |
| 1 | `UVUV` | 1 |
| 2 | `UUVV` | 2 |
| 3 | `U1U1` | 3 |
| 4 | `1V1V` | 4 |
| 5 | `UVU` | — (overwritten) |
| 6 | `U1W` | — (overwritten) |
| 7 | `U1W` | 7 |
| 8 | `1VW` | 8 |
| 9 | `UVU` | 9 |
| 10 | `UVV` | 10 |
| 11 | `UUW` | 11 |
| 12 | `UVW` | 12 |

`len(op3_mode_mappings) == 5`, so `mode_is_op4(mode)` is `mode >= 5` and all op4 ints are ≥ 5
(consistent). The `connection_mode` int is a **stable ABI value** — it is stored in ONNX/TRT
attributes (§8.3, §9.3), so a port must reproduce this exact table, not a re-numbering.

The C++ enum (`OW/common/common.hpp:34-51`) fixes the values:

```cpp
enum class ConnectionModeT : uint8_t {
  kUVW = 0,
  // UVW with U spherical harmonic
  k1VW,   // NOLINT
  // UVW with V spherical harmonic
  kU1W,   // NOLINT
  kUVU, kUVV, kUUW, kUUU,
  // FullTP, no weight
  kUVUV,
  // FullTP, U spherical harmonic
  k1V1V,
  // FullTP, V spherical harmonic
  kU1U1,
  // Linear
  kUUVV,
};
```

The C++ declaration order (0..10) is **not** the python int table (0..12) — python passes the python
int straight through `int_mappings_to_mode[...]` → `getattr(ops.ConnectionMode, name)`
(`TW/fused_tensor_product.py:271-272`), i.e. the string name is the ABI, the int is only a lookup key
inside python and inside the serialised graphs.

### 1.4 Path table and CSR construction

`FusedTensorProductOp3/Op4.__init__` converts the descriptor into a flat `path_offsets_and_dims`
IntTensor with **8 int32 columns per path**:

```
col:  0        1        2        3        4   5   6   7
     off0     off1     off2     off3      u   v   w  (-1)
```

* `off{i}` = `operand_segment_offsets[i][path_indices[i]]` (`TW/fused_tensor_product.py:1053-1065` for Op4,
  `:1255-1263` for Op3).
* `u,v,w` = `operand_segment_strides[u_op_idx][path_indices[u_op_idx]]` etc., i.e. the **flat segment
  size** (product of the segment dims) of the operand designated by `dims_dict`; `-1` when absent
  (`TW/fused_tensor_product.py:1036-1052`).
* Column 7 is always `-1` (unused/spare).
* `operand_segment_strides = [[math.prod(segment) for segment in op] for op in operand_segment_shapes]`
  (`:1027-1029`); `strides = [sum(op) for op in operand_segment_strides]` = the per-operand flat
  `stride` used for the output allocation (`:1031`).
* For Op3, column 2 (the in2 offset) is `-1` and the output offset lives in column 3
  (`TW/fused_tensor_product.py:1255-1263`).

`make_tensor_product_info(op_idx, op_stride, ...)` (`TW/fused_tensor_product.py:92-114`) then builds one
`(path_csr_offsets, path_offsets, path_cg_values)` triple **per operand**:

```python
path_offsets, path_cg_values = sort_tensor_product_info_for_operand(offsets, cg, op_idx)  # stable sort by col op_idx
diff = torch.diff(offsets[:, op_idx], n=1, append=torch.tensor([op_stride]))               # :78-82
path_csr_offsets = diff.nonzero().squeeze(1).to(torch.int32)
path_csr_offsets = torch.cat([tensor([0]), path_csr_offsets + 1])                          # :85-90
```

i.e. **CSR over target segments**: rows are sorted by the target operand's segment offset, paths whose
target offset is equal form one group, and `path_csr_offsets` holds the group end indices prefixed with
0, so group `g` spans rows `[csr[g], csr[g+1])`. `path_csr_offsets` therefore has
`num_target_segments + 1` entries (the C++ `tp_info` exposes `num_target_segments` —
`OW/common/common.hpp:24-26`; that the length is `num_target_segments+1` is *(inferred)* from the
construction, the C++ side is header-only).

Which info is built for which operand (`TW/fused_tensor_product.py:127-158`):

| strides length | `tp_infos[0]` (fwd) | `[1]` (dgrad in0) | `[2]` (dgrad in1) | `[3]` (dgrad in2) |
|---|---|---|---|---|
| 4 (op4) | target idx 3, stride `strides[3]` | idx 0, `strides[0]` | idx 1, `strides[1]` | idx 2, `strides[2]` |
| 3 (op3) | target idx 2, `strides[2]` | idx 0, `strides[0]` | idx 1, `strides[1]` | — |

For Op3 the *same tensor objects* are passed twice for `dgrad_in2` slots (see `forward`,
`TW/fused_tensor_product.py:1293-1305`: `self._tensor_product_info_bwd_dgrad_in1.path_csr_offsets` is
passed for both `dgrad_in1` and `dgrad_in2`) — harmless because `mode_is_op4` is false and the kernel
ignores the in2 info.

`TensorProductPathData` (`TW/fused_tensor_product.py:162-197`) simply holds the three tensors as
non-persistent buffers (so state-dict loading is unaffected) and refuses to be called.

### 1.5 `tp_info` ABI (native)

`OW/common/common.hpp:16-31`:

```cpp
template <typename MathT>
struct __attribute__((aligned(16))) tp_info {
  const int32_t* __restrict__ path_csr_offsets{nullptr};      // offsets into path_offsets_and_dims, per target
  const int32_t* __restrict__ path_offsets_and_dims{nullptr}; // sources of all paths + offset/dims
  const MathT*   __restrict__ path_cg_values{nullptr};        // one cg value per path
  int32_t num_target_segments{0};
  int32_t num_paths{0};
};
```

The nanobind object returned by `ops.make_tensor_product_info(...)` exposes exactly
`path_csr_offsets`, `path_offsets_and_dims`, `path_cg_values`, `num_paths`, `num_target_segments`
(string table of `TW/_ext/..._ext...so`, class `tp_info_fp32` / `tp_info_fp64`).

The kernel-side per-launch shape bundle is (`OW/equivariance/fused_tensor_product.cuh:17-26`):

```cpp
struct __attribute__((aligned(16))) tp_data_sizes {
  int64_t batch_size;
  bool shared_a; bool shared_b; bool shared_w;
  int32_t stride_a, stride_b, stride_w, stride_o;
};
```

`shared_{a,b,w}` are the "this operand has batch 1 and is broadcast" flags produced by
`get_batch_size` (§1.6); `stride_*` are the per-operand flat widths. A port must reproduce these
seven numbers plus the three `tp_info`s.

### 1.6 Shapes, dtypes, layout

| Item | Contract | Evidence |
|---|---|---|
| `in0/1/2` | 2-D `[B_i, stride_i]`, contiguous, `B_i ∈ {1, B}` | `TW/fused_tensor_product.py:199-219` (`torch._assert(t.dim() == 2, "expect 2-d tensors")`) |
| batch resolution | first non-1 batch wins, all others must match; `shape[1]==0` → treated as "unused" | `:199-211`, error text `"mismatch in batch size"` |
| `out` | `[B, output_stride]`, `dtype=in0.dtype`, freshly allocated (`torch.empty`) | `:260`, fake impl `:517` |
| dtypes | all four operands identical: fp32, fp64, fp16, bf16 | §0.4 |
| `tp_path_csr_offsets_*` | int32, 1-D, length `num_target_segments+1` | `:78-90`, `OW/common/common.hpp:18` |
| `tp_path_offsets_*` | int32, 2-D `[num_paths, 8]` | `:92-114` |
| `tp_path_cg_values_*` | int32/int64 bitcast of fp32/fp64, 1-D `[num_paths * u*v*w]` | §0.3 |
| `connection_mode` | int, see §1.3 | `:271-272` |
| `output_stride` | int = total flat size of the output operand | `:1070` (`self.stride_out = strides[-1]`) |
| contiguity | kernel takes raw pointers, no strides; caller must pass contiguous tensors | native signature takes `DataT*` only (`OW/equivariance/fused_tensor_product.cuh:29-32`) |

`FusedTensorProductOp3.forward` allocates a **dummy** `torch.empty((0,0))` for `in2` instead of `None`
"not using None for ONNX/TRT exportability" (`TW/fused_tensor_product.py:1286-1293`); `get_batch_size`
skips operands with `shape[1] == 0`, so the dummy is inert.

Broadcast rule (`update_batch_size`, `TW/fused_tensor_product.py:199-211`) is where
`shared_a/shared_b/shared_w` come from: an operand with `shape[0] == 1` is shared and its segment is
*the same for every batch row*.

### 1.7 Exact math

Notation: `p` ranges over paths `0..P-1`; for path `p` let
`(o0,o1,o2,o3,u_p,v_p,w_p) = path_offsets_and_dims[p, 0:7]`, and `c_p = path_cg_values[p·u_p·v_p·w_p ...]`
be the path's coefficient block, a dense row-major block of shape `(u_p, v_p, w_p)` *(inferred: the
coefficient block is contiguous per path because `np.stack(paths)` is row-major and
`stacked_coefficients` is passed straight through — `UP/.../segmented_tensor_product.py:312-326`,
`UP/.../segmented_polynomial_fused_tp.py:37-43`)*.

**Generic contraction (all 11 modes).** Group the paths by target segment (`path_csr_offsets`). For
each path, with `iu ∈ [0,u_p)`, `iv ∈ [0,v_p)`, `iw ∈ [0,w_p)`:

```
out[b, o3 + F_out(iu,iv,iw)] += Σ_{iu,iv,iw}  c_p[iu,iv,iw]
                              · X0[b0, o0 + F0(iu,iv,iw)]
                              · X1[b1, o1 + F1(iu,iv,iw)]
                              · X2[b2, o2 + F2(iu,iv,iw)]
```

where `F_k` is the flat offset implied by the modes that operand `k` carries (row-major over the
operand's own mode order) and `b_k = 0` if that operand is shared, else `b`. Concretely, for the most
important modes:

* `UUU` (`u_u_u`, op3): `out[b, o2 + iw] += Σ_{iu,iv} c_p[iu,iv,iw] · X0[b,o0+iu] · X1[b,o1+iv]`
  (here `u_p=v_p=` the input segment size and `w_p=` the output segment size; all three come from the
  per-path strides, and column 6 is `-1` only when `dims_dict` says `w` is absent — the kernel derives
  the third index range from the output segment).
* `UVUV` (`u_v_uv`, op3, "FullTP, no weight"): `c_p` is a **scalar** (no coefficient modes) and
  `out[b, o2 + iu·v_p + iv] += c_p · X0[b,o0+iu] · X1[b,o1+iv]` — i.e. an outer product with the output
  segment flat-ordered `(u,v)`.
* `UUVV` (`u_uv_v`, op3): `out[b, o2 + iv] += Σ_{iu} c_p[iu,iv] · X0[b,o0+iu] · X1[b,o1 + iu·v_p + iv]`.
* `U1U1` / `1V1V` (op3): one of the inputs is a scalar (segment size 1) → a pure scaled copy/shift.
* `UVW` (`u_v_uvw_w`, op4): the "weight" operand carries all three modes, so
  `out[b, o3+iw] += Σ_{iu,iv} c_p[iu,iv,iw] · X0[b,o0+iu] · X1[b,o1+iv] · X2[b,o2 + (iu·v_p + iv)·w_p + iw]`.
* `UUW` (`u_u_uw_w`, op4): `out[b, o3+iw] += Σ_{iu} c_p[iu,iw] · X0[b,o0+iu] · X1[b,o1+iu] · X2[b,o2+iu·w_p+iw]`.

The CG tensor is therefore *the coefficient block itself* when the descriptor uses a `+uvw`-style
coefficient subscript (as `cue.descriptors.fully_connected_tensor_product` does:
`cue.SegmentedTensorProduct.from_subscripts("uvw,iu,jv,kw+ijk")`,
`UP/cuequivariance/cuequivariance/group_theory/descriptors/irreps_tp.py:24`), and is a scalar
(1.0 by default) when the path has no `+` coefficient subscript (e.g. `"u_v_uv"`). **No normalisation
other than the path coefficient is applied**; the Clebsch-Gordan normalisation convention lives in the
descriptor builder, not in the kernel.

Accumulation semantics: the native kernel writes (does not accumulate into) an `[B, stride_o]` buffer
(`torch.empty`, `TW/fused_tensor_product.py:260`), and the higher-level `SegmentedPolynomialFusedTP`
adds the per-operation results into the real output buffers, optionally with `scatter_add_` for
indexed outputs (`UP/.../segmented_polynomial_fused_tp.py:243-263`). A port must reproduce "one dense
output per operation, summed by the caller".

### 1.8 Native symbol and call path

| Layer | Detail | Evidence |
|---|---|---|
| python wrapper | `fused_tensor_product(...)` → `torch.ops.cuequivariance.fused_tensor_product(...)` | `TW/fused_tensor_product.py:912-916` |
| Torch custom op (fwd) | `cuequivariance::fused_tensor_product`, `device_types="cuda"` | `TW/fused_tensor_product.py:234-289` |
| fwd native call | `fwd_fun(out, in0, in1, in2, ConnectionMode.<name>, tp_info_fwd, stream_id=stream)` | `TW/fused_tensor_product.py:263-289` |
| native symbol | `kernelcatcher::tensor_product::fused_tensor_product_fwd<DataA,DataB,DataW,DataOut,MathT>(DataOutT* out, const DataAT* in_a, const DataBT* in_b, const DataWeightT* weight, ConnectionModeT mode, const tp_info<MathT>& info, const tp_data_sizes& sizes, cudaStream_t stream)` | `OW/equivariance/fused_tensor_product.cuh:29-35` |
| nanobind arg order (fwd) | `(out, in_a, in_b, in_w, connection_mode, path_info, stream_id) -> None` | binding signature string `({object}×4, {%}, {%}, {int}) -> None` in `TW/_ext/...so` |
| Torch custom op (bwd) | `cuequivariance::fused_tensor_product_bwd` | `TW/fused_tensor_product.py:296-388` |
| bwd native symbol | `fused_tensor_product_bwd(grad_in_a, grad_in_b, grad_weight, grad_out, in_a, in_b, weight, mode, info_bwd_dgrad_a, info_bwd_dgrad_b, info_bwd_dgrad_w, sizes, stream)` | `OW/equivariance/fused_tensor_product.cuh:37-47` |
| bwd arg order | `(grad_in0, grad_in1, grad_in2, grad_out, in0, in1, in2, mode, info_dgrad0, info_dgrad1, info_dgrad2, stream_id)` | `TW/fused_tensor_product.py:365-378` |
| Torch custom op (double-bwd) | `cuequivariance::fused_tensor_product_bwd_bwd` | `TW/fused_tensor_product.py:391-493` |
| double-bwd symbol | `fused_tensor_product_bwd_bwd(grad_in_a, grad_in_b, grad_weight, grad_grad_out, grad_grad_in_a, grad_grad_in_b, grad_grad_weight, grad_out, in_a, in_b, weight, mode, info_fwd, info_dgrad_a, info_dgrad_b, info_dgrad_w, sizes, stream)` | `OW/equivariance/fused_tensor_product.cuh:49-64` |
| autograd wiring | `register_autograd` for fwd→bwd and bwd→bwd_bwd | `TW/fused_tensor_product.py:865-876` |
| pure python pieces | descriptor → path table, CSR construction, buffer bitcast, batch resolution | §1.4, §1.6 |
| Triton | none | grep: no `triton` import in the file |

There is **no** Triton and **no** CuTe/CUTLASS involvement in this op: the header declares plain
templated functions taking raw pointers + `cudaStream_t` (`OW/equivariance/fused_tensor_product.cuh`,
297 lines, declarations + `extern template` only).

Gradient rules (autograd, `TW/fused_tensor_product.py:782-863`): the bwd op returns grads only for the
operands whose `ctx.needs_input_grad` is true, in the order `(in0, in1, in2)` and, for
`needs_grad_in2`, only when `mode_is_op4(ctx.connection_mode)`
(`needs_grad_in2 = ctx.needs_input_grad[2] and mode_is_op4(ctx.connection_mode)`, `:801-803`). The
double-backward always allocates `grad_grad_out` ("can't be None due to PyTorch limitations",
`:422-423`) and returns `[grad_grad_out, (grad_in0), (grad_in1), (grad_in2)]`.

### 1.9 Backend selection / gates

There is exactly one device gate in this op, and it is a *build* check, not an arch dispatch:

```python
# TW/fused_tensor_product.py:258, 323, 421
_require_rubin_build(in0.device)
```

```python
# TW/_sm107_guard.py:27-38
def _require_rubin_build(device) -> None:
    if not _is_cuda_device(device): return
    if _get_device_cc(device) == [10, 7] and not _HAS_SM107:
        raise RuntimeError("Detected a Rubin (sm_107) GPU, but this build has no sm_107 kernels. ...")
```

`_HAS_SM107 = ops.has_sm107_support()` (`TW/_sm107_guard.py:15`). So: no sm90/sm100/sm103/sm120 checks,
no shape-dependent dispatch, no dtype-dependent dispatch beyond the instantiation lookup (§0.4),
no bias argument at all. The op is a single kernel family.

Serialisation-side gates do exist and are stricter than the eager path:

| Backend | dtype combos offered | Evidence |
|---|---|---|
| TensorRT plugin | FP16 or FP32 data + INT32 metadata only | `TW/tensorrt.py:687-717` (`fp16.pos([0,1,2,15],"FP16"); fp16.pos(range(3,15),"INT32")`) |
| ONNX-RT custom op | fp32 registration and fp16 registration (two `@onnx_op` for the same op type) | `TW/onnx.py:376-433` |
| ONNX script | data `FLOAT`, csr/offsets `INT64`, cg `FLOAT` annotations | `TW/onnx.py:233-272` |

Note the ONNX-script annotations (`INT64` for `tp_path_csr_offsets_*`) disagree with the actual int32
tensors and with the TRT side (`INT32`); the onnxscript function is polymorphic and the ORT runtime
registration declares `dt_int32` (`TW/onnx.py:395-419`), so int32 is authoritative.

### 1.10 Portability flag

**`portable`** — the whole op is index arithmetic plus multiply-add over indptr-driven loops with a
typed raw-pointer ABI (`tp_info` + `tp_data_sizes`), no PTX/TMA/warp-specialisation appears in the
exposed contract, so it can be re-expressed with an index-driven loop nest (or a segmented GEMM) on the
NPU; only *performance* requires a tiled/tensor-core kernel.

---

## 2. `segmented_transpose`

### 2.1 Public surface

| Entry point | Signature | Location |
|---|---|---|
| `segmented_transpose` | `(tensor: torch.Tensor, segment_info: torch.Tensor, input_contiguous_as_info: bool) -> torch.Tensor` | `TW/segmented_transpose.py:67-74` |
| custom op | `cuequivariance::segmented_transpose`, `device_types="cuda"` | `TW/segmented_transpose.py:16-37` |
| fake | returns `torch.empty_like(tensor)` | `TW/segmented_transpose.py:39-43` |
| backward | `segmented_transpose_bwd` + `transpose_segment_setup_context` | `TW/segmented_transpose.py:46-64` |

The whole python file is 77 lines; it is a pure pass-through to the extension.

### 2.2 `segment_info` ABI (the segment table)

`segment_info` is an **int32 tensor of shape `[num_segments, 4]`**, one row per segment
`(offset, u, v, -1)`. The authoritative producer is
`UP/cuequivariance_torch/cuequivariance_torch/primitives/transpose.py:127-138`:

```python
def _transpose_info(segments, device):
    info = []
    offset = 0
    is_trivial = True
    for u, v in segments:
        info.append([offset, u, v, -1])
        offset += u * v
        is_trivial = is_trivial and (u == 1 or v == 1)
    if is_trivial: return None
    return torch.IntTensor(info).to(device=device)
```

So `offset` is the running prefix sum of `u*v` inside the second axis, `num_segments = info.shape[0]`,
and the fourth column is a padding `-1` (the native signature only ever consumes the first three —
`OW/equivariance/segmented_transpose.cuh:13-20` takes `const int32_t* segment_info` plus
`num_segments`, `batch_size`, `stride`). When every segment has `u == 1` or `v == 1` the caller uses
`torch.nn.Identity` instead (`transpose.py:120-125`), because the permutation is then trivial.

### 2.3 Exact math (per-segment 2-D transpose)

Authoritative fallback implementation (`UP/.../primitives/transpose.py:95-117`), which is what the
kernel must equal:

```python
for sl, (u, v) in zip(source.segment_slices(), source.segments):
    x[..., sl].reshape(x.shape[:-1] + (u, v)).transpose(-2, -1).reshape(x.shape[:-1] + (v * u,))
# concatenated along the last axis
```

Therefore, with `input_contiguous_as_info = True`:

```
out[b, off + j·u + i] = in[b, off + i·v + j]      i ∈ [0,u), j ∈ [0,v)
```

i.e. **inside every segment the last two dims `[u, v]` are swapped to `[v, u]`**; segments keep their
place (the offsets are identical between input and output, only the intra-segment order changes), the
batch axis is untouched. Total flat size and dtype are preserved (`torch.empty_like(tensor)`,
`TW/segmented_transpose.py:25`).

CSR formulation (the form a port should implement):

```
out[b, off_s + j·u_s + i] = in[b, off_s + i·v_s + j]        for each segment s
out[b, off_s + i·v_s + j] = in[b, off_s + j·u_s + i]        when input_contiguous_as_info is False
```

(both directions are the same permutation applied to transposed segment dims; see §2.4).

### 2.4 Direction (`input_contiguous_as_info`) and backward

The flag names which layout the **input** is already in: `True` = input contiguous "as described by
info", i.e. each segment is a row-major `[u, v]` block. This is consistent with the only in-tree caller
passing `True` for `mul_ir → ir_mul` and `[(ir.dim, mul)]` segments
(`UP/.../primitives/transpose.py:47-58` and `:169-183`).

The backward is the *same op* with the flag inverted (`TW/segmented_transpose.py:52-58`):

```python
grad_tensor = torch.ops.cuequivariance.segmented_transpose(
    grad_output, segment_info, (not ctx.input_contiguous_as_info))
```

which is exactly the adjoint of a permutation (`P⁻¹ = Pᵀ`), and confirms the flag is a direction bit,
not a layout hint. `trivial` segments (`u==1 or v==1`) are the identity in both directions.

### 2.5 Shapes, dtypes, layout

| Item | Contract | Evidence |
|---|---|---|
| `tensor` | 2-D `[batch, stride]`, contiguous; `detach().contiguous()` applied | `TW/segmented_transpose.py:26-27` |
| `segment_info` | int32 `[num_segments, 4]`, `.detach().contiguous()` | `:24` |
| output | `torch.empty_like(tensor)` — same shape/dtype | `:25` |
| `batch_size` / `stride` | taken from `tensor` inside the binding (the python call passes no such args) | binding signature `({object},{object},{object},{bool},{int}) -> None`; native wants `num_segments, batch_size, stride` (`OW/.../segmented_transpose.cuh:13-20`) — *derivation inside the binding is (inferred)* |
| dtypes | float32, float64, float16, bfloat16 | §0.4 |
| runtime validation | binding raises on a non-2-D output / wrong sizes ("Received invalid output, expected dimension to be 2, but received ", "Received invalid size of tensor, expected [") | strings in `TW/_ext/...so` |

### 2.6 Native symbol and call path

| Layer | Detail |
|---|---|
| python → ext | `ops.segmented_transpose(tensor_transpose, tensor, segment_info, input_contiguous_as_info, stream)` — `TW/segmented_transpose.py:28-34` |
| native symbol | `template <typename DataT> void kernelcatcher::tensor_product::segmented_transpose(DataT* out, const DataT* tensor, const int32_t* segment_info, int32_t num_segments, int64_t batch_size, int64_t stride, bool input_contiguous_as_info, cudaStream_t stream)` — `OW/equivariance/segmented_transpose.cuh:13-20` (4 `extern template` instantiations at `:22-38`) |
| mangled names | `_ZN13kernelcatcher14tensor_product19segmented_transposeIfEEvPT_PKS2_PKiillbP11CUstream_st` (+ `IdE`, `I13__nv_bfloat16E`, `I6__halfE`) |
| autograd | `torch.library.register_autograd("cuequivariance::segmented_transpose", segmented_transpose_bwd, ...)` — `TW/segmented_transpose.py:60-64` |

### 2.7 Backend selection / gates

None in python. The only "gate" is the trivially-degenerate-segment short-circuit in the *caller*
(`transpose.py:120-125`). TensorRT declares FP16/FP32 + INT32 metadata only
(`TW/tensorrt.py:141-156`); the ONNX runtime registration is fp32 + fp16
(`TW/onnx.py:436-462`), attribute `contiguous` (`TW/onnx.py:220-231`).

### 2.8 Portability flag

**`portable`** — a pure gather/scatter permutation with a tiny CSR-ish segment table, trivially
expressible with per-segment `transpose` + `cat` (the in-tree FX fallback is exactly that).

---

## 3. `indexed_linear`

### 3.1 Public surface

| Entry point | Signature (verbatim) | Location |
|---|---|---|
| `indexed_linear_B` | `(ptr_A: torch.Tensor, ptr_B: torch.Tensor, counts: torch.Tensor, transpose_B: bool, Z: int, C: int, u: int, v: int, coefficient: float, workspace: Optional[torch.Tensor] = None) -> torch.Tensor` | `TW/indexed_linear.py:25-37` |
| `indexed_linear_C` | `(ptr_A: torch.Tensor, ptr_B: torch.Tensor, counts: torch.Tensor, Z: int, C: int, u: int, v: int, coefficient: float, workspace: Optional[torch.Tensor] = None) -> torch.Tensor` | `TW/indexed_linear.py:99-111` |
| `indexed_linear` (dispatcher) | `(A, B, counts, u: int, v: int, C: int, Z: int, subscripts: tuple[str, str, str], coefficient: float) -> torch.Tensor` | `TW/indexed_linear.py:206-217` |
| `_get_workspace` | `(counts: torch.Tensor, device: torch.device) -> torch.Tensor` | `TW/indexed_linear.py:19-22` |
| custom ops | `cuequivariance::indexed_linear_B` / `::indexed_linear_C`, `device_types="cuda"` | `TW/indexed_linear.py:167-204` |

Exported as `indexed_linear` from the package (`TW/__init__.py:35-37`, `:56`); `indexed_linear_B`,
`indexed_linear_C` are **not** exported (no `__all__` in the module, but `__init__` imports only the
dispatcher).

### 3.2 `counts` semantics (segment CSR)

`counts` is a 1-D int tensor of length `C`; `counts[c]` is the number of *rows* `z` belonging to
segment `c`, and `Σ_c counts[c] == Z`. Segment membership is the cumulative sum of `counts`, i.e. the
rows of `A`/`B` are already **sorted by segment** (there is no indirection array; the "index" is the
position in the row axis). Evidence: the header comments fix the operand shapes
(`OW/equivariance/indexed_linear.hh:44-53`):

```cpp
int run_indexed_linear_B(  // ptr_A  Zu
                           // ptr_B  Cuv or Cvu
                           // ptr_C  Zv
  bool transpose_B, KC_INDEXED_LINEAR_DECL_ARGUMENTS);

int run_indexed_linear_C(  // ptr_A  Zu
                           // ptr_B  Zv
                           // ptr_C  Cuv
  KC_INDEXED_LINEAR_DECL_ARGUMENTS);
```

and `KC_INDEXED_LINEAR_DECL_ARGUMENTS` is
`(ptr_A, ptr_B, counts, ptr_C, dtype_A, dtype_B, dtype_D, Z, C, u, v, coefficient, compute_type, workspace, workspace_size, stream)`
(`OW/equivariance/indexed_linear.hh:36-39`). The python side never validates `Σ counts == Z`
(grep: only ndim asserts at `TW/indexed_linear.py:71-75` and `:143-147`), so a mismatch is undefined
behaviour.

### 3.3 Exact math

With `c(z)` = the segment of row `z` (the CSR lookup implied by `counts`), and `γ = coefficient`:

**`indexed_linear_B`** — `(Z,u) × (C,u,v) → (Z,v)` (`transpose_B=False`):

```
out[z, iv] = γ · Σ_{iu=0}^{u-1} A[z, iu] · B[c(z), iu, iv]
```

with `transpose_B=True` (`B` is `(C,v,u)`):

```
out[z, iv] = γ · Σ_{iu=0}^{u-1} A[z, iu] · B[c(z), iv, iu]
```

i.e. a **block-diagonal / segmented GEMM**: every row uses the weight matrix of its own segment, the
segment membership being a contiguous row range.

**`indexed_linear_C`** — `(Z,u) × (Z,v) → (C,u,v)`:

```
out[c, iu, iv] = γ · Σ_{z : c(z) = c} A[z, iu] · B[z, iv]
```

i.e. a **segmented accumulation of outer products** (a "scatter-add einsum" `zu,zv->cuv`); segments
with `counts[c] == 0` stay zero.

Zero-initialisation: both wrappers allocate with `torch.zeros`
(`TW/indexed_linear.py:70`, `:141`), *not* `empty`, because `indexed_linear_C` accumulates. The
coefficient is applied inside the kernel (`double coefficient` argument,
`OW/equivariance/indexed_linear.hh:37`), not post-hoc.

### 3.4 dtype support and the cuBLAS dependency

* dtypes are passed as runtime `Datatype` enums (`dtype_A`, `dtype_B`, `dtype_D`), plus an
  `int compute_type` (`OW/equivariance/indexed_linear.hh:36-39`), i.e. **mixed dtype A/B/D is allowed**
  by the ABI (no python-side restriction; `out` takes `ptr_A.dtype`,
  `TW/indexed_linear.py:70`/`:141`).
* the implementation is cuBLAS-based: the header emits a `#pragma message` unless
  `CUEQUIVARIANCE_OPS_WITH_CUBLAS=1`, and says "When cuBLAS is disabled, indexed_linear functions will
  return error codes" (`OW/equivariance/indexed_linear.hh:13-17`). The binding raises on a nonzero
  return: error strings `"indexed_linear_B failed with error code: "` /
  `"indexed_linear_C failed with error code: "` in `TW/_ext/...so`.
* `compute_type` is not exposed from python — the wrapper passes only the ten scalars listed in §3.1,
  so the binding supplies `compute_type` *(inferred)*; the same applies to `workspace_size`
  (the python passes the workspace *tensor*, `TW/indexed_linear.py:81-95`).

### 3.5 Workspace

```python
def _get_workspace(counts, device):
    workspace_size = ops.indexed_linear_workspace_size(counts.numel())      # TW/indexed_linear.py:20
    return torch.empty((workspace_size,), dtype=torch.uint8, device=device) # :21
```

The C++ sizing rule (`OW/equivariance/indexed_linear.hh:22-33`):

```cpp
inline constexpr size_t kIndexedLinearCubTempAlignment     = 256;
inline constexpr size_t kIndexedLinearCubTempFallbackBytes = 1024;
inline size_t indexed_linear_fixed_workspace_size(int C) { return C * (3*sizeof(void*) + sizeof(int)); }
inline size_t indexed_linear_workspace_size_for_cub_temp(int C, size_t cub_temp_bytes)
{ return indexed_linear_fixed_workspace_size(C) + cub_temp_bytes + kIndexedLinearCubTempAlignment; }
```
with `get_indexed_linear_cub_temp_bytes(int C, void* stream)` / `get_indexed_linear_workspace_size(int C, void* stream)`
(`:35-36`) doing the cuBLAS query at runtime. So the workspace is `C`-proportional metadata + the
cuBLAS temp buffer + 256 B alignment. Binding string `"indexed_linear workspace size requires C to fit
in int"` guards the `int` cast. A port can drop the cuBLAS temp part if it does not use cuBLASLt.

### 3.6 Backward

Registered via `register_autograd` for both ops (`TW/indexed_linear.py:369-379`), using
`_setup_context_base(ctx, inputs, 2)` → only `A` (index 0) and `B` (index 1) are differentiable
(`:294-300`, `:336-339`, `:363-366`).

| Forward | dA | dB | Evidence |
|---|---|---|---|
| `B: C[Zv] = A[Zu] @ B[Cuv]` | `indexed_linear_B(grad, B, counts, not transpose_B, Z, C, v, u, γ)` | `indexed_linear_C(A, grad, counts, Z, C, u, v, γ)` | `TW/indexed_linear.py:303-335` |
| `B` with `transpose_B=True` (`B` is `Cvu`) | same, flag flipped | `indexed_linear_C(grad, A, counts, Z, C, v, u, γ)` | same, `:318-329` |
| `C: D[Cuv] = A[Zu] ⊗ B[Zv]` | `indexed_linear_B(B, grad, counts, True, Z, C, v, u, γ)` | `indexed_linear_B(A, grad, counts, False, Z, C, u, v, γ)` | `:341-361` |

All four are the same two kernels with `u`/`v` and `transpose_B` permuted — no separate backward
kernel exists.

### 3.7 Subscript dispatcher (`indexed_linear`)

`TW/indexed_linear.py:229-291` normalises the JAX-style `subscripts` triple (`("u","uv","v")` etc.) into
one of the two kernels, by pre-swapping `u↔v` and/or `A↔B`:

```python
swap_A_B = subscripts in [("u","v","vu"), ("uv","v","u"), ("vu","v","u"),
                          ("v","u","uv"), ("uv","u","v"), ("vu","u","v")]   # :237-244
swap_u_v = subscripts in [("u","v","vu"), ("uv","v","u"), ("vu","v","u"),
                          ("v","uv","u"), ("v","vu","u"), ("v","u","vu")]   # :245-252
if swap_u_v: subscripts = tuple(s.translate(str.maketrans("uv","vu")) for s in subscripts); u, v = v, u
if swap_A_B: subscripts = (subscripts[1], subscripts[0], subscripts[2]); A, B = B, A
...
if subscripts == ("u","v","uv"):            # → indexed_linear_C
elif subscripts in [("u","uv","v"), ("u","vu","v")]:   # → indexed_linear_B, transpose_B = (subscripts==("u","vu","v"))
else: raise ValueError(f"Invalid subscripts: {original_subscripts}.")
```

Note `swap_u_v` translates `u→v, v→u` **simultaneously** (`str.maketrans`), so multi-letter
subscripts like `"uv"` become `"vu"` correctly.

### 3.8 Backend selection / gates

* `_require_rubin_build(ptr_A.device)` in both wrappers (`TW/indexed_linear.py:68`, `:139`).
* cuBLAS build gate (§3.4).
* no shape gate in python; tile/extent limits are cuBLAS's.
* no Triton, no TensorRT/ONNX plugin for this op (not in `op_table`, `TW/onnx.py:273-283`).

### 3.9 Portability flag

**`needs BLAS`** — the op is literally a batched/segmented GEMM delegated to cuBLAS(Lt) with a cuBLAS
workspace (`OW/equivariance/indexed_linear.hh:13-17`, `:22-36`); on the NPU it should lower to the
platform GEMM (or a small custom segmented-GEMM) rather than be re-derived element-by-element.

---

## 4. `fused_layer_norm` / `layer_norm_transpose`

Pure Triton: `TW/fused_layer_norm_torch.py` (558 lines) imports the kernels from
`OW/triton/fused_layer_norm_triton.py` (560 lines). There is **no** native symbol and no `libcue_ops`
kernel for it (the extension is not even imported by this file).

### 4.1 Public surface

| Entry point | Signature (verbatim) | Location |
|---|---|---|
| `layer_norm_transpose` | `(x, w, b, eps=1e-5, elementwise_affine=True, layout: str = "nd->nd")` | `TW/fused_layer_norm_torch.py:406-408` |
| `layer_norm_transpose_into` | `(x, w, b, out, *, eps: float = 1e-5, layout: str = "bnd->bnd") -> torch.Tensor` | `TW/fused_layer_norm_torch.py:196-203` |
| custom op (fwd) | `cuequivariance::layer_norm_transpose` → `(out, mean, rstd)` | `TW/fused_layer_norm_torch.py:173-189` |
| custom op (bwd) | `cuequivariance::layer_norm_transpose_bwd` → `(grad_x, grad_w, grad_b)` | `TW/fused_layer_norm_torch.py:310-326` |
| helper | `_layer_norm_transpose(x, w, b, eps, elementwise_affine, layout, out, mean, rstd, B, N, D)` | `:131-170` |
| helper | `_forward_config(N, D, dtype, layout) -> (single_pass, TILE_N, TILE_D, num_warps)` | `:56-83` |

`layer_norm_transpose_into` is explicitly **not** a custom op ("records no autograd and is not
traceable by torch.compile", `:196-203`); it launches the same forward kernel into a caller-owned
`[B,N,D]` contiguous buffer (used to normalise into a padded allocation).

### 4.2 Layout table

`Layout` is an `enum.IntEnum` in the Triton module (`OW/triton/fused_layer_norm_triton.py:17-22`):

| `Layout` | int | meaning | accepted by `layer_norm_transpose` string | `layer_norm_transpose_into` |
|---|---|---|---|---|
| `BND_BND` | 0 | `(B,N,D) → (B,N,D)` | `nd->nd`, `bnd->bnd`, `bijd->bijd` (after view) | `bnd->bnd` |
| `BDN_BND` | 1 | `(B,D,N) → (B,N,D)` | `dn->nd`, `bdn->bnd`, `bdij->bijd` | `bdn->bnd` |
| `BND_BDN` | 2 | `(B,N,D) → (B,D,N)` | `nd->dn`, `bnd->bdn`, `bijd->bdij` | — |
| `DBN_BND` | 3 | `(D,B,N) → (B,N,D)` | `dbn->bnd`, `dbij->bijd` | `dbn->bnd` |
| `BND_DBN` | 4 | `(B,N,D) → (D,B,N)` | `bnd->dbn`, `bijd->dbij` | — |

Supported strings are enumerated at `TW/fused_layer_norm_torch.py:458-472` (13 entries) and each
branch views 4-D inputs to 3-D (`B, I*J, D`) before the kernel call (`:474-551`). The normalised axis is
always the **last** dim `D` of the canonical `[B,N,D]` form.

`w`, `b` are `[D]` in `x`'s dtype; they are **required positional arguments** even when
`elementwise_affine=False` (the wrapper calls `w.contiguous()`/`b.contiguous()` unconditionally,
`:139-141`; the kernel then ignores them via `ELEMENTWISE_AFFINE`).

### 4.3 Exact math

Forward (single-pass kernel `layer_norm_transpose_forward_single_pass_kernel`,
`OW/triton/fused_layer_norm_triton.py:35-125`; identical algebra in the chunked kernel `:128-278`):

```
μ[b,n]      = (1/D) Σ_{d<D} x[b,n,d]
xc[b,n,d]   = x[b,n,d] − μ[b,n]                 (lanes past D forced to 0)
σ²[b,n]     = (1/D) Σ_{d<D} xc[b,n,d]²          # biased variance, divide by D
rstd[b,n]   = rsqrt(σ²[b,n] + eps)              # tl.rsqrt, fp32
y[b,n,d]    = (xc[b,n,d] · rstd[b,n]) · w[d] + b[d]
```

Kernel-source anchors: `mean = tl.sum(x, axis=1) / D` (`:87`), `var = tl.sum(x_centered*x_centered, axis=1)/D`
(`:89`), `rstd = tl.rsqrt(var + EPS)` (`:90`), `y = x_hat * w[None,:] + b[None,:]` (`:102`).
Everything is accumulated in **float32** (`x = tl.load(...).to(tl.float32)`, `:87`) regardless of the
I/O dtype; `mean`/`rstd` are stored as float32 `[B,N]` tensors (`OW/triton/fused_layer_norm_triton.py:92-93`, `_allocate_outputs`
`TW/fused_layer_norm_torch.py:107-129`). The chunked variant is a **two-pass** algorithm (mean pass, then centred second-moment
pass, `:149-278`) and reloads `x` a third time for the epilogue (same range, third loop).

Backward (`layer_norm_transpose_backward_single_pass_kernel`, `:281-395`), with
`g = grad_out`, `wdo = w·g` (or `g` when not affine):

```
xhat[b,n,d] = (x[b,n,d] − μ[b,n]) · rstd[b,n]
c1[b,n]     = (1/D) Σ_d xhat·wdo            # = mean(xhat * w * g)
c2[b,n]     = (1/D) Σ_d wdo                 # = mean(w * g)
dx[b,n,d]   = (wdo − (xhat·c1 + c2)) · rstd
grad_w[n_tile,d] = Σ_{n ∈ tile} g·xhat      # per-tile partial, fp32
grad_b[n_tile,d] = Σ_{n ∈ tile} g           # per-tile partial, fp32
```

Anchors: `c1_dot = tl.sum(c1, axis=1)/D`, `c2_dot = tl.sum(c2, axis=1)/D`,
`dx = (wdo - (xhat*c1_dot[:,None] + c2_dot[:,None])) * rstd[:,None]` (`:390-393`);
`grad_w = tl.sum(grad_w, axis=0)` / `grad_b = tl.sum(grad_b, axis=0)` (`:369-377`).

The `grad_w`/`grad_b` partials are accumulated into `[B, num_tiles, D]` fp32 buffers
(`_allocate_outputs_bwd`, `:85-104`; `grad_w = torch.empty((B, num_tiles, D), dtype=torch.float32 …)`)
and reduced **in python** (`:386-395`):

```python
grad_w = grad_w.contiguous().view(-1, grad_w.shape[-1]).sum(dim=0).to(w.dtype)
```

with the comment "this should have been inside backward op above - but for some reason, torch.compile
wants it here" (`:385`). A port must keep this two-stage reduction (or fold it into the kernel and drop
the python sum).

### 4.4 Kernel-selection matrix (forward)

`_forward_config` (`TW/fused_layer_norm_torch.py:56-83`), constants at `:32-51`:

```python
_SINGLE_PASS_MAX_TILE_D = 1024
_ROW_TILE_ELEMENTS = 4096
_TRANSPOSED_TILE_ELEMENTS = 8192
_SINGLE_PASS_WARPS = 2
_TRANSPOSED_LOAD_LAYOUTS = (Layout.BDN_BND, Layout.DBN_BND)
_MULTI_PASS_CONFIG = (False, 64, 64, 8)
_SINGLE_PASS_MASKS_LANES_PAST_D = getattr(_triton_kernels,
    "LAYER_NORM_TRANSPOSE_SINGLE_PASS_MASKS_LANES_PAST_D", False)
```

```python
TILE_D = triton.next_power_of_2(D)
if TILE_D > _SINGLE_PASS_MAX_TILE_D:                      return _MULTI_PASS_CONFIG
if TILE_D != D and not _SINGLE_PASS_MASKS_LANES_PAST_D:    return _MULTI_PASS_CONFIG
elements = _TRANSPOSED_TILE_ELEMENTS if layout in _TRANSPOSED_LOAD_LAYOUTS else _ROW_TILE_ELEMENTS
TILE_N = max(1, min(elements // TILE_D, triton.next_power_of_2(max(int(N), 1))))
return True, TILE_N, TILE_D, _SINGLE_PASS_WARPS
```

| Condition | Kernel | Tile |
|---|---|---|
| `next_pow2(D) ≤ 1024` **and** (`D` is a power of two or the installed kernel masks lanes) | `layer_norm_transpose_forward_single_pass_kernel` | `TILE_D = next_pow2(D)`, `TILE_N ≈ 4096/TILE_D` (contiguous loads) or `8192/TILE_D` (`BDN_BND`,`DBN_BND`), 2 warps, 2 stages |
| otherwise (`D > 1024`, or non-pow2 `D` without the mask flag) | `layer_norm_transpose_forward_kernel` (3 passes over D) | `TILE_N=64, TILE_D=64, 8 warps` |

Backward **always** uses the chunked kernel: `use_single_pass_kernel = False` with the TODO
"use heuristic another day" (`:261-266`), `TILE_D = 64`, `TILE_N = 64 if x.dtype != torch.float32 else 32`
(`:99-101`), `num_warps = 8` (`:272`).

Grid: `(triton.cdiv(N, TILE_N), B, 1)` forward (`:148`), `(num_tiles, B, 1)` backward (`:282`).
`NEEDS_INT64 = B * N * D >= 2**31 - 1` (`:150`, `:280`) casts the pid/B/N to int64 inside the kernel.

### 4.5 Shapes, dtypes, gates

| Item | Contract | Evidence |
|---|---|---|
| `out` / `mean` / `rstd` | `out` same shape/dtype as `x` in the target layout; `mean`,`rstd` fp32 `[B,N]` | `TW/fused_layer_norm_torch.py:107-129` |
| `grad_w`,`grad_b` | fp32 `[B,num_tiles,D]`, `None` when `elementwise_affine=False` | `:85-104`, `:304-305` |
| dtypes | any dtype Triton can load and cast to fp32 (fp16/bf16/fp32 in practice); **no explicit gate** | kernel does `tl.load(...).to(tl.float32)` (`OW/triton/fused_layer_norm_triton.py:87`) |
| fp64 | passes through `y` as fp64 but μ/σ² are computed in fp32 → lossy *(inferred)* | `:87-103` + `out dtype = x.dtype` |
| contiguity | `x`, `w`, `b`, `grad_out` are made contiguous by the wrapper | `:139-141`, `:255-259` |
| compile safety | fwd fake returns `.contiguous()` tensors; `_setup_context` saves `(x, w, mean, rstd)` | `:351-362`, `:364-368` |

No arch gate of any kind (no `get_cuda_device_capability`, no smXX check in either file).

### 4.6 Portability flag

**`portable`** — elementwise arithmetic plus a per-row reduction over the last axis; the only
NVIDIA-specific bit is the Triton `tl.rsqrt`/`inline_asm`-free kernel body, and the algorithm can be
implemented with plain Welford/two-pass reductions on any accelerator.

---

## 5. `gated_gemm` / `fused_sigmoid_gated_dual_gemm`

Pure Triton as well: `TW/gated_gemm_torch.py` (1255 lines) over `OW/triton/gated_gemm_triton.py` (790
lines). No `libcue_ops` kernel is involved; the backward's final GEMMs are plain `torch.matmul`
(cuBLAS).

### 5.1 Public surface

| Entry point | Signature (verbatim) | Location |
|---|---|---|
| `fused_sigmoid_gated_dual_gemm` | `(x, w1, w2, mask=None, transpose_out=False, precision=None, b1=None, b2=None)` | `TW/gated_gemm_torch.py:1075-1084` |
| `fused_sigmoid_gated_dual_gemm_dual_x` | `(x1, x2, w1, w2, mask=None, transpose_out=False, precision=None, b1=None, b2=None)` | `TW/gated_gemm_torch.py:1128-1137` |
| `fused_sigmoid_gated_dual_gemm_mxfp8` | `(x, w1, w2, mask=None, transpose_out=True, precision=None, b1=None, b2=None, *, TILE_M=128, TILE_N=64, TILE_K=32, num_stages=4, num_warps=4, scale_layout="unswizzled", orientation="outgoing")` | `TW/gated_gemm_torch.py:616-630` |
| `fused_sigmoid_gated_dual_gemm_dual_x_mxfp8` | `(x1, x2, w1, w2, mask=None, transpose_out=True, precision=None, b1=None, b2=None, *, TILE_M=128, TILE_N=64, TILE_K=32, num_stages=4, num_warps=4, scale_layout="unswizzled", orientation="outgoing")` | `TW/gated_gemm_torch.py:700-714` |
| custom op (fwd) | `cuequivariance::fused_gated_dual_gemm` | `TW/gated_gemm_torch.py:907-930` |
| custom op (bwd) | `cuequivariance::fused_gated_dual_gemm_backward` (pre-gemm only) | `TW/gated_gemm_torch.py:956-986` |
| Triton wrappers | `fused_sigmoid_gated_dual_gemm_forward_kernel_wrapper`, `..._backward_pregemm_kernel_wrapper` | `:171-247`, `:378-456` |

Note: **not** exported from the package `__init__` (`TW/__init__.py:39-60` lists
`layer_norm_transpose`, `indexed_linear`, `segmented_transpose`, `fused_tensor_product`, … but not the
gated gemm); the only in-tree consumers import it directly
(`TW/triangle_multiplicative_update.py:31`, call sites `:3332`, `:3356`).

### 5.2 Shapes, dtypes

| Item | Contract | Evidence |
|---|---|---|
| `x1`,`x2` | `(*, K1)` / `(*, K2)`; flattened to `(-1, K)`; must agree on all dims but the last | `TW/gated_gemm_torch.py:1203-1214` |
| `w1`,`w2` | `(N, K1)` / `(N, K2)`; `N1 == N2` enforced | `:1196-1206` |
| `b1`,`b2` | `(N,)`, optional | `:997-1000` (`HAS_B1/HAS_B2`) |
| `mask` | shape `x.shape[:-1]`, flattened + `assert mask.size(0) == M` | `:207-211` |
| out | `(*x.shape[:-1], N)` or `(N, *x.shape[:-1])` if `transpose_out` | `:1224-1226` |
| kernel-level M,N,K | `M = x1.shape[0]` after flatten, `N = w1.shape[0]`, `K = x1.shape[1]` — **one shared K** | `:196-198` |
| divisibility | `assert N % TILE_N == 0` and `assert K % TILE_K == 0` inside `grid(META)` | `:214-217`, `:412-416` |
| dtypes | fp16/bf16/fp32 for the kernel; fp32 is matmul'd with TF32/TF32x3 by default | `:1192-1205` |
| unequal K | decomposed into `sigmoid(linear(x1,w1,b1)) * linear(x2,w2,b2)` in python (kernel would read OOB) | `:1228-1245` |

`_dual_gemm_backward` re-views the incoming grad: `grad_out.view(-1, w1.shape[0])`
(`TW/gated_gemm_torch.py:1015`) — i.e. the backward expects the *logical* `(M,N)` layout and undoes
`transpose_out` implicitly through the view (works for both layouts because M is the leading axis after
`.view`; for `transpose_out=True` the forward wrote `(N,M)` so this view is a **transpose-free re-read**
only if the caller's grad is contiguous in `(N,M)` — the kernel's `TRANSPOSE_OUT` flag handles the
addressing, `:765-771`).

### 5.3 Exact math

Forward (`OW/triton/gated_gemm_triton.py:31-220`), for `m ∈ [0,M)`, `n ∈ [0,N)`:

```
g[m,n]   = Σ_{k<K} x1[m,k]·w1[n,k]  (+ b1[n])          # acc_1, fp32
v[m,n]   = Σ_{k<K} x2[m,k]·w2[n,k]  (+ b2[n])          # acc_2, fp32  (x2 := x1 if single-input)
s[m,n]   = 1 / (1 + exp(−g[m,n]))                      # :205  acc_1 = 1.0/(1.0+tl.exp(-acc_1))
y[m,n]   = s[m,n] · v[m,n]                             # :206  acc_gated = acc_1 * acc_2
y[m,n]  *= mask[m]                                     # :208-210  per-ROW scalar, broadcast over n
out      = yᵀ (shape (N,M)) if TRANSPOSE_OUT else y    # :213-218
```

**Gate ordering**: only one ordering exists — the sigmoid is applied to the **first** GEMM (`x1@w1ᵀ+b1`)
and multiplies the **second** (`x2@w2ᵀ+b2`). This is confirmed by the production call site
(`TW/triangle_multiplicative_update.py:3356-3363`): the output gate passes `x_in` (the value that must
be gated) as `x1`/`w1`/`b1` and `x_out` (the value that must be squashed) as `x2`/`w2`/`b2`, i.e.
`out = σ(x_in W_gᵀ + b_g) ⊙ (x_out W_pᵀ + b_p)`. The mirrored ordering is obtained by swapping
`(x1,w1,b1) ↔ (x2,w2,b2)`; there is no separate argument for it.

Precision of the two dots (`PRECISION` constexpr, `OW/triton/gated_gemm_triton.py:96-110`,
`:120-135`): `0` = `tl.dot` default, `1` = `input_precision="tf32"` (with an explicit
`cvt.rna.tf32.f32` PTX pre-round via `cvt_tf32_rn`, `OW/triton/utils.py:31-36`), `2` = `"tf32x3"`,
`3` = `"ieee"`. Values are the `Precision` enum (`OW/triton/utils.py:17-28`: `DEFAULT=0, TF32=1,
TF32x3=2, IEEE=3, NONE=-1, MXFP8=4, BFLOAT16=5`).

Backward, stage 1 — the fused pre-gemm kernel
(`fused_sigmoid_gated_dual_gemm_backward_pregemm_kernel`, `OW/triton/gated_gemm_triton.py:585-790`,
epilogue at `:748-790`):

```
s = σ(g)                                             # recomputed from x1,w1,b1
grad_xw2[m,n] = (grad_out[m,n] · mask[m]) · s         # dL/dv
grad_xw1[m,n] = (grad_out[m,n] · mask[m]) · v · s(1−s)  # dL/dg
grad_mask[m]  = Σ_n grad_out[m,n] · s·v               # only if APPLY_MASK, per-tile then summed
```

Anchors: `grad_mask = grad_o*tmp; grad_mask = tl.sum(grad_mask, axis=1)` (`:775-776`),
`grad_xw2 = grad_o*acc_sig` (`:783`),
`tmp = (1.0−acc_sig)*acc_sig; grad_xw1 = grad_o*acc_2*tmp` (`:787-788`). `grad_mask` is written as
`[num_tiles_n, M]` and reduced with `grad_mask[0:tiles_n_actual,:].sum(dim=0).to(mask.dtype)`
(`TW/gated_gemm_torch.py:452-453`).

Backward, stage 2 — plain torch GEMMs (`TW/gated_gemm_torch.py:1036-1054`):

```
single-input (x2 is None):
    grad_w1 = grad_xw1ᵀ @ x1 ;  grad_w2 = grad_xw2ᵀ @ x1 ;  grad_x1 = grad_xw1@w1 + grad_xw2@w2
two-input:
    grad_w1 = grad_xw1ᵀ @ x1 ;  grad_w2 = grad_xw2ᵀ @ x2 ;  grad_x1 = grad_xw1@w1 ;
    grad_x2 = grad_xw2@w2
if b1 is not None: grad_b1 = grad_xw1.sum(dim=0)
if b2 is not None: grad_b2 = grad_xw2.sum(dim=0)
```

Note the single-input case folds both GEMMs onto `x1` and sums the two input gradients — that is the
`x2 := x1` convention of the kernel.

### 5.4 MXFP8 variant (`*_mxfp8`)

Forward-only producer returning `(payload, scale)`:

* payload: `torch.float8_e4m3fn`, logical gated output shape (`TW/gated_gemm_torch.py:806`, `:904`);
* scale: `torch.uint8` UE8M0 bytes, one byte per **32-element block** along M (`transpose_out=True`) or
  along N (`transpose_out=False`) (`:838-855`);
* quantisation (`OW/triton/gated_gemm_triton.py:244-287`):
  `amax = max|x| over the 32-block`; `s_in = max(amax/448, 2^-126)`;
  `e8m0 = cvt.rp.satfinite.ue8m0x2.f32(s_in)` (round-up, saturating, **PTX**, `:222-232`);
  `payload = (x / 2^(e8m0−127)).to(float8e4nv)`; reconstruct as `scale_i32 << 23` bitcast to fp32
  (`:234-241`). `_MXFP8_E4M3_MAX = 448.0`, `_MXFP8_UE8M0_SCALE_ONE = 127`
  (`OW/triton/gated_gemm_triton.py:21`, `TW/gated_gemm_torch.py:31`).
* `scale_layout="swizzled"` emits the CUTLASS VEC32 block-scale layout with 128×4 padding; padding is
  pre-filled with byte `127` (= scale 1.0) so padded reads stay finite
  (`TW/gated_gemm_torch.py:835-850`).
* `orientation="incoming"` additionally stores the spatial transpose; requires `transpose_out=True` and
  `x.shape[-3] == x.shape[-2]`, `S % 32 == 0`, `M % S² == 0` (`:732-745`, `:812-826`).
* gates: `TILE_M % 32 == 0`, `N % TILE_N == 0`, `K % TILE_K == 0` (`:777-778`, `:802-803`).

### 5.5 AOT tuning cache (affects shapes)

Both Triton wrappers are wrapped in `@autotune_aot`, with a key that buckets `M` and rounds `N`,`K`
up to multiples of 16 (`forward_kernel_config_to_key`, `TW/gated_gemm_torch.py:66-110`; same for
backward `:250-289`). At call time
(`OW/triton/tuning_decorator.py:90-234`):

```python
best_cached_config = cache_manager.get(function_key, input_key)
if best_cached_config is None and aot_mode is not None:   # aot_mode = CUEQ_TRITON_TUNING
    ... autotune, may raise RuntimeError("Autotuning failed: No valid configurations found ...")
if best_cached_config is not None:
    all_kwargs.update(best_cached_config["config"])
return fn(**all_kwargs)
```

So with an **empty cache and `CUEQ_TRITON_TUNING` unset**, the kernel runs with the decorator's default
tiles — `TILE_M=64, TILE_N=32, TILE_K=32, num_stages=4, num_warps=4` (`TW/gated_gemm_torch.py:171-184`),
which is why `K % 32 == 0` and `N % 32 == 0` are the *de-facto* eager-path constraints. The shipped
AOT cache covers `M` from 32 to 2048·2048 step 32, `N ∈ {128,256}`, `K = 128`, bf16/fp32,
`two_inputs ∈ {True,False}` (`:122-170`); pre-tuned JSONs live in
`OW/triton/cache/fused_sigmoid_gated_dual_gemm_{forward,backward_pregemm}_kernel_wrapper.{8.0,8.6,8.9,9.0,10.0,12.0,12.1}.json`
(one file per Triton version). `TF32`/`TF32x3` are separate keys for fp32 inputs (`:100-108`).

### 5.6 Backend selection / gates

* No arch check in either file (grep for `get_cuda_device_capability`/`sm1` returns nothing).
* The Arch-dependence is *inside* the Triton kernel: `input_precision="tf32"` and `cvt.rna.tf32.f32`
  require NVIDIA tensor cores; `cvt.rp.satfinite.ue8m0x2.f32` (mxfp8) requires Blackwell-class PTX.
* dtype gate on precision: `if x1.dtype.itemsize < 4 or w1.dtype != torch.float32 or w2.dtype !=
  torch.float32: precision = Precision.DEFAULT.value` (`:1192-1196`, and `:758-766` in the mxfp8 path);
  then `if precision == Precision.NONE.value: precision = TF32 if torch.backends.cuda.matmul.allow_tf32
  else TF32x3` (`:1198-1205`).
* `Precision.IEEE` is rejected for the unequal-K decomposition (`:1231-1236`).

### 5.7 Portability flag

**`needs BLAS`** — the op is two GEMMs plus an elementwise sigmoid gate; the fused Triton epilogue is
easy to reproduce, but the arithmetic core must map to the NPU's GEMM. Sub-flags: the `TF32`/`TF32x3`
precision modes and the entire MXFP8 producer are **NVIDIA-only** (inline PTX `cvt.rna.tf32.f32`,
`cvt.rp.satfinite.ue8m0x2.f32`).

---

## 6. `uniform_1d` (python-facing runtime-codegen op)

The codegen internals (path/operation lowering, NVRTC source emission) are documented by the parent;
this section fixes the **behavioural contract** a re-implementation must satisfy.

### 6.1 Entry point and argument grammar

The only public entry point is the Torch custom op (there is no python convenience wrapper):

```
torch.ops.cuequivariance.uniform_1d(
    name: str, math_dtype: torch.dtype, operand_extent: int,
    num_inputs: int, num_outputs: int, num_index: int,
    buffer_dim: List[int], buffer_num_segments: List[int], batch_dim: List[int],
    index_buffer: List[int], dtypes: List[int],
    num_operations: int, num_operands: List[int], operations: List[int],
    num_paths: List[int], path_indices_start: List[int], path_coefficients_start: List[int],
    path_indices: List[int], path_coefficients: List[float],
    batch_size: int, tensors: List[torch.Tensor]) -> List[torch.Tensor]
```

Declared at `TW/uniform_1d.py:83-115` (`@torch.library.custom_op("cuequivariance::uniform_1d",
mutates_args=())` — note: **no** `device_types`, so the schema accepts any device), fake at `:207-254`,
autograd at `:418-422`. The single native call is `TW/uniform_1d.py:179-205`:

```python
ext.uniform_1d.run(name, map_dtype(math_dtype), operand_extent, num_inputs, num_outputs, num_index,
                   [map_buffer_dim(b) for b in buffer_dim], buffer_num_segments,
                   [map_batch_dim(b) for b in batch_dim],
                   index_buffer[: num_inputs + num_outputs],
                   index_buffer[num_inputs + num_outputs :],
                   [map_dtype(t.dtype) for t in tensors], ops, num_paths,
                   path_indices_start, path_coefficients_start, path_indices, path_coefficients,
                   batch_size, tensors, torch.cuda.current_stream().cuda_stream)
```

Binding signature (from the `.so` string table): `({str}, {%}, {int}×4, list[%Dimension], list[int],
list[%BatchDimension], list[int], list[int], list[%Datatype], list[list[int]], list[int]×4,
list[float], {int}, list[ndarray], {int}) -> None` — matching the call above 1:1.

The argument grammar (Semantics of each field):

| Field | Meaning | Evidence |
|---|---|---|
| `name` | kernel / cache name; the autograd pass renames `*_fwd`→`*_bwd`→`*_bwd_bwd` | `TW/uniform_1d.py:325-331` |
| `math_dtype` | accumulator dtype (`kFloat64/kFloat32/kFloat16/kBFloat16/kInt32/kInt64`) | `:138-150` |
| `operand_extent` | uniform segment extent: a `kOneDimensional` buffer has width `operand_extent * num_segments` | `:122-124` |
| `buffer_dim[i]` | `0 = kScalar` (one value per segment, e.g. a weight), `1 = kOneDimensional` (a full segment) | `:152-158`, `OW/equivariance/uniform1d/api.hh:17` |
| `buffer_num_segments[i]` | number of segments for buffer `i` | `:116-124` |
| `batch_dim[i]` | `0/1/-1` (see §6.2) | `:20-23` |
| `index_buffer[0:num_io]` | for each IO buffer, *which* index buffer it is indexed by | `:187-189` |
| `index_buffer[num_io:]` | extent ("max value + 1") of each index buffer | `:78-79`, `:189-192` |
| `dtypes[i]` | source of buffer `i`'s dtype: an operand index, or `-1` = `math_dtype` | `:77-79`, `:125-128` |
| `operations` | flat operand-index list, grouped by `num_operands[i]` into `num_operations` contraction groups | `:168-172` |
| `num_paths/path_indices_start/path_coefficients_start` | per-operation slice into the shared path arrays | `:169-172` |
| `path_indices`, `path_coefficients` | all paths of all operations, flat | `:198-199` |

Buffer order seen by C++ is `inputs ++ outputs ++ index_buffers`
(`tensors = tensors[:num_inputs] + outputs + tensors[num_inputs:]`, `:174-178`).

### 6.2 `batch_dim` semantics (`0 / 1 / -1 / -2`)

Constants (`TW/uniform_1d.py:20-23`): `BATCH_DIM_SHARED = 0`, `BATCH_DIM_BATCHED = 1`,
`BATCH_DIM_INDEXED = -1`, `BATCH_DIM_AUTO = -2`.

The meaning is documented in the C++ header (`OW/equivariance/uniform1d/batch_dimension.hh:9-45`):

```
kBatged  : idx(i) = batch_idx_i          # identity
kShared  : idx(i) = 0                    # broadcast
kIndexed : idx(i) = idx_r[idx(i) of r]   # indirect through index buffer r (recursive);
                                         # in transposed/deterministic mode, referencing the primary
                                         # CSR indptr short-circuits to tr_idx_i
```

Resolution of `AUTO` happens in python before the native call (`_handle_batch_dim_auto`,
`TW/uniform_1d.py:31-76`):

```python
if bd == BATCH_DIM_SHARED:  assert t.shape[0] == 1                       # :40-41
elif bd == BATCH_DIM_INDEXED: continue                                   # :42-43
elif bd == BATCH_DIM_BATCHED: batch_size = assert-equal(t.shape[0])      # :44-48
elif bd == BATCH_DIM_AUTO:  SHARED if t.shape[0] == 1 else BATCHED       # :49-58
# outputs with AUTO become BATCHED                                        # :63-65
if batch_size still AUTO: batch_size = 1                                  # :67-68
if batch_size == 1: every SHARED becomes BATCHED                          # :70-74
```

Key consequences: `AUTO` is a *shape-driven* decision (a `shape[0] == 1` input is treated as shared
weights), and the final rule "batch_size == 1 ⇒ SHARED→BATCHED" removes the broadcast so that
single-batch outputs are fully written. Errors: `ValueError(f"Unknown batch dim kind {bd}")` (`:59`),
`"mismatch in batch size"` (`:37`), `"shared batch dim must be 1"` (`:41`).

### 6.3 Output allocation and zeroing rules

Allocation (`TW/uniform_1d.py:115-131`, mirrored in the fake `:237-254`):

```
size_0 = 1                     if batch_dim[i] == SHARED
       = batch_size            if batch_dim[i] == BATCHED
       = index_buffer[index_buffer[i] + num_io]     if batch_dim[i] == INDEXED   # extent of that index buffer
size_1 = buffer_num_segments[i]                     if buffer_dim[i] == 0
       = operand_extent * buffer_num_segments[i]    if buffer_dim[i] == 1
dtype  = math_dtype             if dtypes[i] == -1  else tensors[dtypes[i]].dtype
out    = torch.empty((size_0, size_1), dtype, device=tensors[0].device)
```

Zeroing (`TW/uniform_1d.py:134-136`):

```python
for i in range(num_inputs, num_inputs + num_outputs):
    if batch_dim[i] == BATCH_DIM_SHARED or batch_dim[i] == BATCH_DIM_INDEXED:
        outputs[i - num_inputs].zero_()
```

So: **`SHARED` and `INDEXED` outputs are pre-zeroed; `BATCHED` outputs are not.** Rationale
(*(inferred)*, consistent with the batch_dim semantics): with `SHARED` every batch row writes the same
single row (scatter/accumulate over the batch), and with `INDEXED` several rows may map to the same row
— both need a zero base, whereas a `BATCHED` output row is produced exactly once per batch entry.
All inputs are made contiguous and `reshape(t.shape)` to unwrap `torch.Parameter`
(`TW/uniform_1d.py:174-177`).

### 6.4 Backward (problem transformation, no separate kernel)

`_do_bwd_jit` (`TW/uniform_1d.py:258-415`) differentiates by **rewriting the problem**:

1. new inputs = old inputs ++ incoming grads of the outputs (`bwd_num_inputs = orig_num_inputs +
   orig_num_outputs`, `:302`, `:397-400`);
2. new outputs = one buffer per differentiable input (`bwd_num_outputs = sum(needs_input_grad[-1])`,
   `:303`), appended with the same `buffer_dim`, `buffer_num_segments`, `batch_dim`, `dtypes` entries
   (`:305-325`);
3. for every original operation and every operand position `k` holding the differentiated operand
   `ng_idx`, emit a new operation with `ng_idx → output_idx` (the gradient buffer) and copy the
   operation's `num_paths`, `path_indices_start`, `path_coefficients_start` (`:367-391`);
4. reuse the *same* `path_indices` / `path_coefficients` (`:392-393`).

This works because every operation is multi-linear in its operands: differentiating `out = Σ_paths c ·
Π_i X_i` w.r.t. `X_j` yields `Π_{i≠j} X_i` with the same coefficient, i.e. the same path table with `j`
replaced by `dL/dout`. The autograd return is
`(*[None]*len(ctx.inputs), grad_list)` — the differentiable list is the **last** schema argument
(`tensors`), one entry per buffer (`:406-415`, `_setup_context` at `:26-28` saves `inputs[:-1]` and the
tensor list).

### 6.5 Caching / compile-execute API

`OW/equivariance/uniform1d/api.hh:37-52`:

```cpp
extern int run_uniform_1d_cpu(KC_UNIFORM_1D_CPU_ARGUMENTS);                    // ..., bool zero_output_buffers
extern int run_uniform_1d_cuda(KC_UNIFORM_1D_PROBLEM_ARGUMENTS,
                               bool ignore_first_batch_size_in_cache_key, void* stream);
extern int64_t compile_uniform_1d_cuda(KC_UNIFORM_1D_PROBLEM_ARGUMENTS);        // -> handle
extern int execute_uniform_1d_cuda(int64_t handle, int first_batch_size,
                                   std::vector<void*> const& buffers,
                                   std::vector<size_t> const& buffer_bytes,
                                   bool zero_output_buffers, void* stream);
```

i.e. the designed usage pattern is **compile once per problem descriptor → execute per batch size**,
with a cache key that can *ignore the first batch size* (so a dynamically-sized leading batch reuses
one compiled kernel). The torch binding exposes only `run` (`TW/_ext/...so`, module
`ext.uniform_1d`, attributes `Datatype`, `Dimension`, `BatchDimension`, function `run`), which
internally compiles-or-reuses and takes `ignore_first_batch_size_in_cache_key` /`zero_output_buffers`
from the wrapper *(inferred — the four bool/stream parameters of the C++ entry points do not appear in
the nanobind signature, which ends `..., {int} batch_size, list[ndarray] tensors, {int} stream`)*.
`path_cg_values` are passed as `double` (`std::vector<double> const& path_coefficients`), i.e. the
uniform-1d path coefficients are always fp64 on the host.

A port must therefore provide: a problem-descriptor hash, a compiled-kernel cache keyed on it, and a
"first batch size is dynamic" flag. The CPU variant (`run_uniform_1d_cpu`, symbol
`kernelcatcher::equivariance::uniform_1d::run_uniform_1d_cpu`) exists but is unreachable from python
because the wrapper always passes `torch.cuda.current_stream().cuda_stream` (`TW/uniform_1d.py:204`).

### 6.6 Backend selection / gates

* `_require_rubin_build(tensors[0].device)` (`TW/uniform_1d.py:110`).
* dtype table (`map_dtype`, `:138-150`): fp64/fp32/fp16/bf16/int32/int64 — an unknown dtype makes
  `map_dtype` return `None` and the native call fails *(inferred)*.
* buffer_dim ∈ {0,1} only, batch_dim ∈ {0,1,-1,-2} only (`:152-165` raises `ValueError`).
* runtime codegen: the CUDA source is generated and compiled at runtime (NVRTC) then cached — the
  `compile_uniform_1d_cuda` entry point is the only path to a kernel.

### 6.7 Portability flag

**`NVIDIA-only`** — the op has no fixed kernel: it generates CUDA C at runtime and NVRTC-compiles it
(`compile_uniform_1d_cuda` / `execute_uniform_1d_cuda`, `OW/equivariance/uniform1d/api.hh:44-49`), so
porting requires either a CUDA-source→NPU compiler or an interpreter over the same problem descriptor.

---

## 7. `deprecated.py` (Uniform-1d / symmetric-contraction entry points)

`TW/deprecated.py` is 128 lines of **pure python import-time stubs**: every class raises `ImportError`
from `__init__` with a migration message (`_DeprecatedClass.__init__`, `:16-20`).

| Class | Base | Message constant | Location |
|---|---|---|---|
| `TensorProductUniform1d` | `_DeprecatedClass` | full migration text → `cuet.SegmentedPolynomial(descriptor, method='uniform_1d')` | `TW/deprecated.py:23-46` |
| `TensorProductUniform4x1d` | `_DeprecatedClass` | reuses `TensorProductUniform1d._migration_message` | `:49-50` |
| `TensorProductUniform3x1dIndexed` | `_DeprecatedClass` | → `method='indexed_linear'` / `ChannelWiseTensorProduct` | `:53-78` |
| `TensorProductUniform4x1dIndexed` | `_DeprecatedClass` | reuses the `3x1dIndexed` message | `:81-82` |
| `SymmetricTensorContraction` | `_DeprecatedClass` | → `cue.descriptors.symmetric_contraction` + `method='uniform_1d'` | `:85-117` |

```python
class _DeprecatedClass:
    def __init__(self, *args, **kwargs):
        raise ImportError(f"{self.__class__.__name__} has been removed.\n{self._migration_message}")
```

`__all__` lists all five (`:120-128`), and the package re-exports them
(`TW/__init__.py:19-25`), so `from cuequivariance_ops_torch import SymmetricTensorContraction` still
imports — it just cannot be instantiated.

Semantics for the port: **these are not ops any more.** In 0.14.0 the spherical-harmonics / rotation /
symmetric-contraction entry points are thin wrappers over `uniform_1d` (or `indexed_linear` for the
indexed variants); the only "behaviour" to preserve is the import name and the `ImportError` text.
The example constructor argument list quoted in the `SymmetricTensorContraction` message
(`path_segment_indices, path_coefficients, num_in_segments, num_couplings, num_out_segments,
correlation, math_dtype`, `TW/deprecated.py:97-100`) is useful documentation of the removed ABI.

### 7.1 Portability flag

**`portable`** — no compute; plain python.

---

## 8. `tensorrt.py` (TensorRT 10 plugin adapters)

`TW/tensorrt.py` (795 lines) requires `import tensorrt as trt` / `import tensorrt.plugin as trtp`
(`:13-14`), i.e. TensorRT ≥ 10. `register_plugins()` is a **no-op** (`:36-37`); registration happens at
import time through the `@trtp.register` / `@trtp.autotune` / `@trtp.impl` decorators.

### 8.1 Registered ops (this family)

| Op | `register` | `autotune` | `impl` |
|---|---|---|---|
| `cuequivariance::segmented_transpose` | `:133-137` (`return tensor.like()`) | `:141-156` | `:158-176` (calls `ops.segmented_transpose(ret, tensor_, segment_info_, contiguous, stream)`) |
| `cuequivariance::fused_tensor_product` | `:659-685` | `:687-717` | `:719-795` (calls the python `fused_tensor_product(...)` with `None` for all `*_dgrad_*` metadata) |
| `cuequivariance::layer_norm_transpose` | `:373-404` | — | `:406-431` |

### 8.2 Shape inference for `fused_tensor_product`

`TW/tensorrt.py:641-685`, mirroring `get_batch_size` but on `trtp.ShapeExpr`:

```python
def update_batch_size(batch_size, t):
    if t is None: return batch_size
    if t[1].is_constant and t[1].constant_value() == 0: return batch_size      # unused operand
    if t[0].is_constant and t[0].constant_value() == 1: return batch_size      # shared operand
    return t[0]                                                                # first batched operand
def get_batch_size(in0, in1, in2):
    result = trtp.ShapeExpr(1); result = update_batch_size(result, in0); ...
```

and

```python
@trtp.register("cuequivariance::fused_tensor_product")
def _(...):
    if not in0.shape_expr[0].is_fake:
        bs = get_batch_size(in0.shape_expr, in1.shape_expr, in2.shape_expr)
        return trtp.from_shape_expr((bs, output_stride), dtype=in0.dtype)
    else:
        return in0.like()
```

Note this TRT variant returns the *first* batched operand (`return t[0]`) rather than asserting
equality, i.e. it silently trusts the graph.

### 8.3 Format (dtype) declarations — the real backend gate

```python
# TW/tensorrt.py:705-716 (fused_tensor_product)
fp16 = trtp.AutoTuneCombination(); fp16.pos([0, 1, 2, 15], "FP16"); fp16.pos(range(3, 15), "INT32")
fp32 = trtp.AutoTuneCombination(); fp32.pos([0, 1, 2, 15], "FP32"); fp32.pos(range(3, 15), "INT32")
# TW/tensorrt.py:147-154 (segmented_transpose)
fp16.pos([0, 2], "FP16"); fp16.pos([1], "INT32")
fp32.pos([0, 2], "FP32"); fp32.pos([1], "INT32")
```

with the comment "`TensorProductPathData` preserves float CG values as INT32 bitcasts, so all metadata
inputs reach TensorRT as INT32" (`:697-699`). **BF16 is not offered at all** on the TRT path, and the
last data input/output pair (`15`) must share the dtype of `in0/1/2`.

### 8.4 Quirks worth porting

* the `impl` for `fused_tensor_product` passes `None` for the twelve `*_dgrad_*` tensors
  (`:758-775`); legal because inference/forward only reads the `*_fwd` ones, but it means the python
  signature is not `Optional`-typed (`TW/fused_tensor_product.py:880-893`).
* every impl runs the python op under `torch.cuda.stream(torch.cuda.ExternalStream(stream))` and copies
  into the TRT-owned output (`:174-176`, `:788-794`).
* `_to_torch` / `_from_meta` convert `trtp.Tensor` ↔ `torch.Tensor` (`:70-111`).

### 8.5 Portability flag

**`NVIDIA-only`** — it is a TensorRT plugin surface; on the NPU this file has no meaning (a new runtime
adapter is needed).

---

## 9. `onnx.py` (ONNX script + ONNX-Runtime custom ops)

`TW/onnx.py` (470 lines) has two independent halves, both optional (`try/except ImportError`).

### 9.1 ONNX-script half (`onnxscript`, `opset18`)

`_onnx_opset = onnxscript.values.Opset("cuequivariance", version=1)`; each custom op is a
`@onnxscript.script` function that emits `plugin_namespace="cuequivariance"` nodes.

| Function | Signature (symbolic) | Location |
|---|---|---|
| `_segmented_transpose` | `(tensor: FLOAT, segment_info: FLOAT, input_contiguous_as_info: bool) -> FLOAT` (attribute `contiguous=`) | `TW/onnx.py:220-231` |
| `_fused_tensor_product` | `(in0, in1, in2, csr×4: INT64, offsets×4: INT64, cg×4: FLOAT, connection_mode: int, output_stride: int) -> FLOAT` | `TW/onnx.py:233-272` |
| `_layer_norm_transpose` | `(x, w, b, eps: float, elementwise_affine: bool, layout: int) -> (out, mean, rstd)` | `TW/onnx.py:88-101` |

`op_table` maps the torch ops to these symbolics (`TW/onnx.py:273-283`) and is the object consumed by
`torch.onnx.export(..., fallback=True)`-style flows. `connection_mode` / `output_stride` become node
**attributes** (`:268-269`), which is why §1.3's int table is an external contract.

### 9.2 ONNX-Runtime half (`onnxruntime_extensions.PyCustomOpDef`)

| Registration | Inputs | Outputs | Attributes | Location |
|---|---|---|---|---|
| `cuequivariance::fused_tensor_product` (fp32) | 3×`dt_float`, 12×`dt_int32` | *(none declared)* | `connection_mode`, `output_stride` (int64) | `TW/onnx.py:376-404` |
| `cuequivariance::fused_tensor_product` (fp16) | 3×`dt_float16`, 12×`dt_int32` | — | same | `:406-433` |
| `cuequivariance::segmented_transpose` (fp32) | `dt_float`, `dt_int32` | — | `contiguous` | `:436-447` |
| `cuequivariance::segmented_transpose` (fp16) | `dt_float16`, `dt_int32` | `dt_float16` | `contiguous` | `:449-462` |

Implementations marshal via `torch.from_numpy(x).cuda()` and call back into the CUDA ops
(`:376-381`, `:436-441`), so ORT is used purely as a graph driver on a CUDA machine.
`register_custom_ops_library()` returns a `SessionOptions` with `get_library_path()` registered
(`:464-468`).

Note the two `dt_int32`-vs-`INT64` inconsistencies: attributes are `dt_int64` (`:399-402`), metadata
inputs are `dt_int32` (`:395-419`) while the onnxscript signature annotates them `INT64` (`:238-249`).

### 9.3 Portability flag

**`NVIDIA-only`** — both halves bottom out in `.cuda()` + the CUDA extension.

---

## 10. `_sleep.py` (timing utility)

```python
@torch.library.custom_op("cuequivariance::sleep", mutates_args=())
def _(seconds: torch.Tensor, input_tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    seconds = seconds.detach().contiguous().to(torch.float32)
    input_tensor = input_tensor.detach().contiguous()
    elapsed_ticks = torch.empty((), dtype=torch.float32, device=seconds.device)
    if input_tensor.is_cuda:
        ops.sleep.run_gpu(seconds, elapsed_ticks, input_tensor, torch.cuda.current_stream().cuda_stream)
    else:
        ops.sleep.run_cpu(seconds, elapsed_ticks, input_tensor)
    return elapsed_ticks, input_tensor.clone()
```
(`TW/_sleep.py:16-36`; public wrapper `sleep(seconds, input_tensor)` at `:52-59`, `__all__` at `:59`;
autograd is `lambda ctx, grad_elapsed, grad_input: (None, grad_input)` at `:44-47`, fake at `:39-42`.)

| Item | Contract |
|---|---|
| `seconds` | **tensor** (converted to fp32), not a float — device-side duration |
| `elapsed_ticks` | 0-d fp32 device output |
| returns | `(elapsed_ticks, input_tensor.clone())` — the clone makes it a graph node |
| native | `int kernelcatcher::gpu_utilities::run_sleep(float* seconds, float* elapsed_ticks, void* stream)` (`OW/gpu_timing_kernels.hh:29`); the header also declares `run_synchronize`, `record_event`, `event_elapsed` |
| binding names | `ops.sleep.run_gpu`, `ops.sleep.run_cpu` (string table); only `run_sleep` is exported from `libcue_ops.so` |
| legacy header | `OW/sleep.hh` is a deprecation shim forwarding to `gpu_timing_kernels.hh` with a `#warning` |

The `input_tensor` argument has no counterpart in the native signature; it is used only for the
device/stream association and is returned cloned *(inferred)*.

### 10.1 Portability flag

**`NVIDIA-only`** — a device-side busy-wait/clock-read kernel whose only purpose is GPU timing
calibration.

---

## 11. Summary

### 11.1 Portability matrix

| Op | Flag | One-line justification |
|---|---|---|
| `fused_tensor_product` (Op3/Op4) | `portable` | indptr-driven multiply-add over raw pointers, `tp_info` + `tp_data_sizes`, no PTX/TMA in the ABI |
| `segmented_transpose` | `portable` | per-segment 2-D permutation, equals `transpose(-2,-1)` + `cat` |
| `indexed_linear` | `needs BLAS` | segmented GEMM delegated to cuBLAS with a cuBLAS temp workspace |
| `layer_norm_transpose` | `portable` | row reductions + elementwise affine, fp32 accumulate |
| `gated_gemm` | `needs BLAS` | two GEMMs + sigmoid gate; TF32/TF32x3 and MXFP8 sub-paths are NVIDIA-only (inline PTX) |
| `uniform_1d` | `NVIDIA-only` | runtime CUDA codegen + NVRTC (`compile_uniform_1d_cuda`) |
| `deprecated.py` | `portable` | import stubs, no compute |
| `tensorrt.py` | `NVIDIA-only` | TensorRT plugin API |
| `onnx.py` | `NVIDIA-only` | ORT custom ops + `.cuda()` |
| `_sleep.py` | `NVIDIA-only` | GPU busy-wait timing kernel |

### 11.2 Native symbol index (`libcue_ops.so`, mangled → readable)

| Symbol | Instantiations | Used by |
|---|---|---|
| `kernelcatcher::tensor_product::fused_tensor_product_fwd<...>` | 5 | `TW/fused_tensor_product.py:263` |
| `kernelcatcher::tensor_product::fused_tensor_product_bwd<...>` | 5 | `TW/fused_tensor_product.py:335` |
| `kernelcatcher::tensor_product::fused_tensor_product_bwd_bwd<...>` | 5 | `TW/fused_tensor_product.py:430` |
| `kernelcatcher::tensor_product::segmented_transpose<...>` | 4 | `TW/segmented_transpose.py:28` |
| `kernelcatcher::equivariance::indexed_linear::run_indexed_linear_B` | 1 (runtime dtype) | `TW/indexed_linear.py:81` |
| `kernelcatcher::equivariance::indexed_linear::run_indexed_linear_C` | 1 | `TW/indexed_linear.py:150` |
| `...::get_indexed_linear_cub_temp_bytes` / `get_indexed_linear_workspace_size` | 1 / 1 | `TW/indexed_linear.py:20` |
| `kernelcatcher::equivariance::uniform_1d::run_uniform_1d_cuda` | 1 | `TW/uniform_1d.py:179` |
| `kernelcatcher::equivariance::uniform_1d::compile_uniform_1d_cuda` / `execute_uniform_1d_cuda` | 1 / 1 | not called from python |
| `kernelcatcher::equivariance::uniform_1d::run_uniform_1d_cpu` | 1 | not callable from python (stream arg) |
| `kernelcatcher::gpu_utilities::run_sleep` | 1 | `TW/_sleep.py:25` |

### 11.3 Triton kernel index

| Kernel | File:line | Used by |
|---|---|---|
| `layer_norm_transpose_forward_single_pass_kernel` | `OW/triton/fused_layer_norm_triton.py:35` | `TW/fused_layer_norm_torch.py:150` |
| `layer_norm_transpose_forward_kernel` | `:128` | `TW/fused_layer_norm_torch.py:152` |
| `layer_norm_transpose_backward_single_pass_kernel` | `:281` | dead in 0.14.0 (`use_single_pass_kernel = False`) |
| `layer_norm_transpose_backward_kernel` | `:398` | `TW/fused_layer_norm_torch.py:278` |
| `fused_sigmoid_gated_dual_gemm_forward_kernel` | `OW/triton/gated_gemm_triton.py:31` | `TW/gated_gemm_torch.py:238` |
| `fused_sigmoid_gated_dual_gemm_backward_pregemm_kernel` | `:585` | `TW/gated_gemm_torch.py:425` |
| `fused_sigmoid_gated_dual_gemm_forward_mxfp8_kernel` | `:290` | `TW/gated_gemm_torch.py:884` |

### 11.4 Cross-cutting invariants a port must preserve

1. **`connection_mode` integers** (`§1.3`) are serialised in ONNX/TRT graphs — they are frozen ABI.
2. **cg values are bitcast to int and typed `math_dtype`** — precision must not follow `module.to()`.
3. **Batch resolution** (`shape[1]==0` unused, `shape[0]==1` shared) is implemented identically in
   python (`TW/fused_tensor_product.py:199-211`), TensorRT (`TW/tensorrt.py:641-657`) and
   `uniform_1d`'s `AUTO` (`TW/uniform_1d.py:31-76`); a port needs all three to agree.
4. **Zero-init distinguishes outputs**: `indexed_linear_*` uses `torch.zeros`; `uniform_1d` zeroes only
   `SHARED`/`INDEXED` outputs; `fused_tensor_product` writes into `torch.empty` and lets the caller sum.
5. **Per-row vs per-element masks**: the gated gemm mask is `[M]` broadcast over `N`
   (`OW/triton/gated_gemm_triton.py:206-208`), never elementwise.
6. **`layer_norm` normalises the last axis only**, uses the **biased** variance (`/D`) and
   `rstd = rsqrt(var+eps)`; `grad_w/grad_b` arrive as per-tile partials that must be reduced.
7. **Divisibility gates** are real: gated gemm requires `N % TILE_N == 0` and `K % TILE_K == 0`
   (defaults 32/32), mxfp8 additionally `TILE_M % 32 == 0` and `S % 32 == 0`.

# cuEquivariance 0.14.0 算子语义规格（ZW810E PPU 移植基线）

本文只描述 **已发布 wheel 里可读到的语义**：Python 层（`cuequivariance_ops_torch`、`cuequivariance_ops.triton`）、随 wheel 发布的 C++ 头文件（`cuequivariance_ops/equivariance/*.h(h)`, `common/*.hpp`）、以及 `libcue_ops.so` 的导出符号与 SASS/PTX 清单。闭源 `.cu` 实现体不在包内，所以"精确数学式"一律从 **Python 的路径表构造 + 头文件的 `tp_info`/枚举** 反推，凡推断处均标注。

术语约定：

- **B** = batch（第一维，稠密张量最外层）；**seg/stride** = 特征轴被切成若干 *segment* 后拼接成的扁平长度。
- **operand** = TP 的一个操作数（输入 A/B/W 或输出 O），形状恒为 2-D `[B_i, stride_i]`。
- **path** = 一条"段对段"的收缩路径，带一个标量系数（CG 或权重）。TP 的全部语义就是 path 的并集。
- **MathT** = 模板参数里的累加类型；DataT = 存储类型。

---

## 1. 总表

| # | 公开算子 | 入口函数（file:line） | 调用的 C 符号 | 需要的 kernel 家族 | dtype / 形状约束 | 可移植性 |
|---|---|---|---|---|---|---|
| 1 | `fused_tensor_product`（含 `FusedTensorProductOp3/Op4`） | `fused_tensor_product.py:878` / `:918` / `:1135` | nanobind `fused_tensor_product_fwd_<A>_<B>_<C>_<O>_<math>` → `kernelcatcher::tensor_product::fused_tensor_product_fwd/fwd_bwd` | `fused_tensor_product_fwd` / `_bwd` / `_bwd_bwd`（各 110 个实例）+ `_fallback_*`（各 55） | 四个 operand **同 dtype**（fp64/fp32/fp16/bf16）；MathT=fp32（低精度）或 fp64；全部 2-D `[B, stride]` | **portable**（纯 FMA，无 tensor core） |
| 2 | `segmented_transpose` | `segmented_transpose.py:67` | `kernelcatcher::tensor_product::segmented_transpose<T>` | `segmented_transpose`(26) + `_fallback`(8) | fp32/fp64/fp16/bf16；`[B, S]`，`segment_info` int32 `[nseg,4]` | **portable**（纯搬运） |
| 3 | `indexed_linear`（B/C 两种） | `indexed_linear.py:206`（`:25` B、`:99` C） | `kernelcatcher::equivariance::indexed_linear::run_indexed_linear_B/C`、`get_indexed_linear_workspace_size`、`get_indexed_linear_cub_temp_bytes` | `indexed_linear`(1) + `index_grouping`(11) + `cub`(11) | 2-D/3-D 如上；`counts` int32 `[C]`；workspace ≥ `C*(3*sizeof(void*)+sizeof(int)) + cub_temp + 256` | **needs-BLAS**（`cublasGemmGroupedBatchedEx`） |
| 4 | `layer_norm_transpose` | `fused_layer_norm_torch.py:406`（`_into` 在 `:196`） | 无 C 符号（Triton） | `layer_norm_transpose_*`（Triton，`fused_layer_norm_triton.py:34/121/285/398`） | `[B,N,D]`/`[B,D,N]`/`[D,B,N]` → `[B,N,D]`；mean/rstd fp32 `[B,N]` | **portable**（改成 HIP/PPU 后端 Triton） |
| 5 | `uniform_1d` | `uniform_1d.py:87` | `kernelcatcher::equivariance::uniform_1d::run_uniform_1d_cuda` / `compile_uniform_1d_cuda` / `execute_uniform_1d_cuda` / `run_uniform_1d_cpu` | `uniform_1d_jit`（**运行时 NVRTC 生成**，PTX 清单里没有） | 每 buffer `[B, extent*nseg]`（1-D）或 `[B, nseg]`（scalar）；输出 dtype 由 `dtypes[i]` 指定，`-1`=math_dtype | **needs-NVRTC** |
| 6 | `triangle_attention` | `triangle_attention.py:1453` | `ops.triangle_attention` → `cudnn_fmha::run_fmha{,_sm100,_sm107,_sm120}_for_dtype`、`cudnn_fmha::run_fmha_bwd*` | `fmha_cudnn`（443 个 kernel；`sm_100f;sm_107f` / `sm_100;sm_120;sm_121a` / `sm_120f` / `sm_107a`） | q/k/v `[B,N,H,S,D]`、bias `[B,1,H,Sq,Skv]`、mask `[B,N,1,1,Skv]` bool；generic 支持 fp32/fp16/bf16，sm100/sm120 只 fp16/bf16，sm107 只 bf16 | **needs-flash-attn** + **NVIDIA-only** |
| 7 | `mask_to_kv_lengths` | `triangle_attention.py:756` | 无 | 无（纯 torch） | mask `(B,N,1,1,K)` bool → lengths `(B,N)` int32 | **portable** |
| 8 | `pair_repr_to_attention_bias` | `pair_repr_to_attention_bias.py:205` | 无 C 符号（Triton） | `pair_repr_to_attention_bias_*`（`pair_repr_to_attention_bias.py:61/256/423/513`） | z `[B,U,V,Dz]` → bias `[B*M,H,U,V]` + 可选 z_proj | **portable** |
| 9 | `attention_pair_bias`（+`_masked_cache`、`pair_update_finalize_*`、`mask_from_normalized`） | `attention_pair_bias.py:806` / `:1575` / `:194` / `:529` | 无 C 符号（Triton，`cuequivariance::apb_flash_forward`） | `_attn_fwd_*` / `_pair_bias_only_fwd` / `_pair_update_finalize_masked_bias`（`_apb_flash_forward.py:31/174/346/514`） | single `[BM,N,D]`、pair `[B,U,V,Dz]`、mask `[B,N]`；bf16/fp16/fp32 | **portable** |
| 10 | `triangle_multiplicative_update`（+7 个 `prepare_*`/`*_is_supported`/`*_route`） | `triangle_multiplicative_update.py:3832` | 无单一 C 符号：驱动 API `cuLibraryLoadData`+`cuLaunchKernelEx` 加载内嵌 CUBIN；另一路走 Triton | `trimul_sm107`（CuTe-DSL `sm_107a`）/ `output_tail_sm100(.sm103)` / `apb_block_sm100` / `dual_gemm_x_x` / `a5_projection_sm90` 等 + `trimul_sm120_projection`(Triton) | x `[B,S,S,Cz]` contiguous bf16（或 BF16 autocast 下 fp32）；`c_hidden` 常见 128/256；参数 contiguous | **needs-CUTLASS** + **NVIDIA-only** |
| 11 | `triangle_mxfp8_einsum`（+`_cutlass`、`_select_backend`、`_supported`） | `triangle_mxfp8_einsum_torch.py:144` / `:185` / `:120` / `:108` | `kernelcatcher::triangle_mxfp8_einsum_cutlass::run_forward` | `triangle_mxfp8`（PTX 里 **仅 1 个**，`sm_100f`） | payload uint8 `[2D,B,S,S]`、scale UE8M0 swizzled、S%32==0、**cc major==10** | **needs-CUTLASS** + **NVIDIA-only** |
| 12 | `fused_sigmoid_gated_dual_gemm`（+`_dual_x`、`*_mxfp8`） | `gated_gemm_torch.py:1075` / `:1128` | 无 C 符号（Triton） | `fused_sigmoid_gated_dual_gemm_forward_kernel`（`gated_gemm_triton.py:31`） | x `[B,N,K]`、w1/w2 `[N,K]`、mask `[B,N]`；bf16/fp16/fp32 | **portable**（mxfp8 变体 NVIDIA-only） |
| 13 | `pairformer_combined_triangle_multiplication` | `pairformer_triangle_multiplication.py:475` | 无 C 符号（Triton） | `pairformer_triangle_multiplication.py`（triton 包） | `normalized` bf16 非仿射 LN(eps=1e-5) 输出，`[B,I,J,256]` | **portable** |
| 14 | `sleep` | `_sleep.py:16` / `:52` | `kernelcatcher::gpu_utilities::run_sleep` / `run_synchronize` / `record_event` / `event_elapsed` | `misc`(2) | seconds fp32 标量；input 任意 | **portable**（仅测试用） |

> 表内计数来自 `decomp/inventory/kernels.csv`（14 个 family / 998 条 kernel）。`fmha_cudnn` 占 443 条，是唯一体量上真正昂贵的部分。

**证据**：`decomp/wheel-torch/cuequivariance_ops_torch/__init__.py:17-42`；`decomp/wheel-torch/cuequivariance_ops_torch/_ext/__init__.py:12`；`decomp/wheel-torch/cuequivariance_ops_torch/utils.py:177-207`；`decomp/inventory/kernels.csv`（`family` 列）；`/tmp` 内 `nm -D libcue_ops.so`（`run_indexed_linear_B/C`、`run_uniform_1d_cuda`、`triangle_mxfp8_einsum_cutlass::run_forward`、`cudnn_fmha::run_fmha*`、`segmented_transpose<T>`、`fused_tensor_product_{fwd,bwd,bwd_bwd}<T...>`）。

---

## 2. 逐算子

### 2.1 `fused_tensor_product` — 通用分段张量积

**签名**（`fused_tensor_product.py:878`）

```
fused_tensor_product(in0, in1, in2,
    csr_fwd, csr_dA, csr_dB, csr_dC,
    off_fwd, off_dA, off_dB, off_dC,
    cg_fwd, cg_dA, cg_dB, cg_dC,
    connection_mode: int, output_stride: int) -> Tensor
```

**输入输出形状**：`in0/in1/in2` 与输出都是 2-D `[B_i, stride_i]`；`out = torch.empty((B, output_stride))`，dtype = `in0.dtype`。批大小由 `get_batch_size` 决定：**按 in0→in1→in2 顺序，第一个 `shape[0] != 1` 且 `shape[1] != 0` 的 operand 定义 B；其余 operand 的 `shape[0]` 必须等于 B 或 1**。`shape[0]==1` 即该 operand 在整个 batch 上共享（广播）；`shape[1]==0` 表示该 operand 未使用（op3 路径传入的 `torch.empty((0,0))` dummy）。

**路径表（主机侧预算，kernel 只吃扁平偏移）**：

- `path_offsets`：int32 `[num_paths, 8]`，列为 `(o_A, o_B, o_C, o_O, U, V, W)`；不存在的模式填 `-1`。
- `path_csr_offsets`：int32 `[num_segments+1]`，把 path 按输出段分组的 CSR 指针。
- `path_cg_values`：fp32 或 fp64 `[num_paths]`（寄存器里以 int32/int64 位存，避开 `.to(dtype)` 的精度改写）。

**精确数学式**（一般形式，逐个 path 累加；`o·` 为段偏移，`U_k,V_k,W_k` 为该 path 的段内尺寸）：

```
for k in 0..num_paths-1:
  for u in 0..U_k-1, v in 0..V_k-1, w in 0..W_k-1:
    out[b, o_O(k) + w] += cg_k
        * A[b, o_A(k) + idx_A(u,v,w)]
        * B[b, o_B(k) + idx_B(u,v,w)]
        * C[    o_C(k) + idx_C(u,v,w)]
```

三个 `idx_*` 由 ConnectionMode 决定；对最常见的 `kUVW` 即

```
out[b, o_O+w] = Σ_k cg_k Σ_{u<U_k} Σ_{v<V_k} A[b, o_A+u]·B[b, o_B+v]·C[o_C + u·V_k·W_k + v·W_k + w]
```

这也正是任务里 `out[b,u,w] = Σ_v Σ_k A[b,u,v]·B[b,v,w]·CG[k]` 的**分段版**：`u,v` 是段内自由指标，`w` 是输出段内自由指标，`k` 是 path（CG 系数）。注意 **单条 path 内只有 3 个因子**，没有"多操作数相乘"——`op4` 的第三个输入 `C` 就是携带 CG 的权重 operand，`op3` 没有它。

**stride 假设**：Python 侧 `maybe_detach()` 做 `.detach().contiguous()`，所以 kernel 只面对 contiguous 2-D；一切"步长"都被折进 `path_offsets` 的段偏移里，kernel 不做 stride 运算（`tp_data_sizes` 里只有 `stride_a/b/w/o` 四个扁平长度 + `shared_a/shared_b/shared_w` 三个布尔）。

**fp 累加**：`MathT` 由 `math_dtype` 决定 —— fp16/bf16/fp32 存储一律 `MathT=float`（fp32 累加），fp64 存储必须 `MathT=double`；`float` 存储 + `double` 数学也支持（`tp_info<double>` 实例存在）。存储类型四路必须一致（`extern template` 只实例化了 5 种全同组合）。

**后端**：纯 CUDA SM kernel（`fused_tensor_product_fwd_kernel<DataT..., ConnectionModeT mode, int 8, bool>`），SASS 里只有 `IMAD/LDG/FFMA`，**无 HMMA/wgmma/tcgen05**，且有独立的 `*_fallback_*` 实现（当某 mode/尺寸没有专用实例时用）。

**证据**：`fused_tensor_product.py:199-231`（batch/stride 推断）、`:239`（fwd custom op）、`:301`（bwd）、`:396`（bwd_bwd）、`:995-1050`（op4 的 `dims_dict` 与 path 表构造）、`:1209-1275`（op3 同，含 `dummy = torch.empty((0,0))`）；`decomp/wheel-ops/cuequivariance_ops/common/common.hpp:20-33`（`tp_info`）、`:37-52`（`ConnectionModeT`）；`decomp/wheel-ops/cuequivariance_ops/equivariance/fused_tensor_product.cuh:19-32`（`tp_data_sizes`）；`fused_tensor_product.cuh:105-297`（5×3 = 15 个 `extern template`）；`decomp/wheel-ops/cuequivariance_ops/common/common.hpp:37`；SASS dump `decomp/sass/libcue_ops.sm100.sass.xz` 第 74144 行（`ConnectionModeT)8` 实例，指令直方图 IMAD 142 / LDG 20 / FMUL 3 / FFMA 1）与第 104086 行（`ConnectionModeT)0` 即 `kUVW`，IMAD 149 / LDG 15 / FFMA 5 / FADD 1），两者均无 HMMA/wgmma/tcgen05。

### 2.2 11 种 `ConnectionModeT` 的语义

`ConnectionModeT` 是 `enum class : uint8_t`，值 0..10（`common.hpp:37`）。Python 用**名字字符串**映射（`fused_tensor_product.py:25-51`），再 `getattr(ops.ConnectionMode, name)` 传给 C++。每个 mode 决定三件事：**哪个索引由哪个 operand 提供（即哪个 operand 变成批索引/被共享）**、输出段的形状、以及内层循环的嵌套次序。

下表中 `A/B/C` 依次是 `in0/in1/in2`，`O` 是输出；`c` 是该 path 的标量系数；`1` 表示"该 operand 退化为长度 1（共享段）"。

| id | 名字 | 对应 subscript（op4 / op3） | 数学式 | 交换/共享语义 |
|---:|---|---|---|---|
| 0 | `kUVW` | `u_v_uvw_w` | `O[b,w] = Σ_{u,v} A[b,u]·B[b,v]·C[u,v,w]` | 三者全批索引；tensor-core 型全连接 TP |
| 1 | `k1VW` | `_v_vw_w` | `O[b,w] = Σ_v B[b,v]·C[v,w]` | **A 换成共享**（U 球谐，dim 1，全 batch 复用） |
| 2 | `kU1W` | `u__uw_w`, `u__uv_v` | `O[b,w] = Σ_u A[b,u]·C[u,w]` | **B 换成共享/dummy**（V 球谐）；`C` 是 `[u,w]` 或 `[u,v]` 矩阵，二者共用同一 kernel |
| 3 | `kUVU` | `u_v_uv_u`（别名 `u__u_u`） | `O[b,u] = A[b,u]·Σ_v B[b,v]·C[u,v]` | 输出取 A 的 u 索引（两两打点后按 A 缩放） |
| 4 | `kUVV` | `u_v_uv_v` | `O[b,v] = B[b,v]·Σ_u A[b,u]·C[u,v]` | 输出取 B 的 v 索引 |
| 5 | `kUUW` | `u_u_uw_w` | `O[b,w] = Σ_u A[b,u]·B[b,u]·C[u,w]` | A、B **共享同一 u 索引**（逐元素积后再投影） |
| 6 | `kUUU` | （op3）`u_u_u` | `O[b,u] = c·A[b,u]·B[b,u]` | 纯逐元素；无收缩 |
| 7 | `kUVUV` | （op3）`u_v_uv` | `O[b,u,v] = c·A[b,u]·B[b,v]` | FullTP 无权重 = 外积；输出段 = `u*v` |
| 8 | `k1V1V` | （op3）`_v_v` | `O[b,v] = c·A[0]·B[b,v]` | **A 换成共享**（标量缩放） |
| 9 | `kU1U1` | （op3）`u__u` | `O[b,u] = c·A[b,u]·B[0]` | **B 换成共享**（标量缩放） |
| 10 | `kUUVV` | （op3）`u_uv_v` | `O[b,v] = Σ_u A[b,u]·B[u,v]` | "Linear"：权重非批，等价 GEMV/GEMM |

注意：

1. **共享与否是运行期属性**，不是 mode 常量。C++ 从 `tp_data_sizes.shared_{a,b,w}` 读取，而该布尔由 Python 侧"`shape[0]==1`"推导；所以 `k1VW`/`kU1W` 也可以喂批索引的 A/B，只是失去"球谐只算一次"的意义。
2. `op3` 路径**必须**传一个 `torch.empty((0,0))` 的 `in2`（`fused_tensor_product.py:1286`），其 `dtype` 在选符号时被替换成 `out.dtype`（`:269`）；这是 `get_batch_size` 里 `shape[1]==0` 分支的唯一用途。
3. mode 8/9 与 6 的区别仅在于"乘一个全局标量" vs "逐元素"，移植时可共享同一收窄逻辑，但段长表不同。

**证据**：`decomp/wheel-ops/cuequivariance_ops/common/common.hpp:37-52`；`fused_tensor_product.py:25-56`（`op4_mode_mappings`/`op3_mode_mappings`/`mode_is_op4`）；`fused_tensor_product.py:995-1015`（op4 的 `dims_dict` 与 `u/v/w` 抽取：`(u_op_idx, v_op_idx, w_op_idx)`）；`fused_tensor_product.py:1209-1215`（op3 的 `dims_dict`，只有两个索引）；`src/upstream-0.14.0/cuequivariance/cuequivariance/segmented_polynomials/subscripts.py:20-34`（substring 中 `_` 等价 `,`）；`src/upstream-0.14.0/cuequivariance_torch/cuequivariance_torch/primitives/segmented_polynomial_fused_tp.py:114-130`（11 个受支持 subscript 的白名单）。

### 2.3 `segmented_transpose`

**签名**：`segmented_transpose(tensor, segment_info, input_contiguous_as_info: bool) -> Tensor`

**形状**：`tensor` 与输出同形 `[B, S]`；`segment_info` int32 `[num_segments, 4]`，每行 `(offset, u, v, -1)`，`offset` 为该段在特征轴上的起点，`u*v` 为段长。

**数学式**（逐段做一次 `u×v ↔ v×u` 转置，段间不跨越）：

```
if input_contiguous_as_info:
    out[b, off + j*u + i] = in[b, off + i*v + j]      # (u,v) -> (v,u)
else:
    out[b, off + i*v + j] = in[b, off + j*u + i]
```

反向传播直接复用同一算子并翻转标志位（`segmented_transpose.py:52-64`），说明该变换是**对合**。

**stride 假设**：输入 contiguous；只在段内重排，`B` 维步长不变。**fp 累加**：无累加，纯搬运（位保真）。**后端**：CUDA。

**证据**：`segmented_transpose.py:19-43`（custom op 与调用）、`:52-64`（bwd 翻转 flag）；`decomp/wheel-ops/cuequivariance_ops/equivariance/segmented_transpose.cuh:13-21`（`segment_info`/`num_segments`/`input_contiguous_as_info` 形参）；`src/upstream-0.14.0/cuequivariance_torch/cuequivariance_torch/primitives/transpose.py:155-183`（info 布局 `[offset,u,v,-1]` 与 fx 参考实现）。

### 2.4 `indexed_linear`

两个内核，语义互补：

**B**：`(Z,u) × (C,u,v)|(C,v,u) → (Z,v)`

```
out[z, vv] = coeff · Σ_u A[z,u] · B[c(z), u, vv]        # transpose_B=False
out[z, vv] = coeff · Σ_u A[z,u] · B[c(z), vv, u]        # transpose_B=True
```

**C**：`(Z,u) × (Z,v) → (C,u,v)`

```
out[c, uu, vv] = coeff · Σ_{z : seg(z)=c} A[z,uu] · B[z,vv]
```

`counts` int32 `[C]` 给出每段长度，`Z = Σ counts`。`counts` 到 `c(z)` 的映射由 `index_grouping` kernel + CUB 前缀和算出，随后用 **`cublasGemmGroupedBatchedEx`** 做分组批 GEMM。workspace 大小 `C*(3*sizeof(void*)+sizeof(int)) + cub_temp_bytes + 256`。

**stride 假设**：`A` `[Z,u]`、`B` `[C,u,v]`、`out` `[Z,v]` 全部 contiguous（Python 侧 `.contiguous()`），`B` 的 `u/v` 允许用 `transpose_B` 换轴而不做拷贝。**fp 累加**：由 `compute_type` 交给 cuBLAS（fp32/TF32）。**后端**：CUDA + cuBLAS。

Python 外层 `indexed_linear(A,B,counts,u,v,C,Z,subscripts,coeff)` 会把 6 种下标写法归一（必要时交换 `A/B` 与 `u/v`），再分派到 B 或 C。

**证据**：`indexed_linear.py:25-97`（B，含 docstring 里的 `(Zu, Cuv/Cvu) -> Zv`）、`:99-170`（C）、`:206-300`（下标归一）、`:303-370`（反向：B↔C 互转）；`decomp/wheel-ops/cuequivariance_ops/equivariance/indexed_linear.hh:14-58`（workspace 公式、`KC_INDEXED_LINEAR_DECL_ARGUMENTS`、`run_indexed_linear_B/C` 的 `ptr_A Zu / ptr_B Cuv / ptr_C Zv` 注释）；`readelf -d libcue_ops.so` 的 `NEEDED libcublas.so.13`。

### 2.5 `uniform_1d` — 运行时 JIT 的分段多项式

**签名**（`uniform_1d.py:87`）：一个超长参数表，可读作

```
uniform_1d(name, math_dtype, operand_extent, num_inputs, num_outputs, num_index,
           buffer_dim[], buffer_num_segments[], batch_dim[], index_buffer[],
           dtypes[], num_operations, num_operands[], operations[],
           num_paths[], path_indices_start[], path_coefficients_start[],
           path_indices[], path_coefficients[], batch_size, tensors[]) -> List[Tensor]
```

**形状**：`buffer_dim[i] == 1`（`Dimension::kOneDimensional`）时每个 buffer 是 `[B_i, operand_extent * num_segments]`；`== 0`（`kScalar`）时是 `[B_i, num_segments]`。输出首维按 `batch_dim` 取 `1 / batch_size / index_extent`。

**语义**：与 2.1 同一个"分段多项式"模型，但**没有 ConnectionMode 枚举**——每条 operation 直接以整数算子表 `operations[]`（每 operation 含 `num_operands[i]` 个整数）描述"哪些 buffer 以什么方式相乘"，`batch_dim` ∈ {`kBatched=0`, `kShared=1`, `kIndexed=2`} 决定每个 buffer 的批轴是"等于 b / 恒为 0 / 经索引缓冲间接寻址"。

```
for each operation o with operands (i1..in) and paths p:
  out[o][b_o, seg] += c_p · Π_j in_{i_j}[ idx(b_o), seg ]
```

**stride 假设**：buffer contiguous，`[B, N]` 两维；段长均匀（"uniform"= 每段同长），所以只需 `operand_extent * num_segments`。**fp 累加**：`math_dtype`（fp32/fp64），存储可为 fp16/bf16。**后端**：NVRTC 现场编译 + 句柄缓存（`compile_uniform_1d_cuda` → `int64 handle`，`execute_uniform_1d_cuda(handle, first_batch_size, ...)`），另有 CPU 参考路径 `run_uniform_1d_cpu`。

**证据**：`uniform_1d.py:19-24`（`BATCH_DIM_*` 常量）、`:31-85`（`_handle_batch_dim_auto`）、`:87-135`（custom op）、`:170-206`（调用 `ext.uniform_1d.run`）；`decomp/wheel-ops/cuequivariance_ops/equivariance/uniform1d/api.hh:22-53`（`Dimension`、`KC_UNIFORM_1D_PROBLEM_ARGUMENTS`、三个入口）；`.../uniform1d/batch_dimension.hh:38-50`（`BatchDimension` 三值与递归索引定义）；`.../common/dtypes.hh:13-21`。

### 2.6 `layer_norm_transpose`

**签名**：`layer_norm_transpose(x, w, b, eps=1e-5, layout="bnd->bnd", elementwise_affine=True) -> (out, mean, rstd)`

**形状**：`layout ∈ {bnd->bnd, bdn->bnd, bnd->bdn, dbn->bnd, bnd->dbn}`（`Layout` 枚举 0..4）；输入按 layout 解释成 `(B,N,D)`，`out` 一定 contiguous 且与 `x` 同 dtype；`mean/rstd` 是 fp32 `[B,N]`；`w,b` 为 `[D]`。

**数学式**：

```
μ[b,n]    = (1/D) Σ_d x[b,n,d]
rstd[b,n] = 1 / sqrt( (1/D) Σ_d (x[b,n,d]-μ)^2 + eps )
y[b,n,d]  = (x[b,n,d]-μ[b,n]) · rstd[b,n] · w[d] + b[d]
```

**stride 假设**：输入可以是非 contiguous 的三种布局之一（这正是算子存在的理由：省掉一次显式 transpose），但 kernel 按 layout 常量算出步长；`out` 始终 `[B,N,D]` contiguous。**fp 累加**：统计量 fp32（`mean/rstd` 恒 fp32），`NEEDS_INT64 = B*N*D >= 2**31-1` 时切 64 位索引。**后端**：Triton（单趟 / 分块两套 kernel）。

**证据**：`fused_layer_norm_torch.py:131-190`（forward 与 kernel 选择）、`:196-243`（`_into`）、`:246-307`（反向，含 `NEEDS_INT64`）、`:406`（公开入口）；`decomp/wheel-ops/cuequivariance_ops/triton/fused_layer_norm_triton.py:17-31`（`Layout` 与 mask 标志）、`:34/:121/:285/:398`（四个 kernel）。

### 2.7 `triangle_attention`

**签名**（`triangle_attention.py:1453`）：

```
triangle_attention(q, k, v, bias, mask=None, kv_lengths=None, scale=None,
                   return_aux=False, fast=False) -> Tensor | (Tensor, lse, max)
```

**形状**（5-D，前面缺维会被 `ensure_dims` 补 1）：`q,k,v` `[B,N,H,S_qo,D]`（`k,v` 的序列维是 `S_kv`），`bias` `[B,1,H,S_qo,S_kv]`，`mask` `[B,N,1,1,S_kv]` bool，输出 `[B,N,H,S_qo,D]`，`lse`/`max` fp32 `[B,N,H,S_qo]`。

**数学式**：

```
s[b,n,h,i,j] = scale · Σ_d q[b,n,h,i,d] · k[b,n,h,j,d] + bias[b,0,h,i,j] + (mask[b,n,0,0,j] ? 0 : -inf)
p            = softmax_j s
o[b,n,h,i,d] = Σ_j p[b,n,h,i,j] · v[b,n,h,j,d]
lse[b,n,h,i] = log Σ_j exp(s - max)  + max
```

`scale` 默认 `1/sqrt(D)`；`kv_lengths` 是 `mask` 的等价前缀长度表示（`mask_to_kv_lengths` 生成），二选一。

**后端选择**（4 条，`FwdBackend`）：`GENERIC=0` / `SM100F=1` / `SM120F=2` / `SM107A=3`，由 `ops.should_use_sm100f_fwd / sm107a / sm120f` 逐条判定；反向同理（`should_use_sm100f_bwd / sm120f_bwd`）。所有后端都在 `cudnn_fmha` 命名空间里，但**是随 wheel 编译进来的私有实现，不依赖 `libcudnn.so`**（`readelf -d` 无 cudnn 依赖）。

**dtype 约束（由实例化符号直接可读）**：`run_fmha<T>` 有 `float / __half / __nv_bfloat16`；`run_fmha_sm100<T>` 只有 `__half / __nv_bfloat16`；`run_fmha_sm107<T>` 只有 `__nv_bfloat16`；`run_fmha_sm120<T>` 只有 `__half / __nv_bfloat16`。**fp 累加**：softmax 与 PV 累加均 fp32（`softmax_lse`/`softmax_max` 恒 fp32）。

**stride 假设**：SM100F 允许 TMA-compatible 布局（`_vectorizable_layout_ok`），并要求 base pointer 16 字节对齐；GENERIC/SM120F 要求 q/k/v/bias contiguous；输出沿用 `q` 的 stride 集合。

**证据**：`triangle_attention.py:41-47`（`FwdBackend`）、`:1144-1152`（`ensure_dims`）、`:1155-1290`（custom op：`o = empty_like(q)`、`ops.triangle_attention(...)`）、`:1453-1560`（公开签名与形状校验）、`:496-556`（后端选择）；`triangle_attention.py:1577-1590`（`bias (B,1,H,Sqo,Skv)` 断言）；`nm -D libcue_ops.so` 的 `run_fmha{,_sm100,_sm107,_sm120}<T>` 实例化列表；`decomp/inventory/kernels.csv` 的 `fmha_cudnn` 443 行。

### 2.8 `mask_to_kv_lengths`

`mask (B,N,1,1,K) bool → lengths (B,N) int32`：`lengths[b,n] = mask[b,n,0,0,:].sum()`；要求 mask 是**右填充前缀形状**（`True` 连续出现在左侧），否则报错。

**证据**：`triangle_attention.py:756-783`。

### 2.9 `pair_repr_to_attention_bias`

**签名**：`pair_repr_to_attention_bias(z, mask, w_proj_z, b_proj_z, w_ln, b_ln, num_heads, multiplicity, eps=1e-5, inf=1e6, return_z_proj=False, is_cached_z_proj=False) -> (bias, z_proj)`

**形状**：`z [B,U,V,Dz]` → `bias [B*M, H, U, V]`；`w_proj_z [H, Dz]`；`mask [B,U]` 或 `[B*M,U]`；`is_cached_z_proj=True` 时 `z` 已是 `[B,H,U,V]`，跳过 LN+投影。

**数学式**：

```
z̃[b,i,j,:]      = LayerNorm(z[b,i,j,:]; w_ln, b_ln, eps)
z_proj[b,h,i,j]  = Σ_d z̃[b,i,j,d]·w_proj_z[h,d] + b_proj_z[h]
bias[b·M+m,h,i,j] = z_proj[b,h,i,j] + (1 - mask[b·M+m,i]) · (-inf)
```

`multiplicity M` 把单份 pair 投影复用到 `B*M` 个 single-repr 副本上。**fp 累加**：投影 dot 用 fp32 操作数并遵循 `torch.set_float32_matmul_precision`。**后端**：Triton（B200/B300 上 H≤32、Dz≤512 走 fused 版本，其余走通用 Triton；CUDA FP64 退回原生 PyTorch）。

**证据**：`pair_repr_to_attention_bias.py:205-267`（签名与 docstring）、`:222-239`；`decomp/wheel-ops/cuequivariance_ops/triton/pair_repr_to_attention_bias.py:61`（fused fwd）、`:256`（general）、`:423`（from_normalized）、`:513`（cached）。

### 2.10 `attention_pair_bias`

**签名**（`attention_pair_bias.py:806`）：见源码参数表；核心参数 `single_repr [BM,N,D]`、`pair_repr [B,U,V,Dz]`、`mask [B,N]`、`num_heads H`、`w_ln_a/b_ln_a [D]`、`w_proj_{q,k,v,g} [H·DH, D]`、`w_proj_o [D, H·DH]`、`w_proj_z [H, Dz]`、`w_ln_z/b_ln_z [Dz]`、`inf`、`eps`、`attn_scale`、`norm_kind ∈ {layer_norm, rms_norm}`。

**数学式**：

```
a            = Norm(single_repr)                          # [BM,N,D]
q,k,v,g      = a·W_q^T+b_q, a·W_k^T+b_k, a·W_v^T+b_v, a·W_g^T+b_g     # [BM,N,H·DH]
z̃            = Norm(pair_repr)·W_z^T + b_z                # [BM,H,N,N]（含 multiplicity 复用）
s            = attn_scale · q k^T + z̃ + (1-mask)·(-inf)
p            = softmax_j s
o            = p·v                                        # [BM,N,H,DH] -> merge -> [BM,N,H·DH]
out          = ( σ(g) ⊙ o )·W_o^T + b_o                   # [BM,N,D]
```

`attn_scale` 缺省 `1/sqrt(DH)`；`inf` 是掩码惩罚幅度（默认 1e6，不是 `float('-inf')`）。注意 **`w_ln_z`/`b_ln_z` 是 pair 的归一化参数（长度 Dz）**，不是输出端 LN。

**后端**：三条 —— (a) 整算子 fused flash（`torch.ops.cuequivariance.apb_flash_forward`，Triton）；(b) pair 分离 + `F.scaled_dot_product_attention`（`sdpa_kernel` 优先 `CUDNN_ATTENTION`）；(c) 原生 PyTorch。`fast` 语义见 `triangle_attention`。

**证据**：`attention_pair_bias.py:806-1000`（签名与 shape docstring，`:860-900` 为 `w_proj_q/o/z`、`w_ln_z` 的确切形状，`:824` 为 `inf: float = 1e6`）、`:1424-1444`（flash 路径调用）、`:1533-1575`（sdpa 路径 + gate + o-proj）；`_apb_flash_runtime.py:503`（`cuequivariance::apb_flash_forward` 注册）、`:477`（调用点）。

### 2.11 `triangle_multiplicative_update`

**签名**（`triangle_multiplicative_update.py:3832`）：`x [B,S,S,Cz]`（contiguous bf16；BF16 autocast 下可为 fp32），`direction ∈ {outgoing, incoming}`，`mask [B,S,S]`（任意实数或 bool），`norm_in_* / p_in_* / g_in_* / norm_out_* / p_out_* / g_out_*`，`eps`，`precision`。

**数学式**（参考实现 `_tri_mul_torch`，是全部 kernel 的语义定义）：

```
x̂            = LayerNorm(x; w_in, b_in, eps)                       # 统计量 fp32
a_p,b_p      = split( x̂·W_p^T + b_p , 2 )                         # W_p: [2Ch, Cz]
a_g,b_g      = split( x̂·W_g^T + b_g , 2 )
a            = a_p ⊙ σ(a_g) ⊙ mask
b            = b_p ⊙ σ(b_g) ⊙ mask
u[i,j,c]     = Σ_k a[i,k,c]·b[j,k,c]      # outgoing
u[i,j,c]     = Σ_k a[k,i,c]·b[k,j,c]      # incoming
u            = LayerNorm(u; w_out, b_out, eps)                     # 统计量 fp32
out          = ( u·W_po^T + b_po ) ⊙ σ( x̂·W_go^T + b_go )
```

**返回值只有 update，不含残差**（`out` 与 `x` 相加由调用方负责；`pairformer_combined_triangle_multiplication` 的 docstring 明确说明）。

**形状约束**：`c_hidden` 常用 128/256；`S` 任意但非 8 倍数的行会走 padding 路径；`x` 必须 contiguous（加速路线强制）。**fp 累加**：LN 统计量 fp32、GEMM 用调用方 dtype（bf16 输入 → tensor core bf16×bf16→fp32）。

**后端（4 条并行实现）**：
1. **CuTe-DSL / CUBIN**：`trimul_sm107`（`--gpu-arch sm_107a`，`nvidia-cutlass-dsl==4.8.0` 生成，CUBIN 内嵌在扩展里，用驱动 API `cuLibraryLoadData`/`cuLaunchKernelEx` 加载），另有 `output_tail_sm100(.sm103)`、`apb_block_sm100`、`dual_gemm_x_x`、`a5_projection_sm90`、`post_a5_contract_ln2_sm90` 等 family。
2. **Triton**：`trimul_sm120_projection_triton`（`sm_120` 的融合投影）、`trimul_ln1_vjp_triton`。
3. **CUTLASS mxfp8**：见 2.12（`precision="mxfp8"`，仅推理）。
4. **参考公式**：`_tri_mul_torch`，任何未被 owner 接纳的调用都走它。

**证据**：`triangle_multiplicative_update.py:325-401`（`_contraction_operands`：4 路投影 concat 成一次 GEMM + gate + mask）、`:403-427`（`_reference_update`，`outgoing: x[i,j]=Σ_k a[i,k]b[j,k]`、`incoming: x[i,j]=Σ_k a[k,i]b[k,j]`）、`:429-495`（`_tri_mul_torch` 完整公式，含 `statistics = float64 if x.dtype==float64 else float32`）、`:3832-3860`（签名）、`:4043-4062`（dispatch 与返回）；`trimul_sm107/toolchain.py:23-33`（`DSL_VERSION="4.8.0"`、`GPU_ARCH="sm_107a"`、`nvidia-cutlass-dsl`）；`cubin_provenance.py:14-30`（CUBIN 内嵌 + manifest）。

### 2.12 `triangle_mxfp8_einsum`

**签名**：`triangle_mxfp8_einsum(payload, scale, direction) -> bf16 [D,B,S,S]`；`_cutlass` 版本直接吃 `uint8` payload。

**形状**：`payload [2D, B, S, S]`（fp8 打包，前 `D` 个通道是 a、后 `D` 个是 b），`scale` 为 UE8M0 的 swizzled 布局（行按 128 补齐、列按 4 补齐，`stride = B·padded_rows·padded_cols`），输出 `[D,B,S,S]` bf16。

**数学式**：与 2.11 的收缩段相同（`out[c,i,j] = Σ_k a[c,i,k]·b[c,j,k]`，direction 决定 `k` 是列还是行），但两个操作数是 **MXFP8（E4M3 + 32 元素共享 UE8M0 指数）**，块缩放后累加，最后反量化到 bf16。

**约束**：`S % 32 == 0`，`device` 的 compute capability **major 必须为 10**（sm_100/103；sm_120 不行）。**fp 累加**：fp32（tensor core fp8 MMA）。

**证据**：`triangle_mxfp8_einsum_torch.py:21-40`（形状与 `channels//2` 输出）、`:64-70`（`payload`/`seq_i==seq_j`/`channels%2==0` 校验）、`:88-118`（`_is_sm100_family_device` 的 `major == 10`、`_cutlass_swizzled_scale_stride`、`seq%32==0`）；`decomp/wheel-ops/cuequivariance_ops/triangle_mxfp8_einsum_cutlass/tri_mul_mxfp8_cutlass.h:18-25`（`run_forward(payload_u8, scale_u8, out_bf16, dim, batch, seq, stream)`）；`kernels.csv` 中 `triangle_mxfp8` 仅 1 行且 `archs_ptx=sm_100f`。

### 2.13 `fused_sigmoid_gated_dual_gemm`

**签名**：`fused_sigmoid_gated_dual_gemm(x, w1, w2, mask=None, precision=None)` / `..._dual_x(x1, x2, w1, w2, ...)`。

**形状**：`x [B,N,K]` 或 `[B,N·N,K]`，`w1,w2 [N,K]`（dual_gemm 里两个权重同形），`mask [B,N]`，输出 `[B,N,N]`（`dual_x` 与 `_mxfp8` 变体轴序不同）。

**数学式**：

```
out[b,i,j] = ( Σ_k x[b,i,k]·w1[j,k] ) · σ( Σ_k x[b,i,k]·w2[j,k] )      # 无 mask
             × mask[b,j]（若给 mask）
```

**fp 累加**：`acc` 为 tl.float32，`input_precision ∈ {tf32, tf32x3, ieee}` 由 `Precision` 控制。**后端**：Triton。

**证据**：`gated_gemm_torch.py:1075`、`:1128`；`decomp/wheel-ops/cuequivariance_ops/triton/gated_gemm_triton.py:31`（kernel）、`:99-177`（两组 `tl.dot` + precision 分支）；`triton/utils.py:17-27`（`Precision` 枚举）。

### 2.14 `pairformer_combined_triangle_multiplication`

把 incoming + outgoing 两个方向拼成一次推理：输入是**已经做过非仿射 LayerNorm(eps=1e-5)** 的 `normalized [B,I,J,256]` 及其空间转置 `normalized_t`；内部用仿射 middle LayerNorm，**eps = 0.03**（与输入侧 1e-5 不同）；中间 gate 权重 `middle_gate_weight`、输出 `output_weight/output_bias`。返回"输出投影之后、残差/输出 mask 之前"的 update。

**证据**：`pairformer_triangle_multiplication.py:475-513`（docstring 与调用）、`:407`（custom op 注册）。

### 2.15 `sleep`

`sleep(seconds: Tensor, input: Tensor) -> (elapsed_ticks fp32 scalar, input.clone())`；GPU 路径 `ops.sleep.run_gpu` → `kernelcatcher::gpu_utilities::run_sleep`。仅用于基准/测试。

**证据**：`_sleep.py:16-58`；`nm -D libcue_ops.so` 的 `gpu_utilities::run_sleep/run_synchronize/record_event/event_elapsed`。

---

## 3. 哪些算子不能直接移植

### 3.1 `cudnn_fmha`（`triangle_attention` 的全部 4 条路线）

**依赖事实**：`fmha_cudnn` 是 **vendored 私有实现**（`libcue_ops.so` 不 `NEEDED libcudnn`），443 个 kernel 的 PTX 目标分别是 `sm_100f;sm_107f`(49)、`sm_120f`(294)、`sm_107a`(65)、`sm_100;sm_120;sm_121a`(35)。

**不能直接移植的原因**：

1. **架构族后缀 `f`/`a`**：`sm_100f`、`sm_107f`、`sm_120f`、`sm_107a` 是 NVIDIA 的 "family-specific / arch-specific" 编译目标，指令集（含 `tcgen05`、`tma`、cluster）在 PPU 上无对应；这些 PTX 不是可重定向的通用 PTX。
2. **TMA 描述符**：`run_fmha_sm100` 的 lambda 签名里出现 `tma::cudaTmaDesc`（5 个），即 kernel 参数里直接带 TMA descriptor，依赖 `cuTensorMapEncode*` 的 128 字节描述符布局。
3. **softmax 的 warp 级归约 + `-inf` 语义**：`zero_invalid_triangle_attention_rows_sm100` 是独立 kernel 做"空行清零"，与主 kernel 的输出契约耦合（`lse`/`max` 逐位约定），重写必须同时复刻这套 epilogue。
4. **fp32/fp16/bf16 的可用子集不同**：`run_fmha_sm107<T>` 只实例化了 bf16，`run_fmha_sm100/sm120<T>` 只有 fp16/bf16 —— 移植时若图省事统一到一种精度，会与"上游选路"不一致。

**替代方案**：用 `flash-attention`/`xformers`/自研的 PPU attention 顶替，但必须保持 `bias` 加在 logits 上（不是加在 V 上）、`mask` 是 bool 的 `-inf` 语义、以及 `lse` 的 `logsumexp` 定义。

**证据**：`decomp/inventory/kernels.csv`（`fmha_cudnn` 的 `archs_ptx` 分布）；`nm -D libcue_ops.so`（`run_fmha_sm100<__half>` 的参数中含 `cudnn_fmha::strides_t` 与 `tma::cudaTmaDesc` 的 lambda 特化）；`triangle_attention.py:1262-1290`（`ops.triangle_attention` + `zero_invalid_triangle_attention_rows`）。

### 3.2 CUTLASS MXFP8（`triangle_mxfp8_einsum_cutlass`、`triangle_multiplicative_update(precision="mxfp8")`）

1. **E4M3 + UE8M0 块缩放是 Blackwell tensor core 的硬件语义**（每 32 元素共享一个指数），PPU 若无同构 MMA，只能退化成分块反量化 + bf16 矩阵乘，数值与性能都不等价。
2. **scale 的 swizzle 布局**（行补齐到 128、列补齐到 4）是 CUTLASS 的内部 TMA 布局，不是公开契约；跨实现必须重算 stride。
3. **硬性门限 `major == 10`**：`_is_sm100_family_device` 直接判 `compute_capability[0] == 10`，sm_120 被显式排除（注释："the MXFP8 CUTLASS kernel can't run on sm_120"）。

**证据**：`triangle_mxfp8_einsum_torch.py:88-118`、`:120-143`；`decomp/wheel-ops/cuequivariance_ops/triangle_mxfp8_einsum_cutlass/tri_mul_mxfp8_cutlass.h`（唯一对外 ABI 只有 7 个参数，内部完全黑盒）。

### 3.3 CuTe-DSL（`triangle_multiplicative_update` 的 sm90/sm100/sm107/sm120 融合路线）

1. **生成器是 Python 包 `nvidia-cutlass-dsl`，版本钉死 4.8.0**，目标 `--gpu-arch sm_107a`；生成的 CUBIN **内嵌在扩展二进制里**，靠 manifest（`cubin_manifests/<family>.json`）记录 kernel 符号、launch ABI、参数表、smem、CUBIN/source hash。PPU 既跑不了这些 CUBIN，也没有对应的 `--gpu-arch`。
2. **launch ABI 是 NVIDIA 驱动 ABI**：`cuLibraryLoadData` / `cuModuleGetFunction` / `cuLaunchKernelEx` / `cuFuncSetAttribute`（含 `MAX_DYNAMIC_SHARED_SIZE_BYTES`、`NON_PORTABLE_CLUSTER_SIZE_ALLOWED`）—— cluster（CGA）、`tcgen05` TMEM、PDL（programmatic dependent launch）都在 ABI 里。
3. **`sm_107` 家族还带"qualification/gate cell"机制**：`trimul_sm107/manifests/gate_cells_*.json` + `qualification_*.json` 是按 `(32,32)…(512,512)` 实测的准入表，换硬件后这些表全部失效，必须重测。

**可保留的部分**：`_tri_mul_torch` 的参考公式（`triangle_multiplicative_update.py:429`）与 2.11 的数学式是**语义基准**，PPU 上可直接以 Triton/自研 kernel 实现 `a = a_p·σ(a_g)·mask` + 三角收缩 + 输出门控。

**证据**：`trimul_sm107/toolchain.py:23-33`；`cubin_provenance.py:14-41`；`nm -D --undefined-only cuequivariance_ops_torch_ext*.so` 的 `cuLibraryLoadData/cuModuleGetFunction/cuLaunchKernelEx/cuKernelSetAttribute`；`trimul_sm107/manifests/*.json`。

### 3.4 NVRTC（`uniform_1d`）

1. `libcue_ops.so` 有**硬依赖** `NEEDED libnvrtc.so.13`，`uniform_1d` 每次都走 `compile_uniform_1d_cuda`（首次）→ `execute_uniform_1d_cuda`（缓存命中）。`kernels.csv` 里**没有任何 `uniform_1d` family**，因为这个 family 的 kernel 是运行时从 CUDA C 源码编译出来的，AOT 二进制里不存在。
2. NVRTC 只输出 NVIDIA PTX/CUBIN；PPU 需要自己的在线编译栈（或改成模板实例化的 AOT 方案）。
3. `run_uniform_1d_cpu` 是同语义的 CPU 参考路径，可作为**移植验收的 oracle**。

**证据**：`readelf -d libcue_ops.so` 的 `NEEDED libnvrtc.so.13`；`nm -D libcue_ops.so` 的 `nvrtcCompileProgram/nvrtcGetCUBIN/nvrtcDestroyProgram`；`decomp/wheel-ops/cuequivariance_ops/equivariance/uniform1d/api.hh:36-53`；`uniform_1d.py:170-206`。

### 3.5 其他"软"不可移植点（不阻塞，但需处理）

| 项 | 事实 | 处理建议 |
|---|---|---|
| 二进制分发 | `libcue_ops.so` 硬依赖 `libcuda.so.1`、`libcublas.so.13`、`libcublasLt.so.13`、`libnvrtc.so.13` | 要么整体重编，要么只保留 Python 语义、把 4 个 C 入口重写成 PPU kernel |
| `fused_tensor_product` 的模板实例 | 只有 15 个 `extern template`（5 dtype 组合 × 3 方向），**没有混合 dtype** | 移植时先支持"四 operand 同 dtype"，混合 dtype 由 Python 侧 `.to()` 兜底 |
| `-inf` 掩码 | `attention_pair_bias` 用 `inf=1e6`（有限值），`triangle_attention` 用 bool mask → 真 `-inf` | 两者不可互换；移植测试要分别覆盖 |
| Triton 版本 | 包在 import 失败时提示 "install triton==3.3.0" | PPU 后端需锁定对应 Triton/HIP 分支 |

**证据**：`readelf -d libcue_ops.so`；`decomp/wheel-ops/cuequivariance_ops/equivariance/fused_tensor_product.cuh:20-297`；`attention_pair_bias.py:824`（`inf: float = 1e6`）；`__init__.py:100-108`（triton 3.3.0 提示）。

---

## 4. 移植优先级建议（按"语义价值 / 工作量"排序）

1. `fused_tensor_product`（11 mode）—— 覆盖 cuEquivariance 全部 TP 语义，纯 FMA，最容易验证（可用 `src/upstream-0.14.0/cuequivariance_torch/cuequivariance_torch/primitives/segmented_polynomial_naive.py` 作 oracle，它就是 einsum 逐 path 展开）。
2. `segmented_transpose` —— 20 行 kernel，但所有 `mul_ir ↔ ir_mul` 布局转换都靠它。
3. `layer_norm_transpose` / `pair_repr_to_attention_bias` / `fused_sigmoid_gated_dual_gemm` —— 都是 Triton，换后端即可，语义已在 Python 里写死。
4. `indexed_linear` —— 需要 PPU 上的 grouped-batched GEMM 或退化成 per-segment 循环。
5. `triangle_attention` / `triangle_multiplicative_update` —— 语义可照 2.7 / 2.11 重写，性能需另做。
6. `uniform_1d` / `triangle_mxfp8_einsum` —— 最后做；前者可先用 CPU 参考实现顶着，后者可先退回 bf16。

**证据**：`src/upstream-0.14.0/cuequivariance_torch/cuequivariance_torch/primitives/segmented_polynomial_naive.py:110-135`（`formula = ",".join([coeff_subscripts] + operands[:-1]) + "->" + operands[-1]`，逐 path `torch.einsum`）。

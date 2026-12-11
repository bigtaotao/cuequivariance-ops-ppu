# DRIVER-MAP：`cuequivariance_ops_torch` 的 Python → C → kernel 全表

覆盖 `decomp/wheel-torch/cuequivariance_ops_torch/__init__.py` 里 `__all__` 的**全部 44 个导出名**（含 5 个 deprecated 类 stub），
外加"未导出但对外可达"的 `torch.ops.cuequivariance::*`。用于回答一个问题：**这个算子在 PPU 上要怎么落地**。

## 0. 判定码 / 绑定方式 / 怎么自己验

| 判定码 | 含义 |
|---|---|
| `A` | 直接重编译：有 PTX/SASS，可逐行还原（改 `arch`/inline PTX 即可） |
| `B` | 重写：无源码，但契约清楚（如 `uniform_1d` 生成器） |
| `C` | 换库：cuDNN/cuBLAS/CUTLASS 内部实现，用 PPU 等价库替换 |
| `D` | Python 侧重放：Triton/CuTeDSL kernel，用 Triton-for-sail 或纯 torch 重写 |
| `E` | 零成本：纯 Python/无 kernel |
| `F` | 空壳：只需保留 ImportError 消息 |

**绑定方式说明**（三种，别混）：① `nanobind`：`cuequivariance_ops_torch._ext.cuequivariance_ops_torch_ext` 里的 C++ 绑定，
内部 `dlopen` 后 `dlsym` `libcue_ops.so` 的 mangled 符号；② `torch.library`：Python 里注册的 `cuequivariance::*` 自定义 op，
本身可能再调 ①；③ `纯 Python`：不落 kernel。

**怎么判定一个 op 是否真的落到 `.so`**（三条命令，可复现）：

```bash
# 1) torch 扩展里有没有它的 mangled 符号（有 → 真的调 libcue_ops）
strings cuequivariance_ops_torch_ext*.so | grep -c '_ZN13kernelcatcher'
# 2) .so 动态符号表里该族是否存在（例如 segmented_transpose 的 4 个 dtype 实例）
grep -c 'segmented_transpose' decomp/inventory/symbols.txt
# 3) 该族有没有 SASS（有 SASS → 判定码 A 成立；只有 PTX → 仍可 A，但需重编）
python3 -c "import json;d=json.load(open('decomp/inventory/families.json'));print(d['segmented_transpose']['n_with_sm90_sass'])"
```

第 1 条实测结果（本机）：扩展 .so 里共 **26** 条 `_ZN13kernelcatcher…` 全名，去重后覆盖 6 族 ——
`segmented_transpose`(4 dtype)、`fused_tensor_product_fwd/bwd/bwd_bwd`(5 dtype 组合各一)、`run_uniform_1d_cpu/cuda`、
`indexed_linear`(B/C + workspace_size)、`run_sleep`、`triangle_mxfp8_einsum_cutlass::run_forward`。
（证据: `cuequivariance_ops_torch/_ext/cuequivariance_ops_torch_ext.cpython-313-*.so` 字符串表偏移 15484-23552）

需要装包才能验的项见 §6 的复核表。

---

## 1. 主表（`__all__` 全覆盖）

| # | Python op | 绑定 | C 符号 / 落地 | kernel family | 判定 |
|---|---|---|---|---|---|
| 1 | `__version__` | 纯 Python | `_version.py` 常量 | — | `E` |
| 2 | `__git_commit__` | 纯 Python | 同上 | — | `E` |
| 3 | `segmented_transpose` | nanobind → `ops.segmented_transpose` | `kernelcatcher::tensor_product::segmented_transpose<T>`（T=f32/f64/f16/bf16，`segmented_transpose.cuh:12-19`） | `segmented_transpose`(26) + `segmented_transpose_fallback`(8) | `A` |
| 4 | `fused_tensor_product` | nanobind + `torch.library` | `fused_tensor_product_fwd/…bwd/…bwd_bwd<DataA,DataB,W,Out,MathT>`，按 dtype 五元组用 `get_operator_from_module` 动态选实例（`fused_tensor_product.py:262-291`） | `fused_tensor_product_*`(110×3) + `_fallback_*`(55×3) | `A`（fallback 优先） |
| 5 | `FusedTensorProductOp3` | 纯 Python `nn.Module` | 转发到 #4 | 同 #4 | `E`+`A` |
| 6 | `FusedTensorProductOp4` | 纯 Python `nn.Module` | 转发到 #4 | 同 #4 | `E`+`A` |
| 7 | `tensor_product_info_as_ctype` | nanobind | `ops.make_tensor_product_info(csr_offsets, offsets, cg_values)` → `tp_info<MathT>` | 无 kernel（只装箱结构体） | `E` |
| 8 | `int_mappings_to_mode` | 纯 Python dict | int → `ops.ConnectionMode.*` 枚举名（`fused_tensor_product.py:288`） | — | `E` |
| 9 | `SymmetricTensorContraction` | 纯 Python stub | 构造即 `raise ImportError`（`deprecated.py:104-135`） | — | `F` |
| 10 | `TensorProductUniform4x1d` | 纯 Python stub | 同上（复用 #11 的消息，`deprecated.py:53-55`） | — | `F` |
| 11 | `TensorProductUniform1d` | 纯 Python stub | `deprecated.py:24-50`；迁移指向 `method="uniform_1d"` | — | `F` |
| 12 | `TensorProductUniform4x1dIndexed` | 纯 Python stub | 复用 #13 的消息（`deprecated.py:82-84`） | — | `F` |
| 13 | `TensorProductUniform3x1dIndexed` | 纯 Python stub | `deprecated.py:58-80` | — | `F` |
| 14 | `triangle_attention` | nanobind → `ops.triangle_attention` | `cudnn_fmha::run_fmha*`（`run_fmha.h`/`_sm100.h`/`_sm107.h`/`_sm120.h`）+ `zero_invalid_triangle_attention_rows_sm100` | `fmha_cudnn`(443) | `C` |
| 15 | `mask_to_kv_lengths` | 纯 Python | bool mask → `kv_lengths`（`triangle_attention.py:756+`） | — | `E` |
| 16 | `indexed_linear` | nanobind | `run_indexed_linear_B` / `run_indexed_linear_C`（`indexed_linear.hh:44-52`）+ `get_indexed_linear_workspace_size` | `indexed_linear`(1, setup kernel) + `cub`(11) + cuBLAS | `C` |
| 17 | `layer_norm_transpose` | `torch.library`（纯 Triton） | 无 C 符号，`cuequivariance_ops.triton.fused_layer_norm_triton.*` | Triton | `D` |
| 18 | `sleep` | nanobind | `gpu_utilities::run_sleep` / `run_cpu`（CPU 走 `nanosleep`） | `misc`: `sleep_kernel` + `measure_clock_rate_kernel`(2) | `A` |
| 19 | `prepare_triangle_multiplicative_update_inference_projection` | 纯 Python | 预打包/选路，无 kernel | — | `E` |
| 20 | `prepare_triangle_multiplicative_update_training` | 纯 Python | 同上 | — | `E` |
| 21 | `triangle_multiplicative_update` | `torch.library`（Triton + CuTeDSL + 专用 cubin） | 组合 #17/#22/#30 + `cudnn`/`cutedsl` 分支 | Triton + `kf_trimul` cubin | `D`/`C` |
| 22 | `triangle_multiplicative_update_compiled_training_split_parameters` | 纯 Python | 训练切分参数 | — | `E` |
| 23 | `TriangleMultiplicativeUpdateInferenceRoute` | 纯 Python dataclass | 推理路线描述（`trimul_cutedsl_torch.py:15+`） | — | `E` |
| 24 | `triangle_multiplicative_update_inference_route` | 纯 Python | 返回 #23 | — | `E` |
| 25 | `triangle_multiplicative_update_inference_shape_is_supported` | 纯 Python | 形状谓词 | — | `E` |
| 26 | `triangle_multiplicative_update_is_supported` | 纯 Python | 谓词 | — | `E` |
| 27 | `triangle_multiplicative_update_split_parameters` | 纯 Python | 同上 | — | `E` |
| 28 | `triangle_multiplicative_update_training_shape_is_supported` | 纯 Python | 谓词 | — | `E` |
| 29 | `triangle_mxfp8_cutlass_supported` | 纯 Python | `_has_cutlass_binding()` + `seq%32==0` + sm100 家族（`triangle_mxfp8_einsum_torch.py:108-117`） | — | `E` |
| 30 | `triangle_mxfp8_einsum`（+ `tri_mul_mxfp8_einsum_cutlass`） | nanobind | `kernelcatcher::triangle_mxfp8_einsum_cutlass::run_forward` | `triangle_mxfp8`(1, 仅 `sm_100f`) | `C` |
| 31 | `triangle_mxfp8_einsum_cutlass` | 同上 | 同上 | 同上 | `C` |
| 32 | `triangle_mxfp8_select_backend` | 纯 Python | 返回 `"cutlass"`/`"bf16"`（`triangle_mxfp8_einsum_torch.py:120-141`） | — | `E` |
| 33 | `init_triton_cache` | 纯 Python | `cuequivariance_ops.triton.cache_manager` | — | `E` |
| 34 | `TriMulPrecision` | 纯 Python | `cuequivariance_ops.triton.utils.Precision` | — | `E` |
| 35 | `attention_pair_bias` | Triton +（可选）cubin AOT | Triton kernel；sm100 走 `apb_kf_sm100_pair_finalize`/`…_masked_cache_attention`（`apb_kf_sm100_torch.py:534-535`） | Triton + `cubin_manifests/apb_block_sm100*.json` | `D` |
| 36 | `attention_pair_bias_mask_from_normalized` | `torch.library` | `cuequivariance::attention_pair_bias_mask_from_normalized`（Triton） | Triton | `D` |
| 37 | `attention_pair_bias_from_modules` | 纯 Python 组合 | 组合 #35 | — | `E` |
| 38 | `attention_pair_bias_masked_cache` | 纯 Python 组合（可选 kf cubin） | 不直接注 op：转发 `attention_pair_bias` → `apb_flash_forward` / `apb_kf_sm100_masked_cache_attention` | Triton + cubin | `D` |
| 39 | `attention_pair_bias_shape_is_supported` | 纯 Python | 谓词 | — | `E` |
| 40 | `pair_update_finalize_masked_attention_bias_from_modules` | 纯 Python 组合 | 组合 #41 | — | `E` |
| 41 | `pair_update_finalize_masked_attention_bias` | `torch.library` | `cuequivariance::pair_update_finalize_masked_attention_bias`（Triton） | Triton | `D` |
| 42 | `pair_repr_to_attention_bias` | `torch.library`（纯 Triton） | `cuequivariance::pair_repr_to_attention_bias_triton` | Triton | `D` |
| 43 | `pack_pairformer_grouped_projection` | 纯 Python | 权重重排 `[1024,256]→2×[512,256]`（`pairformer_triangle_multiplication.py:75-90`） | — | `E` |
| 44 | `pairformer_combined_triangle_multiplication` | `torch.library` | 组合 Triton + #17/#22 | Triton | `D` |

**统计**：44 个导出名里 `E` 24 个 + `F` 5 个（29 个无自己的 kernel）、`A` 3 个（可重编译）、`C` 4 个（换库）、`D` 8 个（Triton/CuTeDSL 重放）。
`B`（重写生成器）只有 1 个，但它不在 `__all__` 里 —— 见 §2 的 #45。

> 行 5/6（`FusedTensorProductOp3/4`）标 `E`+`A`：`nn.Module` 外壳是纯 Python，真正干活的是 #4。

---

## 2. 未导出但对外可达的 `torch.ops.cuequivariance::*`

| # | op（`torch.ops.cuequivariance.<name>`） | 绑定 | C 符号 / 落地 | kernel family | 判定 |
|---|---|---|---|---|---|
| 45 | `uniform_1d` | `torch.library` → `ext.uniform_1d.run(...)`（21 个位置参数，无关键字名） | `run_uniform_1d_cuda` / `run_uniform_1d_cpu`；内部 NVRTC 现生成源码 | **无**（JIT-only，PTX 里 0 个） | `B`（重写生成器，见 `UNIFORM1D-CODEGEN.md`） |
| 46 | `fused_gated_dual_gemm` + `_backward` | `torch.library`（纯 Triton） | `gated_gemm_triton.*`（含 mxfp8 变体） | Triton | `D` |
| 47 | `tri_mul_update` | `torch.library` | `triangle_multiplicative_update.py:2631`，转发到 #21 链路 | Triton | `D` |
| 48 | `identity_2` | `torch.library` | 纯拷贝（导出用，`onnx.py:36`） | — | `E` |
| 49 | `layer_norm_transpose_bwd` | `torch.library` | `fused_layer_norm_torch.py:310`，Triton | Triton | `D` |
| 50 | `triangle_attention_mask` / `_nomask` | `torch.library` | `triangle_attention.py:1830-1839`，转发 #14 | 同 #14 | `C` |
| 51 | `triangle_attention_bwd` | `torch.library` | `ops.triangle_attention_bwd` → `run_fmha` bwd 家族 | `fmha_cudnn` | `C` |
| 52 | `indexed_linear_B` / `_C` | `torch.library` | 同 #16 | 同 #16 | `C` |
| 53 | `apb_flash_forward` / `_backward` | `torch.library`（Triton） | `_apb_flash_launch.py` + `cuequivariance_ops.triton._apb_flash_*` | Triton | `D` |
| 54 | `apb_kf_sm100_pair_finalize` / `_masked_cache_attention` | `torch.library` + AOT cubin | `apb_kf_sm100_torch.py`，读 `cubin_manifests/apb_block_sm100{,.sm103}.json` | 专用 cubin（AOT） | `C` |
| 55 | `pair_repr_to_attention_bias_triton{,_backward_recompute}`、`…_layer_norm_projection_backward_fused` | `torch.library` | `_pair_repr_to_attention_bias_triton.py` / `_…_backward.py` | Triton | `D` |
| 56 | `segmented_transpose`（`torch.ops` 侧） | `torch.library` | 转发 #3 | 同 #3 | `A` |
| 57 | `trimul_cutedsl_*` 共 6 个（`projection_training_split_parameters_no_logits`/`tail_projection`/`x0x1_output_tail{,_vjp_producer}`/`x0x1_training_output_tail`/`x0x1_vjp_with_input_gradients`） | `torch.library`（CuTeDSL） | `trimul_cutedsl_*_torch.py`，**纯 Python 生成 CuTe** | CuTeDSL（无 PTX） | `D` |
| 58 | `trimul_{sm100,sm107,sm120}_inference*` / `trimul_kf_inference_projection` / `trimul_output_tail_blackwell` | `torch.library` + AOT cubin | `trimul_sm107/` + `cubin_manifests/{output_tail_sm100,output_tail_sm120,trimul_sm107}.json` | 专用 cubin（AOT，`kf_trimul`） | `C` |
| 59 | `trimul_{ln1_vjp,a1_projection_vjp_owner,post_a5_contract_ln2_vjp}` | `torch.library`（Triton） | `trimul_ln1_vjp.py` / `trimul_a1_projection_vjp.py` / `trimul_post_a5_contract_ln2.py` | Triton | `D` |

---

## 3. kernel family 账本（判断"还剩多少 kernel 要搬"）

数据：`decomp/inventory/families.json`（由 PTX 反推）。**总计 998 个唯一 kernel 名 / 2228 个 arch-entry。**

| family | 数量 | PTX arch | 有 sm90 SASS | 对应 op |
|---|---|---|---|---|
| `fmha_cudnn` | 443 | sm_100/100f/107a/107f/120/120f/121a | 35 | #14 `triangle_attention` |
| `fused_tensor_product_fwd` | 110 | sm_100/120/121a | 110 | #4 |
| `fused_tensor_product_bwd` | 110 | 同 | 110 | #4 |
| `fused_tensor_product_bwd_bwd` | 110 | 同 | 110 | #4 |
| `fused_tensor_product_fallback_fwd` | 55 | 同 | 55 | #4 |
| `fused_tensor_product_fallback_bwd` | 55 | 同 | 55 | #4 |
| `fused_tensor_product_fallback_bwd_bwd` | 55 | 同 | 55 | #4 |
| `segmented_transpose` | 26 | 同 | 26 | #3 |
| `index_grouping` | 11 | 同 | 11 | 无独立入口（被索引路径拉起） |
| `cub` | 11 | 同 | 11 | #16（CUB scan） |
| `segmented_transpose_fallback` | 8 | 同 | 8 | #3 |
| `misc` | 2 | 同 | 2 | #18 `sleep` |
| `indexed_linear` | 1 | 同 | 1 | #16（setup_gemm） |
| `triangle_mxfp8` | 1 | **仅 sm_100f** | 0 | #30/#31 |
| `uniform_1d` | **0** | — | — | #45（JIT-only） |

两条结论：① `fmha_cudnn` 占 44%（443/998），但它只是 #14 一个 op；② `uniform_1d` 一个都没有，
所以"按 PTX 数量估工作量"会**低估 1 个整族**（每 shape 一份，且必须连生成器一起搬）。

---

## 4. arch × backend 矩阵（哪个 GPU 走哪条后端）

四类后端：`cuda`（自研 `libcue_ops.so` kernel）、`triton`（`cuequivariance_ops/triton/*.py`）、
`cutedsl`（CuTe DSL Python，`trimul_cutedsl_*`）、`cudnn`（`cudnn_fmha`）。另外 `cutlass`/`cubin` 属 `cuda` 子类，单独标。

| op | sm_80/86/89 | sm_90 | sm_100/103 | sm_107(Rubin) | sm_120/121 | 依据 |
|---|---|---|---|---|---|---|
| `fused_tensor_product`(#4) | cuda | cuda | cuda | cuda，**必须 Rubin build**，否则抛 `RuntimeError` | cuda | `fused_tensor_product.py:258`（`_require_rubin_build`）；families 里 fwd/bwd/bwd_bwd 各有 sm90 SASS 110 个 |
| `segmented_transpose`(#3) | cuda | cuda | cuda | cuda（**无 guard**） | cuda | `segmented_transpose.py:28` 无 `_require_rubin_build` |
| `indexed_linear`(#16) | cuda+cuBLAS | 同 | 同 | 同（有 guard） | 同 | `indexed_linear.py:68`；`indexed_linear.hh:15-19` |
| `uniform_1d`(#45) | cuda-JIT | cuda-JIT | cuda-JIT | cuda-JIT（有 guard） | cuda-JIT | `uniform_1d.py:110`；`--gpu-architecture=sm_` 由 device CC 现算 |
| `triangle_attention`(#14) | cudnn GENERIC | cudnn GENERIC | cudnn **SM100F**（fwd `D<=256`；bwd 另有 k%8 约束） | cudnn **SM107A**（按 head_dim 选 profile），另需 sm107f fatbin | cudnn **SM120F** | `FwdBackend` 枚举 `triangle_attention.py:42-48`；选路 `:308-388,496+`；Rubin 保护 `_require_rubin_sm100f_build` |
| `layer_norm_transpose`(#17) | triton | triton | triton | triton | triton | 纯 Triton，无 arch 分支 |
| `sleep`(#18) | cuda | cuda | cuda | cuda | cuda | `misc` family，arch 全覆盖 |
| `triangle_multiplicative_update`(#21) | triton | triton | triton + **cutedsl/cubin** 推理路线（精确 `(10,0)`/`(10,3)`） | **sm107 inference** cubin（`cubin_manifests/trimul_sm107.json`） | triton + 融合 Triton dual GEMM（精确 `(12,0)`） | `triangle_multiplicative_update.py:194,968-1053` |
| `triangle_mxfp8_einsum`(#30) | 不可用 | 不可用 | **仅 `sm_100f`** | 不可用 | 不可用 | `families.json`：`triangle_mxfp8` 的 `ptx_archs=["sm_100f"]` |
| `attention_pair_bias`(#35) | triton | triton | triton 或 **kf sm100 cubin**（`(10,0)`/`(10,3)` 白名单） | triton | triton | `attention_pair_bias.py:220,425,488-493` |
| `pair_repr_to_attention_bias`(#42) | triton | triton | triton | triton | triton | 纯 Triton |
| `pairformer_combined_triangle_multiplication`(#44) | triton | triton | triton（+ kf sm100 分支） | triton | triton | `pairformer_triangle_multiplication.py:407-511` |

**读表要点**

1. **只有 7 个导出名会把 `.so` 拉进来**：5 个自研 kernel（`fused_tensor_product` #4 + 它的两个 `nn.Module` 外套 #5/#6、
   `segmented_transpose` #3、`indexed_linear` #16（cuBLAS 为主 + 1 个 setup kernel）、`sleep` #18）
   + 1 个 cuDNN（`triangle_attention` #14）。另有不在 `__all__` 的 `uniform_1d`（#45，同库 JIT）。
   **剩余 37 个导出名完全不需要碰 `.so`**（29 个纯 Python + 8 个 Triton/CuTeDSL）—— 这是移植工作量的第一道分水岭。
2. **`index_grouping`(11) 与 `cub`(11) 是被 `indexed_linear`/索引路径间接拉起来的**，没有独立 Python 入口
   （`families.json` 有、`__init__.py` 无）。
3. **`sm_107` 是雷区**：`_sm107_guard.py` 明说"通用 kernel 会在 Rubin 上 JIT 转发 `compute_100` PTX 并产出**错误结果**"，
   所以 `fused_tensor_product` / `indexed_linear` / `uniform_1d` 三处都显式 guard（`_sm107_guard.py:24-47`）。
   移植到 PPU 时这套 guard 应换成"PPU 只认自己的一份 fatbin"。

---

## 5. 汇总：PPU 落地排序

| 优先级 | 对象 | 数量 | 做法 |
|---|---|---|---|
| P0 | `fused_tensor_product_fwd/bwd/bwd_bwd` + `_fallback_*` | fallback 165 + 优化版 330 | 按 `src/native/ptx/` 已有 PTX 逐行还原，先 fallback 保正确 |
| P0 | `segmented_transpose`(+fallback) | 34 | 访存型，直接重写（`src/native/ptx/segmented_transpose_*` 已备） |
| P1 | `uniform_1d` 生成器 | 1 个生成器 → 每 shape 一份 | `B`：重写生成器 + hgrtc/AOT，见 `UNIFORM1D-CODEGEN.md` |
| P1 | `indexed_linear` | 1 + cub | `C`：acBLAS batched GEMM（`docs/MIGRATION-ZW810E.md` §6 已给子情形表） |
| P2 | `triangle_attention` | 443 | `C`：cuDNN FMHA → FlashAttention-for-sail；acDNN 只支持前向，反向另找 |
| P2 | Triton/CuTeDSL 全家（8 个 `D`） | — | `D`：Triton-for-sail 重放，或先用 `src/torch_fallback` 跑通 |
| — | 29 个 `E`/`F` | — | 直接复用，零 kernel |

---

## 6. 本表的置信度与复核点

| 结论 | 置信度 | 复核办法 |
|---|---|---|
| `__all__` 44 个名字全部覆盖、编号一一对应 | 证据 | `python -c "import cuequivariance_ops_torch as t;print(len(t.__all__))"`（需装 wheel） |
| 每个 op 的 nanobind/dlsym 目标 | 证据 | §0 的第 1 条命令 |
| kernel family 数量与 arch 覆盖 | 证据 | `families.json` 可直接 `json.load` 复算 |
| `triangle_attention` 的 SM100F/SM107A/SM120F 分档条件 | 强推断 | 原厂 `backend_dispatch.cpp` 未随 wheel 发布；本表依据是 Python 侧镜像注释（`triangle_attention.py:360-388,496`）+ `FwdBackend` 枚举值 |
| `trimul` 的 `(10,0)/(10,3)/(12,0)` 白名单 | 强推断 | 同上，依据 `triangle_multiplicative_update.py:194,976-1001` 注释与代码 |
| `apb` 的 kf sm100 准入 | 强推断 | `_sm100_apb_block_kf_admits` 的具体规则在 `_apb_route_policy.py`，未逐行核 |
| `triangle_mxfp8` 仅 `sm_100f` | 证据 | `families.json` 的 `ptx_archs` |
| `uniform_1d` 数量为 0 | 证据 | `decomp/ptx/index.json` 全量 grep `uniform` 命中 0 |

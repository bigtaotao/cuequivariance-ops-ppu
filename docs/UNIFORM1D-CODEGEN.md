# `uniform_1d` 代码生成器契约（把运行时 JIT 变成可移植的 AOT）

`libcue_ops.so` 里的 `uniform_1d` 不是一组 kernel，而是**一个运行时 CUDA 源码生成器 + NVRTC 编译器**。
本文只回答两件事：19 个参数怎么填、生成出来的 kernel 长什么样。

**关键前提**：`.so` 字符串表里保留了原厂生成器的源文件路径与内部标识符，所以下面大部分结构描述**不是猜的**：

```
cuda/equivariance/uniform1d/{api.cu, plan.cu, kernel_generator.cu}
生成代码变量前缀:  tr_idx_   batch_idx_   acc_      循环标签: [u_iter]
线程索引串:        thread_id_in_schedule  =  threadIdx.x
```
（证据: `libcue_ops.so` 字符串表偏移 2844704 / 2845984 / 2848464 / 2849508-2849751 / 2849789；取证脚本见 §6）

⚠️ **PTX 里没有一个 `uniform_1d` kernel**：`decomp/ptx/index.json` 共 998 个唯一 kernel 名、2228 个 entry，
`grep -i uniform` 命中 0；`decomp/inventory/{kernels.csv,res_usage.all.txt}` 同样为 0。
这与 JIT-only 一致，也意味着 **PPU 侧拿不到可 sailify 的 PTX 参考**，只能重写生成器或抓原厂源码。

| 标记 | 含义 |
|---|---|
| **证据** | 头文件原文 / Python 调用点 / `.so` 字符串，可复现 |
| **强推断** | ≥2 条独立证据同向，但无原厂源码直接确认 |
| **推断** | 单一证据 + 逻辑，可能有别的解释 |
| **待证** | 需上 NVIDIA 机器跑一次才能定（§6） |

---

## 1. 19 个参数的语义表

宏：`#define KC_UNIFORM_1D_PROBLEM_ARGUMENTS`（证据: `decomp/wheel-ops/cuequivariance_ops/equivariance/uniform1d/api.hh:22-32`）。
Python 侧镜像构造见 torch / jax 的 `segmented_polynomial_uniform_1d.py`。

| # | 名称 | 类型 | 含义 | 从哪里来 |
|---|---|---|---|---|
| 1 | `name` | `string const&` | kernel 名 + NVRTC cache key 的一部分。反向靠字符串替换造名（`_fwd`→`_bwd`，无则追加 `_bwd`） | `.../primitives/segmented_polynomial_uniform_1d.py:88,171`；`decomp/wheel-torch/.../uniform_1d.py:291-296` |
| 2 | `math_dtype` | `Datatype` | **计算/累加**类型，非 buffer 类型。只接受 fp32/fp64/fp16/bf16 | `math_dtype must be fp32 or fp64 or fp16 or bf16`@2848848；torch 只给 f32/f64（`...:181-186`）；jax 允许 f16/bf16（jax 版 `:156-169`） |
| 3 | `operand_extent` | `int` | **每 segment 的元素数**（唯一的 `u` 维）。所有 1D operand 共享；全 0D 时取 1 | `...:121-155`；`operand_extent must be positive`@2845000、`need operand_extent >= 1`@2849798 |
| 4 | `num_inputs` | `int` | 输入 buffer 数（= `polynomial.num_inputs`） | `...:196-197` |
| 5 | `num_outputs` | `int` | 输出 buffer 数 | 同上 |
| 6 | `num_index` | `int` | 索引 buffer 数（一维整型，长度 = 该索引的 max+1） | `decomp/wheel-torch/.../uniform_1d.py:189-192` |
| 7 | `buffer_dim` | `vector<Dimension>` | 每 buffer：`kScalar=0`（每 segment 一标量）/`kOneDimensional=1`（每 segment 一段 `u`） | `api.hh:20`；`...:189-192` 取 `o.ndim` |
| 8 | `buffer_num_segments` | `vector<int>` | 每 buffer 的 segment 数；决定第 1 维 = `num_segments × (extent if 1D else 1)` | `...:194`；`wheel-torch/.../uniform_1d.py:124-131` |
| 9 | `batch_dim` | `vector<vector<BatchDimension>>` | **逐 buffer 逐 batch 轴**的索引方式（§2） | `batch_dimension.hh:37-50`；`uniform_1d.py:159-166` 把 -1/0/1 映射成枚举 |
| 10 | `index_configuration` | `vector<vector<int>>` | **逐 buffer** 的索引绑定：`>=0` = 用该号索引 buffer，`-1` = 不用 | `index_buffer[%d][%d] = %d is invalid (must be >= -1)`@2845296（双下标 + 允许 -1 ⇒ 是"编号"不是"种类"） |
| 11 | `index_extent` | `vector<int>` | 每个索引 buffer 的 **max_value + 1**（所需长度） | `wheel-torch/.../uniform_1d.py:192` 注释；`...:264-276` 传 `inputs[idx].shape[0]` |
| 12 | `dtypes` | `vector<Datatype>` | **每 buffer（含索引 buffer）** 的 dtype，长度 `num_inputs+num_outputs+num_index` | torch 传 `[map_dtype(t.dtype) for t in tensors]`，`tensors` 末尾即索引张量（`uniform_1d.py:193`）；`dtypes size mismatch`@2845136 |
| 13 | `operations` | `vector<vector<int>>` | ragged：第 i 项 = 第 i 个 op 的 buffer 编号列表，**输出 buffer 必须在里面** | `...:202-203`；`operation does not contain an output buffer`@2845352 |
| 14 | `num_paths` | `vector<int>` | 每个 op 的 path 数 | `...:204`（`stp.num_paths`） |
| 15 | `path_indices_start` | `vector<int>` | 每 op 在 `path_indices` 的起点 = 前缀和 `Σ num_paths[j]*num_operands[j]` | `...:205-209` |
| 16 | `path_coefficients_start` | `vector<int>` | 每 op 在 `path_coefficients` 的起点 = 前缀和 `Σ num_paths[j]` | `...:210-212` |
| 17 | `path_indices` | `vector<int>` | 扁平索引流，**path-major**：`[start + p*num_operands + k]` = 第 p 条 path 第 k 个 operand 的 segment 号 | `...:213-215`，与 #15 的步长自洽 |
| 18 | `path_coefficients` | `vector<double>` | 每条 path 一个 **CG（Clebsch–Gordan）标量** | `...:216-218`；对照 `fused_tensor_product.py:221-231` 的 `path_cg_values` |
| 19 | `batch_sizes` | `vector<int>` | **逐 batch 轴**的尺寸（不是单个数），≥1 个元素 | `batch_sizes must have at least one element (axis 0)`@2844840 |

**入口额外参数**（证据: `api.hh:34-36`）：`buffers`（device 指针，顺序 `[inputs…, outputs…, index…]`，与 `dtypes` 同序）、
`buffer_bytes`（每 buffer 字节数）、`zero_output_buffers`（是否先清零，§3.4）、`stream`。
`compile`/`execute` 分离时多两个字段（证据: `api.hh:40-50`）：`ignore_first_batch_size_in_cache_key`（轴 0 不进 cache key）、
`first_batch_size`（`execute_uniform_1d_cuda(handle, first_batch_size, ...)` 现给）。
→ **强推断**：`batch_sizes[0]` 是运行时标量（不做常量折叠），`batch_sizes[1:]` 是编译期常量；
AOT 缓存只需按 `(dtype, extent, segments, paths, batch_sizes[1:])` 分桶，batch 维可复用。

---

## 2. `BatchDimension` 索引表达式语言

原文只有三行注释，但足以形式化（证据: `.../uniform1d/batch_dimension.hh:11-35`）。

设 buffer `b` 有 `A_b` 个 batch 轴（torch 恒 1，jax 可 >1），`bd(b,i) ∈ {kBatched,kShared,kIndexed}`。代码里有三族变量：
`batch_idx_i`（第 i 轴的逻辑取值）、`tr_idx_i`（转置/CSR 模式下的位置变量）、`idx_b(i)`（buffer b 在第 i 轴的地址索引）。

```
idx(b, i):
  kBatched:  batch_idx_i
  kShared:   0
  kIndexed:  idx_r[ idx(r, i) ]      # r = index_configuration[b][i]；内层递归算 r 自己的索引方式
```

`kIndexed` 的**内层不是** `batch_idx_i`，而是 `idx(r,i)` —— 索引 buffer 自己也可以是 `kShared`（所有 batch 共用一张表），
这解释了校验串 `sort_perm only supports kBatched/kShared`@2846256。

**转置短路**：命中"本轴的 primary 索引 buffer"时不解引用，直接返回 `tr_idx_i`：

```python
def emit_index(b, axis, ctx):
    d = ctx.batch_dim[b][axis]
    if ctx.transposed and d is kIndexed and ctx.index_ref[b][axis] == ctx.primary_ref[axis]:
        return f"tr_idx_{axis}"                       # 短路
    if d is kBatched: return f"batch_idx_{axis}"
    if d is kShared:  return "0"
    r = ctx.index_ref[b][axis]                        # kIndexed
    inner = emit_index(r, axis, ctx)                  # 递归对象是 r，不是 b
    dt = "long long" if ctx.dtypes[r] is kInt64 else "int"
    return f"((const {dt}*)buf_{r})[{inner}]"
```

五条校验就是这套规则的可执行形式（全是 `.so` 字符串 @2849072-2849296）：`Invalid transposed axis %d`、
`Invalid transposed index_ref %d`、`Each axis can only be transposed at most once`、
`Each index buffer can only appear in at most one transposed axis`、`Primary index buffer for transposed axis must be kBatched on that axis`。
环形依赖会撞深度上限：`index_buffer_depends_on_batch_axes: recursion depth exceeded`@2848336。

**必须先说清的坑**：同一形参在两个调用方填法不同 ——
torch 传长度 `num_inputs+num_outputs` 的**一维**表（元素=用哪个索引 buffer，`-1`=不用，`wheel-torch/.../uniform_1d.py:189-191`）；
jax 传 `(num_buffers+num_indices, num_batch_axes)` 的 **-1/0/1 矩阵**（`.../jax/.../segmented_polynomial_uniform_1d.py:46-47,69-76`）。
两者不可能同时成立 ⇒ **推断**：nanobind 把一维表包成每项 1 元素的 `vector<vector<int>>`，C++ 只按 `[b][axis]` 取值。
移植按 torch 填法（单轴）实现即可，jax 形式当兼容分支；验证见 §6。

---

## 3. 生成 kernel 的结构

### 3.1 网格 / 线程

| 项 | 结论 | 依据 |
|---|---|---|
| block | `blockDim.x = num_warps_per_schedule * 32`，**一维** | `num_warps_per_schedule`@2847388 + 生成器只有 `threadIdx.x`（`thread_id_in_schedule`）@2849729-2849751，无 `threadIdx.y/z` |
| 线程身份 | `int thread_id_in_schedule = threadIdx.x;` | 同上 |
| grid | 总 block 数 = `num_schedules`（也可能把 `u` 分块放到另一维，见下注） | `num_schedules must be greater than 0, got %d`@2848744；`Kernel launch failed for '%s' … Grid: ( … Block: ( …`@2849962 |
| 一个 schedule | 一段输出的完整 `u` 行；`u` 在线程内按 `stride=blockDim.x` 切 | §3.2 的 `[u_iter]` |

> ⚠️ **一个反常点（待证）**：`libcue_ops.so` 里 `blockIdx` / `gridDim` / `blockDim` / `__shared__` / `atomicAdd` /
> `extern "C"` 出现次数**均为 0**，`threadIdx` 只 1 处。要么发射器逐字符拼 `blockIdx.x`（所以不是完整字面量），
> 要么 schedule 编号走别的途径（内核参数/宏）—— 因此上表前两行只能算"强推断"。并行实现
> `src/codegen/uniform1d_codegen.py` 选的是 **2D grid**（`blockIdx.y`=schedule、`blockIdx.x`/`threadIdx.x` 拆 `u`），与本表"grid.x=schedules + `u_iter` 步进"是两种读法。
> 正面推论：无任何 `atomicAdd` 字面量 ⇒ `num_splits>1` 的累加大概率不是原子，与 §4.2 第 6 条互证。

### 3.2 循环顺序（外→内）

```
schedule s  (blockIdx.x)                       # (a,b,c) 三维调度空间线性化后的一段
  └─ u_iter (threadIdx.x 起步, 步长 blockDim.x)  # 标签 [u_iter]@2849789
       └─ path p     (编译期展开：path_indices/coefficients 是字面量)
            └─ operand k (编译期展开：num_operands 已知)
```
`[u_iter]` 与 `thread_id_in_schedule`/`threadIdx.x` 相邻 ⇒ **`u` 是线程维、不是 block 维**。
path/operand 循环**必然在代码生成期展开**（只有展开才能把 `acc_<seg>` 做成寄存器），这也是"每 shape 一份 kernel"的根因。

**推断（调度空间 a,b,c）**：`s.a*s.b*s.c` 与 `s.a*(s.max_primary_idx+1)*s.c` 只出现在两处 `cudaMallocAsync`
（`sort_permutation`@2848576、`indptr`@2848656），说明 `(a,b,c)` 是**被转置轴的周边维度**：`b`=该轴长度，`(a,c)`=轴前后其余维度
（torch 单轴 ⇒ `a=c=1`）；`a*b*c` 同时等于总 schedule 数。此条需 §6 的 `show_planning` 才能定死。

### 3.3 CG 系数乘加位置

结论：**`acc = fma(coeff, Π operands, acc)`** —— 系数乘在"整条 path 的乘积"上，不是乘在单个 operand 上。

```
$L__BB1_18:  fma.rn.f32 %r55, %r44, %r47, %r55;   # prod *= a*b
$L__BB1_19:  fma.rn.f32 %r53, %r7,  %r55, %r53;   # acc = fma(coeff(%r7), prod, acc)
```
（证据: `src/native/ptx/fwd_fallback_mode0_f32.ptx:219,224`；`%r7` 来自 `:198` 的 `ld.global.b32`，即 CG 值。
3-operand 只是把一条 `fma` 变成两条连乘，结构不变。）

**副作用（写进对拍）**：乘法结合顺序会带 ulp 级差异；原厂先连乘、后乘系数 ⇒ 移植照抄这个顺序。

### 3.4 输出清零

- `zero_output_buffers` 是**入口参数**（`api.hh:35`），不参与 codegen ⇒ 清零在 kernel 之外（或 kernel 首段），不是生成逻辑。
- PyTorch 层已对 **`kShared` / `kIndexed` 输出**先 `zero_()`（证据: `wheel-torch/.../uniform_1d.py:134-136`）。
- 原因：`kShared` 输出第 0 维是 1 而 batch 可 >1；`kIndexed` 多行会命中同一行 ⇒ **多写者**，必须先清零再累加。
  `kBatched` 输出每 batch 独占一行 ⇒ 单写者，可直接 `=`。
- **强推断**：生成器对每个输出 buffer 选 `=` 还是 `+=`，判据即"该输出是否可能被多个 schedule 写"；`+=`/`-=` 字符串
  确实在生成器段内（@2849683-2849689，紧邻 `acc_`），可作旁证。

### 3.5 累加类型（fp 语义）

| 项 | 结论 | 依据 |
|---|---|---|
| 累加器类型 | `math_dtype`，即 `float`/`double`/`k_fp16`/`k_bf16` | `dtypes.hh` 的 `operator<<` 产出这些名字，且它们就在 uniform1d 段前（`float`/`double`/`k_fp16`/`k_bf16`@2844408-2844443） |
| 转换限制 | **无 fp16↔bf16 互转** | `fp16 input buffers with bf16 math_dtype are not supported`@2848896、bf16 反之@2848984 ⇒ 混精会被拒，不静默转换 |
| 默认（torch） | 有 fp64 → fp64，否则 fp32 | `...:181-186` + `...:254-258` |
| 默认（jax） | `result_type==f64 ? f64 : f32` | jax 版 `:156-169` |
| 与 fTP 一致 | fp16/bf16 输入一律 fp32 累加 | `docs/INSTANTIATION-MATRIX.md` 的 dtype 组合表 |

### 3.6 生成代码骨架（强推断，可直接当实现规范）

```cpp
__global__ void <name>(float* buf_0, const float* buf_1, const float* buf_2,
                       const float* buf_3, const int* buf_4, int batch_sizes_0)
{
  int thread_id_in_schedule = threadIdx.x;
  for (int u_iter = thread_id_in_schedule; u_iter < <operand_extent>; u_iter += blockDim.x) {
    float acc_<seg0> = 0.f, acc_<seg1> = 0.f;       // 每个输出 segment 一个寄存器
    // ---- path 0（path_indices/coefficients 全是字面量）----
    float prod = buf_1[<emit_index(1,0)>*<ns1*ext> + <p0s0>*<ext> + u_iter]
               * buf_2[<emit_index(2,0)>*<ns2*ext> + <p0s1>*<ext> + u_iter]
               * buf_3[<emit_index(3,0)>*<nsw>     + <p0sw>];
    acc_<p0so> = fmaf(<coeff[0]>, prod, acc_<p0so>);
    // ---- path 1..N 同构 ----
    buf_0[<emit_index(0,0)>*<nso*ext> + <seg>*<ext> + u_iter] = acc_<seg>;
  }
}
```

要点：**同一 op 的多条 path 可落到不同输出 segment**，所以 `acc_` 必须"每 segment 一个"，
名字是 `acc_<i>` 而不是 `acc_path_<i>` —— 这正是 `.so` 里 `acc_` 前缀存在的理由。

---

## 4. Worked example：2 个 batch、3 个 input buffer、4 条 path

### 4.1 设定

```
name = "tp_u3w1_3seg"   math_dtype = f32   operand_extent = 32   num_index = 1
num_inputs = 3  num_outputs = 1  buffer_dim = [1,1,0,1]  buffer_num_segments = [3,3,3,3]
batch_sizes = [2]   batch_dim = [[kBatched],[kShared],[kBatched],[kBatched]]
index_configuration = [[-1],[0],[-1],[-1]]      # in2 在轴 0 上 gather 0 号索引 buffer
index_extent = [5]   dtypes = [f32,f32,f32,f32,i32]
num_operations = 1   operations = [[0,1,2,3]]   # out = in1 ⊗ in2 ⊗ w
num_paths = [4]  path_indices_start = [0]  path_coefficients_start = [0]
path_indices      = [ 0,0,0, 0,   1,1,1, 1,   2,2,2, 2,   0,1,0, 2 ]
path_coefficients = [ 1.0,        0.5,        0.25,       -0.75 ]
#                    path0→seg0   path1→seg1   path2→seg2  path3: in1 s0, in2 s1, w s0 → out seg2
```

张量形状（`num_segments × extent = 96`；标量 buffer 只有 3）：

| buffer | 形状 | 说明 |
|---|---|---|
| in1 | `(2, 96)` | `kBatched` → 第 0 维 = batch |
| in2 | `(5, 96)` | `kIndexed`，索引 buffer 0 决定取哪行 |
| w | `(2, 3)` | `buffer_dim=0`，`kBatched` |
| out | `(2, 96)` | `kBatched`，单写者 ⇒ 不清零 |
| idx0 | `(2,)` int32 | 值域 `[0,5)` |

### 4.2 逐步推出

1. **grid**：`num_schedules` = batch × 输出 segment = `2 × 3 = 6`（对应 §3.2 的 `(a,b,c)` 一种读法）。
2. **block**：`num_warps_per_schedule × 32`；`u=32` ⇒ 1 个 warp 一行一次覆盖，`u_iter` 只跑一趟。
3. **地址**：`emit_index(0,0)=batch_idx_0`；`emit_index(1,0)=((const int*)buf_4)[batch_idx_0]`（递归到索引 buffer 的 `kBatched`）；
   `emit_index(2,0)=emit_index(3,0)=batch_idx_0`。

```cpp
__global__ void tp_u3w1_3seg(float* out, const float* in1, const float* in2,
                             const float* w, const int* idx0, int batch_sizes_0)
{
  int u = threadIdx.x;                     // operand_extent == 32 == blockDim.x
  int batch_idx_0 = blockIdx.x / 3;
  int out_seg     = blockIdx.x % 3;
  int row2        = idx0[batch_idx_0];     // kIndexed 的一次查表
  float acc = 0.f;

  if (out_seg == 0) {                      // path0: 三个 s0
    float prod = in1[batch_idx_0*96 + 0*32 + u] * in2[row2*96 + 0*32 + u] * w[batch_idx_0*3 + 0];
    acc = fmaf(1.0f, prod, acc);
  }
  if (out_seg == 1) { /* path1 同理 */ acc = fmaf(0.5f, prod, acc); }
  if (out_seg == 2) {                      // path2 与 path3 都落 seg2 ⇒ 同一 acc 累加两次
    float p2 = in1[batch_idx_0*96 + 2*32 + u] * in2[row2*96 + 2*32 + u] * w[batch_idx_0*3 + 2];
    acc = fmaf(0.25f, p2, acc);
    float p3 = in1[batch_idx_0*96 + 0*32 + u] * in2[row2*96 + 1*32 + u] * w[batch_idx_0*3 + 0];
    acc = fmaf(-0.75f, p3, acc);
  }
  out[batch_idx_0*96 + out_seg*32 + u] = acc;   // kBatched ⇒ 直接写
}
```

4. **编译期可折掉的量**：`path_indices`、`path_coefficients`、`buffer_num_segments`、`operand_extent`、`batch_sizes[1:]`
   全是字面量；`batch_sizes_0` 是唯二运行时标量（另一个是 `row2`）。这就是 `execute(handle, first_batch_size, …)` 能复用 handle 的原因。
5. **若 out 改成 `kIndexed`（extent 5）**：外维换索引 buffer，存储用 `+=` 且入口 `zero_output_buffers=true`（多 batch 写同一行）
   —— 即 §3.4 的判据。
6. **若 `num_splits > 1`**：`u_iter` 起点按 split 偏移，kernel 名变 `<name>_split<i>_of_<n>`
   （`_split`@2847362 / `_of_`@2847369，`num_splits_min/max`@2847321-2847336）。按 `u` 切分时各 split 写**不相交**输出，
   无需原子 —— **强推断**（`num_splits` 与 `[PLANNING] Split … speedup/slower` 并存）。
7. **反向**：`_do_bwd_jit` 不是新生成器，只改这 19 个参数（证据: `wheel-torch/.../uniform_1d.py:258-400`）：
   `num_inputs' = num_inputs+num_outputs`；对每个需梯度的输入 operand，把 path 里该位置换成"输出"、输出换成"梯度"，并复制一份 `num_paths/path_indices_start/path_coefficients_start`。

---

## 5. 移植到 PPU（ZW810E）要点

| 环节 | 原厂 | PPU |
|---|---|---|
| 编译 | `nvrtcCreateProgram` + `nvrtcCompileProgram(--gpu-architecture=sm_<cc> --std=c++11)` + `nvrtcGetCUBIN` → `hgrtcCreateProgram` / `hgrtcCompileProgram(--gpu-architecture=ppu_10)` / `hgrtcGetCUBIN` | 架构串与 `--std=c++11` 是**证据**（@2847926 / @2847949）；`hgrtc` 已在 `src/port/cmake/ppu-toolchain.cmake` 的 `PPU_LIBS` |
| PTX / 方言 | NVRTC 可出 PTX；生成物是 C++11 CUDA | **不出 PTX** ⇒ 不传 `-ptx`；先 `sailify` 再 `hgcc`（C++17）（`src/port/kc_port.h` 约束 #1） |
| 缓存 | `metadata.txt`/`code_hash`/`sm_version`/`cubin.bin` + `CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR`（@2847175-2847219） | 同结构，`sm_version` 换 PPU 架构号 |
| 推荐路径 | 运行时 JIT | **AOT**：warmup 期枚举 `(dtype, extent, segments, paths, batch_sizes[1:])` → 一次 `hgcc` 出 fatbin，运行时只 `execute`（batch 轴 0 可变 ⇒ 组合数可控） |
| 调试开关 | `CUEQUIVARIANCE_OPS_U1D_ALGOS` / `_PARALLEL_COMPILE` / `_PARALLEL_THREADS`、`show_planning`/`show_cuda`/`show_selected_kernel`/`show_codegen_latency`/`show_nvrtc_time`/`show_nvrtc_cache`（@2845548-2847990） | 保留同名 env，降级为"只打印计划" |
| PPU 限制 | — | 128-bit atomic 不支持 ⇒ `num_splits>1` 若需原子累加，改二次归约（`kc_port.h` 约束 #3） |

**落地顺序**：① `run_uniform_1d_cpu` 当 golden（无 GPU 可跑）→ ② 生成器 `src/codegen/uniform1d_codegen.py` emit("cuda") → ③ 抓原厂源码逐字符 diff → ④ emit("sail") + AOT。

---

## 6. 待证清单（上 NVIDIA 机器一次定完）

| 待证项 | 怎么证 | 期望产物 |
|---|---|---|
| 生成源码全文 | `LD_PRELOAD=tools/nvrtc_capture.so NVRTC_DUMP_DIR=out python …` | 每 shape 一份 `.cu`，直接替代 §3.6 的"强推断" |
| `(a,b,c)` 真实含义 | `show_planning=1` + `CUEQUIVARIANCE_OPS_U1D_ALGOS=…` | `[PLANNING] Regular:/Transposed:` 行，含 `grid=/block=/batch=/bufs=` |
| `index_configuration` 哪种填法对 | `run_uniform_1d_cpu` 跑同一问题，按 torch/jax 两种填法对拍 | 一句结论 + 2 个 golden 张量 |
| `num_splits` 切 `u` 还是切 path | `show_selected_kernel=1` 看 `_split<i>_of_<n>` 的 grid 变化 | 一句话结论 |
| schedule 编号怎么读的（`blockIdx` 不在字符串表里） | 拓原厂源码看 kernel 头几行 | 确认 §3.1 的"强推断" |
| 输出 `=` vs `+=` 判据 | 造 `kIndexed` 输出 + `zero_output_buffers=false`，看是否 double-count | 确认 §3.4 |

取证（本机，只读 .so）——把上面的偏移重现一遍：
```bash
python3 -c "import re;d=open('libcue_ops.so','rb').read()
for m in re.finditer(rb'[ -~]{6,}',d):
  if any(k in m.group().decode() for k in ('tr_idx_','acc_','u_iter','indptr')): print(m.start(),m.group())"
```

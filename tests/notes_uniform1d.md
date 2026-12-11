# uniform_1d 逆向笔记（生成器 + 参考实现 + 一致性测试）

> 目标：把 cuEquivariance 0.14.0 里**最重要的那块运行时 JIT**（`uniform_1d`）按
> `api.hh` / `batch_dimension.hh` 的契约重建为
> ① Python → CUDA 源码生成器，② 语义等价的 C++ 参考解释器，③ 无 GPU 的一致性测试。
>
> 交付物：
>
> | 文件 | 作用 |
> |---|---|
> | `src/codegen/uniform1d_codegen.py` | `Problem`（19 个参数 1:1）、`parse_index_configuration`/校验、`build_plan`（纯 Python 语义计划）、`emit_cuda`（kernel + launch）、`CudaEmitter`/`Zw810eEmitter` 后端接缝 |
> | `src/native/src/uniform1d_reference.cu` | `namespace kernelcatcher::equivariance::uniform_1d`，`run_uniform_1d_cpu` 解释器 + `compile/execute/run_uniform_1d_cuda`（NVRTC 可用时委派，否则返回文档化错误码） |
> | `tests/run_generator_tests.py` | 11 个合成问题 × (plan ↔ 独立暴力实现) × 确定性 × nvcc × C++ 交叉验证 |
> | `tests/notes_uniform1d.md` | 本文件 |

---

## 1. 证据链（这份重建是从哪读出来的）

`.so` 里**没有** uniform_1d 的 kernel（源码是运行期拼出来喂给 NVRTC 的），但**CPU 参考实现
是编译进 `.so` 的**，所以语义可以逐条对上：

| 编号 | 来源 | 读到了什么 |
|---|---|---|
| ① | `equivariance/uniform1d/api.hh` | 19 个 problem 参数、4 个导出函数的**权威签名**；`run_uniform_1d_cpu = KC_UNIFORM_1D_CPU_ARGUMENTS` = problem 参数 + `buffers` + `buffer_bytes` + `zero_output_buffers` |
| ② | `equivariance/uniform1d/batch_dimension.hh` | 索引表达式语言：`kBatched → batch_idx_i`、`kShared → 0`、`kIndexed → idx_r[idx(i) of r]`（递归组合），以及"确定性/转置模式下短路成 `tr_idx_i`"的特殊规则 |
| ③ | `equivariance/common/dtypes.hh` | `Datatype` 枚举（f32/f64/f16/bf16/i32/i64）+ `size_of` |
| ④ | `cuequivariance_ops_torch/uniform_1d.py` | 唯一真实调用方：`batch_dim` 编码（0=shared 1=batched -1=indexed -2=auto）、`index_buffer` 布局、buffer 顺序 `[inputs][outputs][index buffers]`、输出的 `size_0/size_1` 推导、`zero_()` 行为、反向（自动微分）时如何重建 problem |
| ⑤ | `cuequivariance_torch/primitives/segmented_polynomial_uniform_1d.py` | **每个参数是怎么构造出来的**：`buffer_dim = [o.ndim]`、`buffer_num_segments = [len(o.segments)]`、`num_paths/path_indices_start/path_coefficients_start/path_indices/path_coefficients`、`dtypes`、`operand_extent`（所有 1D operand 的 segment 形状必须一致，否则 `operand_extent=1`） |
| ⑥ | `cuequivariance/segmented_polynomials/{operation,path,segmented_*.py}` | 数学对象：`Operation.buffers` 里**恰好一个** id ≥ `num_inputs` 的 operand 是输出（`output_operand_buffer()`）；`Path.indices = (segment_i)`；系数为标量（uniform_1d 要求 `coefficient_subscripts == ""`） |
| ⑦ | `libcue_ops.so` 的 `.rodata` 字符串 | 校验消息与内部类型：`calculateBufferOffset recursion depth exceeded 100`、`index_buffer_depends_on_batch_axes: recursion depth exceeded`、`operation does not contain an output buffer`、`batch_dim[%d] has wrong size: expected %d, got %zu`、`index_buffer[%d][%d] = %d is invalid (must be >= -1)`、`need operand_extent >= 1`、`math_dtype must be fp32 or fp64 or fp16 or bf16`、`unexpected (index) buffer dtype`、`Invalid uniform1d handle`、`Emitter tab level is not zero...`、`acc_`/`batch_idx_`/`tr_idx_`、`num_splits_min`/`_split`/`_of_`/`_algo`/`_regular`/`indexing_mode`、`CUEQUIVARIANCE_OPS_NVRTC_CACHE_DIR`、`Product`/`IndexBuffer` 类型名 |
| ⑧ | `libcue_ops.so` 反汇编（本机 objdump） | `run_uniform_1d_cpu @0x4b190`（内联了 4 份 dtype 特化）与其递归 helper `calculateBufferOffset @0x4afb0`。下面所有 `CONFIRMED(.so)` 条目都出自这里 |

### 1.1 反汇编里确认的关键事实

* **`0x4afb0` = `calculateBufferOffset`**，签名（按寄存器/栈还原）：
  `(void** buffers, vector<int>* coords, vector<int>* batch_sizes, vector<vector<BatchDimension>>* batch_dim, vector<vector<int>>* index_configuration, vector<int>* index_extent, vector<Datatype>* dtypes, int num_buffers, int buffer_id, int depth)`。
* 递归体是 **Horner 累加**：`offset = offset * extent(axis) + coordinate(axis)`；
  `kShared` 分支**完全不参与**（等价乘 1 加 0），`kBatched` 分支是
  `offset *= batch_sizes[axis]; offset += coords[axis]`，`kIndexed` 分支是
  `offset *= index_extent[r]` 然后**递归调用自身**取 `num_buffers + r` 号 buffer 的位置，
  再 `offset += (int/长整型)idx_buf[position]`。
* 深度上限：入口 `if (depth > 100) → 报错`（与字符串一致）。
* **index buffer 的编号**是 `num_buffers + r`（`add 0x88(%rsp),%ebp`，`num_buffers` 从栈参数取），
  并且 `batch_dim` / `index_configuration` 都按 `[buffer][axis]` 取（`24 * buffer_id` 的步长 + `4*axis`）。
* **`run_uniform_1d_cpu @0x4b190`**：
  * dtype 校验：IO buffer（id < num_buffers）必须 **≤ 3（实数）**，index buffer 必须 **∈ {4,5}**；
  * `zero_output_buffers == true` 时对**所有输出** `memset(buffers[i], 0, buffer_bytes[i])`；
  * 之后按 `math_dtype` 跳转（4 份特化，非实数 → "Unsupported math data type"）；
  * 内层循环里 `cmp %eax,%r8d; je` → **跳过输出 operand**（不把自己当输入），
    然后 `mulss` 连乘、`addss` 累加进输出；
  * 元素下标：`edx = row*num_segments + seg`（按 operand 预先算好），随后
    `if (buffer_dim == kOneDimensional) edx = operand_extent*edx + k`，
    即 **`element = row * (num_segments*E) + seg*E + k`**（0D buffer 无 `k`，`E` 为 `operand_extent`）；
  * 缓冲区元素按自身 dtype 读出后**转换成 math dtype**（例如 `cvtsd2ss` 读 double 写 float），写回时反向转换；
  * coords 向量由 flat batch 索引**逐轴除法**得到（`v[last] = flat % S[last]; flat /= S[last]; …`），
    与 `decompose_batch` 的 row-major 分解一致。

---

## 2. 参数语义（逐个）

| 参数 | 语义（重建结论） |
|---|---|
| `name` | 内核/缓存名。生成器从中派生 entry：`sanitize(name) + "_u1d_kernel"`（`INFERRED`：`.so` 里只看到 `_split/_of_/_algo/_regular` 之类后缀，真实命名规则无法确证） |
| `math_dtype` | 累加与系数的运算 dtype（f32/f64/f16/bf16）；buffer 可在 load/store 时转换 |
| `operand_extent` | 1D operand 每个 segment 的元素数 `E`；0D 时上游强制为 1 |
| `num_inputs` / `num_outputs` / `num_index` | buffer 编号：`[0, num_inputs)` 输入，`[num_inputs, num_buffers)` 输出，`[num_buffers, num_buffers+num_index)` 索引缓冲 |
| `buffer_dim[i]` | `Dimension::kScalar=0` / `kOneDimensional=1`；决定行宽 `W_i = num_segments_i`（0D）或 `num_segments_i * E`（1D） |
| `buffer_num_segments[i]` | 该 buffer 的 segment 数 |
| `batch_dim[i][axis]` | `BatchDimension`，**外层是 buffer、内层是 batch 轴**（与 `index_configuration` 同形；`CONFIRMED(.so)` 的 `24*buffer_id + 4*axis`） |
| `index_configuration[i][axis]` | `kIndexed` 时用哪个索引缓冲（`0..num_index-1`，否则 `-1`）；校验消息 `index_buffer[%d][%d] = %d is invalid (must be >= -1)` 证明它是 2D 且允许 -1 |
| `index_extent[r]` | 第 r 个索引缓冲的长度，同时是 `kIndexed` 轴的"维度"（Horner 的乘数） |
| `dtypes[...]` | 长度 `num_buffers + num_index`；IO 必须实数，索引缓冲必须 int32/int64（`CONFIRMED(.so)`） |
| `operations[op]` | 每个 operation 是一个 buffer id 列表（长度 = STP 的 operand 数，顺序与 path 的 index 一致）；**恰好一个** id ≥ `num_inputs` 即输出 |
| `num_paths[op]` | 该 operation 的 path 数 |
| `path_indices_start[op]` | `path_indices` 中该 op 的起点；每个 path 占 `len(operations[op])` 个 int（= 每个 operand 的 segment 下标） |
| `path_coefficients_start[op]` | `path_coefficients`（double）中该 op 的起点 |
| `path_indices` | 扁平 `[op][path][operand] → segment` |
| `path_coefficients` | 扁平 `[op][path] → 标量系数`（double） |
| `batch_sizes` | 每个 batch 轴的尺寸；`total_batch = prod(batch_sizes)`。torch 侧只传 1 个（单轴） |
| `buffers` (CPU/CUDA) | 指针数组，顺序 `[inputs][outputs][index buffers]`（`uniform_1d.py:177` 的 `tensors[:num_inputs] + outputs + tensors[num_inputs:]`） |
| `buffer_bytes` | 每个 buffer 的字节数（用于 memset 与越界校验） |
| `zero_output_buffers` | 为真时先把**所有**输出 buffer 清零再累加 |

---

## 3. 索引代数（实现契约）

### 3.1 batch 行号（每 buffer 一次）

```
row(buffer) = 0
for axis in 0 .. num_batch_axes-1:
    kind = batch_dim[buffer][axis]
    if   kind == kShared:    row = row * 1            + 0
    elif kind == kBatched:   row = row * batch_sizes[axis] + batch_idx[axis]
    else:                    # kIndexed
        r   = index_configuration[buffer][axis]
        pos = row(num_buffers + r)          # 递归：索引缓冲自己的行号
        row = row * index_extent[r] + (int)index_buffer[r][pos]
```

* `batch_idx[axis]` 是 flat batch 索引的 row-major 分解：
  `batch_idx[k] = (flat / prod(batch_sizes[k+1:])) % batch_sizes[k]`。
* `kIndexed` 的递归上限 100（`CONFIRMED(.so)`）；索引值按 **int32 符号扩展 / int64** 读取。

### 3.2 元素下标（每个 operand / 每条 path）

```
W(buffer) = num_segments * E     if buffer_dim == kOneDimensional
          = num_segments         if buffer_dim == kScalar
element  = row(buffer) * W(buffer) + seg * E + k        # 1D
element  = row(buffer) * W(buffer) + seg                # 0D（k 被跳过）
```

### 3.3 收缩

对每个 flat batch 索引、每个 operation、每条 path：

```
coeff = path_coefficients[path_coefficients_start[op] + p]
seg_j = path_indices[path_indices_start[op] + p * n_ops + j]
for k in 0 .. K-1:                       # K = E（只要该 op 有一个 1D operand），否则 1
    acc = coeff
    for j in operands(op) 且 j != out_pos:
        acc *= buffer_j[ element_j(row_j, seg_j, k) ]
    out[ element_out(row_out, seg_out, k) ] += acc
```

* 输出 operand 的判定：`buffer_id ∈ [num_inputs, num_buffers)`；`operation` 里只能有一个。
* `zero_output_buffers` 为真时，先 memset 再累加（否则就是纯 `+=`）。
* `INFERRED`：0D 输出 + 1D 输入时对 `k` 求和（上游此时 `operand_extent` 由 1D operand 决定，
  与"纯 0D 问题时 `operand_extent=1`"的构造方式自洽）。

---

## 4. 生成的内核长什么样

`emit_cuda(problem, backend=...)` 产出完整 TU：`#include`、类型别名、按需生成的
`kc_ld_<tag>` / `kc_st_<tag>` / `kc_load_index_<r>` 辅助函数、`extern "C" __global__`
内核、以及 host 侧 `cudaMemsetAsync + <<<grid, block, stream>>>` 的 launch 片段。

映射方式：

* `grid.y = flat batch index`（单一 y 维），内核一进来就把它分解成 `kc_c0 .. kc_cN`；
  **BatchDimension 的递归在生成期完全展开**，内核里没有任何 `BatchDimension` 分支
  （`kIndexed` 只剩一次 `kc_load_index_<r>(ptr, <展开后的行号表达式>)`）。
* `grid.x * blockDim.x = 每行元素数`（行宽 = `num_segments*E` 或 `num_segments`）。
* 每个输出 buffer 一段 `if (kc_e < W) { seg = kc_e / E; switch (seg) { case S: … } }`；
  每个 `case` 是编译期展开的 path 列表：`kc_acc += (math_t)<coeff> * ld * ld …;`，
  结束时 `kc_accum_<tag>(ptr, row*W + S*E + k, kc_acc);`。
* **写回是累加（read-modify-write），不是赋值**：同一个输出元素可能被多条 path、多个
  operation、以及（`kShared` 输出的）多个 batch 迭代命中，且 `zero_output_buffers == false`
  时必须保留旧值。这一条是被「宿主执行」测试抓出来的真实 bug（第一版写成 `p[i] = acc`，
  只有 case (a) 全 shared 会暴露：3 个 batch 迭代互相覆盖，误差 2.47）。
  `kc_accum_f32/f64` 为 `p[i] = (math_t)p[i] + v`；`f16/bf16` 为
  `p[i] = __float2half_rn((float)((math_t)__half2float(p[i]) + v))`（与 CPU 参考实现同语义）。
* 0D 输出且输入含 1D operand 时，path 语句外面套 `for (kc_k = 0; kc_k < E; ++kc_k)`（对 k 求和）。
* 后端接缝：`CudaEmitter.render_index / render_load / render_store / render_fma /
  prologue / epilogue / wrap_inner`；`GENERIC_BACKEND` 只用普通 load/store；
  `Zw810eEmitter` 只加了 TMA / tcgen05 的落点注释（`__KC_ZW810E_TMA_STAGE`、
  `__KC_ZW810E_TCGEN05`、`__KC_ZW810E_TMA_COMMIT`），输出同样确定性、无 `TODO`、可编译。
* 输出确定性：所有遍历都基于有序 list，`sorted(groups)`；两次调用字节相同（测试断言）。

---

## 5. 测试输出

```
$ python3 tests/run_generator_tests.py
uniform_1d code generator conformance tests
  python      : 3.13.7
  numpy       : yes
  nvcc        : /home/linuxbrew/.linuxbrew/lib/python3.15/site-packages/nvidia/cu13/bin/nvcc

case                             max|err|   brute  det  nvcc  note
------------------------------------------------------------------
a shared-only 1-D                0.000e+00  ok     ok   -
b all-batched                    0.000e+00  ok     ok   ok
c indexed int32                  0.000e+00  ok     ok   -
d mixed shared/batched/indexed   0.000e+00  ok     ok   -
e multi-op multi-output          0.000e+00  ok     ok   -
f scalar buffers                 0.000e+00  ok     ok   -
g zero paths                     0.000e+00  ok     ok   -
h two batch axes                 0.000e+00  ok     ok   ok
i scalar output contraction      0.000e+00  ok     ok   -
j int64 index + fp64             0.000e+00  ok     ok   -
k fp16 math                      0.000e+00  ok     ok   ok

argument validation: ok (6 negative cases + 1 positive)

backends                     : ok -- generic + zw810e deterministic, TODO-free, zw810e compiles
C++ reference interpreter    : ok -- 3 problems agree with the C++ interpreter (max|diff| < 1e-12)
emitted kernel (host exec)   : ok -- 10 generated kernels executed on the host, max|diff| = 1.07e-07
C++ side emitter             : ok -- 2340 bytes of C++-emitted source, nvcc ok
C++ syntax check             : ok -- g++ -std=c++17 -fsyntax-only ok

RESULT: PASS
```

说明：

* `max|err|` 是 `build_plan(...).evaluate(...)` 与**独立手写暴力实现**（`brute_force()`：
  自己重算轴 extent、自己分解坐标、自己递归行号、四重循环，不复用生成器任何代码）之间的
  最大绝对误差；11 个问题全部逐元素精确相等（0.0）。
* 无 numpy 的解释器（`/usr/bin/python3`）同样 `exit 0`（纯 Python 回退路径，表头会显示
  `numpy: no (pure-Python fallback)`）。
* 每个问题都额外断言：`emit_cuda` 两次字节相同、不含 `TODO`、含
  `extern "C" __global__` 与 `sanitize(name)+"_u1d_kernel"`；并检查输出不是"全零退化"。
* `nvcc` 列：`b/h/k` 三个问题把生成的源码写到临时目录并跑
  `nvcc -std=c++17 -ptx -arch=sm_90`。开发时还做了一轮全量：**11 个问题 × 2 个后端 = 22 次
  nvcc 编译，全部 `rc=0` 且无警告**。
* `emitted kernel (host exec)`：把生成的内核源码（去掉 launcher）用 g++ 配三个十几行的 stub 头
  （`cuda_runtime.h`/`cuda_fp16.h`/`cuda_bf16.h`，提供 `blockIdx/threadIdx/blockDim`、
  `dim3`、`__global__` 等宏）编译成宿主程序，然后**按 (batch, block, thread) 逐个调用内核**
  来模拟一次 launch，把结果与 `build_plan(...).evaluate(...)` 对比：10/11 个问题（除 fp16）
  最大误差 1.07e-07（就是 float32 舍入）。这条测试覆盖的是**生成的 CUDA 源码本身**，
  不只是 Python 计划。
* `C++ side emitter`：用 `-DKC_U1D_EMIT_MAIN` 编 `uniform1d_reference.cu`，把 C++ 侧
  `emit_source()`（也就是 NVRTC 真正会吃的那段字符串）打到 stdout，再 `nvcc -ptx` 编一遍。
  这条路径在本机没有 NVRTC 时属于"死代码"，靠这个检查保证它不会烂掉。

### 5.1 C++ 参考实现的编译结果

```bash
$ export CUDA_HOME=/home/linuxbrew/.linuxbrew/lib/python3.15/site-packages/nvidia/cu13
$ export PATH=$CUDA_HOME/bin:$PATH

$ nvcc -std=c++17 -ptx -arch=sm_90 -I src/native/include -c src/native/src/uniform1d_reference.cu -o /tmp/u1d_reference.ptx
rc=0

$ nvcc -std=c++17 -dc -arch=sm_90 -I src/native/include src/native/src/uniform1d_reference.cu -o /tmp/u1d_reference.o
rc=0        # 239904 bytes

$ g++ -std=c++17 -x c++ -fsyntax-only -I src/native/include src/native/src/uniform1d_reference.cu
rc=0        # 需要 -x c++，否则 g++ 按扩展名 .cu 当成 linker input 跳过

$ g++ -std=c++17 -x c++ -DKC_U1D_REFERENCE_SELFTEST -O2 -I src/native/include src/native/src/uniform1d_reference.cu -o /tmp/u1d_selftest && /tmp/u1d_selftest
CASE batched rc=0 / BUF 2 … / CASE indexed rc=0 / BUF 2 … IDX 0 … / CASE scalar_out_2axes rc=0 / BUF 2 …
rc=0
```

（`-ptx` 产物只有 201 字节是对的：这个 TU 里没有 `__global__`，设备代码全部以**字符串**形式产出。）

仓库自带的 `tests/compile_check.sh` 也覆盖了它（sm_90 + sm_80 两档，8 个 target 全 OK）：

```bash
$ LOG=/tmp/cc.log OUT_DIR=/tmp/cc bash tests/compile_check.sh
  OK   uniform1d_reference   622 ms   201 bytes   0 kernels     # sm_90
  OK   uniform1d_reference   599 ms   201 bytes   0 kernels     # sm_80
summary: 8 target(s) OK, 0 target(s) FAILED
```

`emit_cuda` 生成源码的编译结果：

```bash
$ nvcc -std=c++17 -ptx -arch=sm_90 /tmp/gen.cu -o /tmp/gen.ptx     # 11/11 问题 rc=0，无警告
```

---

## 6. 头文件/反汇编没写清楚的地方，以及我的选择

| # | 歧义 | 选择 | 依据 |
|---|---|---|---|
| 1 | `batch_dim` / `index_configuration` 外层是 **buffer** 还是 **axis** | **buffer**（`[buffer][axis]`） | `CONFIRMED(.so)`：`24*buffer_id + 4*axis` 的寻址；torch 侧正好按 buffer 传 |
| 2 | 索引缓冲要不要在 `batch_dim` / `index_configuration` 里占位 | **要**（长度 = `num_buffers + num_index`）；调用方只给 IO 的条目时**自动补** `kBatched` / `-1` | `CONFIRMED(.so)`：递归里查 `batch_dim[num_buffers + r]`；Python 生成器与 C++ 解释器都做了同样的补位（`INFERRED` 的部分是"补 kBatched"） |
| 3 | `kIndexed` 的轴"维度"是多少 | `index_extent[r]`（Horner 乘数），坐标值取自索引缓冲 | `CONFIRMED(.so)`：`offset *= index_extent[r]` |
| 4 | 索引值语义 | 直接作为该 buffer 的**行号**（gather/permutation），允许 int32（符号扩展）/int64 | `CONFIRMED(.so)`：`add %rax`（不乘宽） + `movslq` |
| 5 | 段内偏移是 `seg` 还是 `seg*E` | `seg*E`，且整行宽 `W = num_segments*E` | `CONFIRMED(.so)`：`E*(row*num_segments + seg) + k` |
| 6 | 0D buffer 在 `k` 循环里的行为 | 忽略 `k`（因此 0D 输出对 k 求和；0D 输入在 k 上广播） | `CONFIRMED(.so)`：`if (buffer_dim == 1) edx = E*edx + k` |
| 7 | 纯 0D 问题的 `k` 上界 | 1（不乘 `operand_extent`） | 上游构造器在无 1D operand 时强制 `operand_extent = 1`，两种解释等价；我按"有 1D operand 才循环 E 次"实现 |
| 8 | 输出 operand 在 `operation` 中的位置 | 任意位置，按"id ≥ num_inputs"扫描唯一命中（**不是**固定最后一个） | `operation.py::output_operand_buffer()` 就是这个语义，`.so` 的 "operation does not contain an output buffer" 也对应 |
| 9 | `zero_output_buffers` 的作用范围 | 为真时 **memset 所有输出** | `CONFIRMED(.so)`：对 `[num_inputs, num_buffers)` 逐个 `memset`。`INFERRED`：torch 路径实际上总为真（否则 batched 输出是 `torch.empty` 的脏数据），python 里对 shared/indexed 的 `zero_()` 只是双保险 |
| 10 | 内核 entry 命名 | `sanitize(name) + "_u1d_kernel"`，launcher `+ "_u1d_launch"` | `INFERRED`（`.so` 只有 `_split/_of_/_algo/_regular` 等后缀，无法确证） |
| 11 | `dtypes` 是否包含索引缓冲 | **包含**（长度 `num_buffers + num_index`） | `CONFIRMED(.so)`：`dtypes[k] > 3` 只在 `k >= num_buffers` 时被允许，且索引 dtype 只允许 4/5；torch 侧传的是全部 tensor 的 dtype |
| 12 | `kScalar` / `kOneDimensional` 与"段形状" | 段在行内连续：`seg*E + k` | 与 ⑤ 的 `size_1 = operand_extent*num_segments` 一致 |
| 13 | `execute_uniform_1d_cuda` 的 `first_batch_size` | 只做非负校验；grid 用编译期缓存的 `prod(batch_sizes)` | `INFERRED`：`api.hh` 没写它参与寻址，`.so` 里它是 cache key 的一部分（`ignore_first_batch_size_in_cache_key`） |
| 14 | 写回是 `=` 还是 `+=` | **`+=`（read-modify-write）** | `CONFIRMED(.so)`：`addss` 累加；`kShared` 输出在多 batch 迭代下也必须累加（实测：写成赋值会差 2.47） |
| 15 | 索引缓冲的元素数 | 就 `index_extent[r]`（不再乘轴维度） | 递归返回的是**扁平元素位置**，不是"行号×宽" |
| 16 | 转置 / `tr_idx` 路径 | **未实现**（只实现 regular 路径），`kIndexed` 一律走"读索引缓冲" | `batch_dimension.hh` 说 `tr_idx` 属于"kernel-generation metadata"里另一套（CSR/indptr）语义；`sort_perm only supports kBatched/kShared` 说明它有额外约束。generator 保留了 `prologue/epilogue` 与 `tr_idx_` 命名位（后端可覆盖） |

---

## 7. 已知限制（不会静默返回 0）

* `Zw810eEmitter` 只是**脚手架**：真正的 TMA/tcgen05 快速路径只留了注释落点，生成的是通用标量代码。
* 转置（CSR/indptr，`tr_idx_i`）执行模式没有实现，见上表 #16。
* `libnvrtc` 在本机不可用（CUDA 13.5 pip 包里没有 `nvrtc.h`/`libnvrtc.so`），因此
  `compile/execute/run_uniform_1d_cuda` 走 `#if __has_include(<nvrtc.h>)` 的 false 分支，
  返回 `kErrorNvrtcUnavailable = 10` 并在 `uniform_1d_last_error()` 里说明原因（**不伪造成功**）。
  在有 NVRTC 的机器上编译同一份源码即可自动启用真正的 NVRTC + `cuLaunchKernel` 路径。
* 生成内核的 `grid.y = total_batch`，超过 65535 会由 launcher 返回 2；真实实现用 split/planning
  （`num_splits_*`、`_split_of_`）来切分，这里没有复刻。

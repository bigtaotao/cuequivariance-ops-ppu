# segmented_transpose — PTX 还原笔记

对象：`libcue_ops.so`（`cuequivariance-ops-cu13==0.14.0`）里的 `segmented_transpose` 家族，
共 **34 个 kernel** + **4 个 host 模板实例**。
产出：`src/native/src/segmented_transpose.cu`（可编译重建）+ `src/native/include/` 下的原样头文件。

## 0. 距证速查（下表所有引用的简写）

| 简写 | 含义 / 路径 |
|---|---|
| `v1_b0`, `v1_b1` | `src/native/ptx/segmented_transpose_f32_v1_b0.ptx` / `..._v1_b1.ptx`（`<float,N=4,B=false/true,ILP=1>`） |
| `v2_b0`, `v2_b1` | `src/native/ptx/segmented_transpose_f32_v2_*.ptx`（ILP=2） |
| `v4_b0`, `v4_b1` | `src/native/ptx/segmented_transpose_f32_v4_*.ptx`（ILP=4） |
| `fb_b0` | `src/native/ptx/segmented_transpose_fallback_f32_b0.ptx` |
| `dump` | `decomp/libcue_ops.ptx.all`（138 MB，sm_100/120/121a fatbin PTX，985 entry）；本文引用其 `__half ...,Lb0,Li8` 与 `double ...,Lb0,Li2` 两个切片，提取命令见 §6 |
| `HOST 0x433d0` | `libcue_ops.so` `.text` 里该地址起的 x86-64 反汇编（`objdump -d --start-address=... -M intel`）。`0x433d0`=`segmented_transpose<float>`，`0x412a0`=float 的 16 B 发射器，`0x44d40`=`<double>`，`0x4ac40`=`<__half>` |
| `all_syms` | `decomp/all_syms.txt`（fatbin 符号表）；动态符号表用 `nm -D libcue_ops.so` |
| `Lnn` | 切片文件里的**行号** |

## 1. 三个模板参数到底是什么（修正你给的命名）

mangled name 逐字比对证明：**所有 34 个 kernel 的 `N` 都是 4**，文件名里的 `v1/v2/v4` 是
**ILP**，不是 `N`。

```
...segmented_transpose_kernelIfLi4ELb0ELi1EEE...   <- v1_b0 : N=4, B=false, ILP=1
...segmented_transpose_kernelIfLi4ELb0ELi2EEE...   <- v2_b0 : N=4, B=false, ILP=2
...segmented_transpose_kernelIfLi4ELb0ELi4EEE...   <- v4_b0 : N=4, B=false, ILP=4
...segmented_transpose_fallback_kernelIfLi4ELb0EEE...       : N=4, B=false, 无 ILP
```

`.so` 里的完整实例矩阵（26 vectorised + 8 fallback，`all_syms` 与 `nm -D` 双向核对）：

| DataT | `sizeof` | ILP | `ILP*sizeof` |
|---|---|---|---|
| `float` | 4 | 1, 2, 4 | 4 / 8 / 16 B |
| `double` | 8 | 1, 2 | 8 / 16 B |
| `__half` | 2 | 1, 2, 4, 8 | 2 / 4 / 8 / 16 B |
| `__nv_bfloat16` | 2 | 1, 2, 4, 8 | 2 / 4 / 8 / 16 B |

**每个 dtype 的 `ILP_max * sizeof(DataT) == 16 B`**：单线程访存宽度上限就是一个 16 B 向量。
这条规律同时解释了 ILP 的取值集合，也被 host 侧的选择逻辑独立证实（§3 B6）。

`N` 在 PTX 里**没有任何痕迹**：`fp16` 需要 `ILP=8 > N=4`，所以 `N` 不可能是向量宽度上限；
kernel 体里除了「每条段记录一次读 4 个 int32」之外，没有任何指令依赖常数 4。
采用的解释：**`N` = 每条 `segment_info` 记录里的 int32 字段数（即记录就是一个 `int4`）**。
> `// AMBIGUOUS:` 代码里标注了另一种读法：「N 只是 host 侧 16 B 对齐推理用的 `VecT<DataT,N>`
> 宽度，kernel 体与 N 无关」。两种读法都与 PTX 相容，只有第一种能解释 fp16 需要 ILP=8。

## 2. 事实表 A：kernel 体（全部 PTX 可证）

| # | 事实 | 证据 | 判定 |
|---|---|---|---|
| A1 | grid = `(batch_size,1,1)`，一个 CTA 一条 batch 行；`blockDim = 128`（**硬编码常数**，PTX 里从不读 `%ntid.x`） | 循环步长全是立即数 `128`：`v1_b0 L53 add.s64 %rd22,%rd22,128`、`L157 add.s32 %r51,%r51,512`(byte)；`HOST 0x413a1 movabs rdx,0x100000080`(=block 128,1) / `0x41399 [rsp+0xa4]=r12d`(=grid batch,1) | 已验证 |
| A2 | 参数表：`(DataT* , const DataT* , const int32_t* , int32_t , int64_t , int64_t)` | `v1_b0 L2-L7`：`.param .u64/.u64/.u64/.u32/.u64/.u64` | 已验证 |
| A3 | 早退：`if (batch_size <= blockIdx.x) return;` | `v1_b0 L22 setp.le.s64 %p1,%rd7,%rd1` | 已验证 |
| A4 | `byte_shift = (stride*sizeof(DataT) + 15) & ~15`（向上取 16 的倍数，32 bit） | `v1_b0 L24-L30`：`shl.b64`(=×4) → `add 15` → 符号修正 `shr.s64/63`+`shr.u64/60` → `cvt.u32.u64` → `and.b32 %r1,%r7,-16` | 已验证 |
| A5 | 共享内存布局：`[0,byte_shift)`=输入行，`[byte_shift, …)`=输出转置行；`smem_out = smem_in + byte_shift` | `v1_b0 L61`(`add.s32 %r3,%r13,%r1`)、相位 2 全部 `st` 用 `+%r1`、相位 3 `L141 add.s32 %r43,%r1,%r42` | 已验证 |
| A6 | 相位 1：`smem[i] = in[batch_id*stride + i]`，`i = tid*ILP + k*128*ILP`，**每次搬 ILP 个元素**（`ld.global.v2/v4`） | ILP=1：`v1_b0 L37-L55`（`L44 ld.global.u32`,步 128 @L53）；ILP=2：`v2_b0 L44`（`ld.global.v2.u32`,步 256 @L53）；ILP=4：`v4_b0 L44`（`ld.global.v4.u32`,步 512 @L53）；fp16/ILP=8：`dump`（`ld.global.v4.u32` 16 B,步 1024） | 已验证 |
| A7 | 相位 1/3 的循环**没有尾部处理** → `stride` 必须能被 ILP 整除（否则最后一条向量越出本行） | `v1_b0 L37-L55`：循环体只有 `ld.+st.`，无逐元素 predicated 收尾；ILP=2/4 同理（只有 `setp.le/g t` 整循环守卫） | 已验证（推论：host 必须保证；见 A14） |
| A8 | `bar.sync 0` 把三个相位隔开，第二个 barrier **无条件执行**（`num_segments<1` 只跳过相位 2） | `v1_b0 L57`、`L137-L138 setp.le.s64 …; bar.sync 0; @%p14 bra EXIT` | 已验证 |
| A9 | 相位 2 的段记录 = `ld.global.v4.u32`（4 个 int32），偏移 `4*s`（int32 单位，即 16 B/段） | `v1_b0 L65-L69 shl %r18,%r46,2; mul.wide.u32 %rd18,%r18,4; add %rd17,%rd5,%rd18; ld.global.v4.u32` | 已验证 |
| A10 | 记录字段：`x=offset`，`y=v1`，`z=v2`，**`w` 读入但从不使用** | `v1_b0`：`%r14`(=x) 只作段基址、`%r15`(=y) 与 1 比较、`%r16`(=z) 作 1 比较与循环界、`%r17`(=w) 全程未出现 | 已验证 |
| A11 | 分派：`v1==1` → 1-D 拷贝，长度 `v2`；否则 `v2==1` → 1-D 拷贝，长度 `v1`；否则二维转置 | `v1_b0 L71 ne v1,1` → `L90 eq v2,1` → 中间块(转置,L92-L115) / `L118-L129`(第二条 1-D) | 已验证 |
| A12 | 二维分支：`dst[off+j] = src[off+f(j)]`，`j = tid + k*128 < v1*v2`；**B=false** `f(j)=(j%v1)*v2 + j/v1`；**B=true** `f(j)=(j%v2)*v1 + j/v2` | B=false `v1_b0 L101-L105`；B=true `v1_b1 L101-L105`（`div …,%r16`=`j/v2`、`mad …,%r23,%r15`=`(j%v2)*v1`）；两者 `dst` 索引同为 `off+j`（`v1_b0 L97` 初始化 dst 指针、`L112 add.s32 %r49,%r49,512` 步进 128 元素） | 已验证 |
| A13 | 相位 2 的拷贝是**按位**搬运，宽度 = `sizeof(DataT)`（`.b16/.b32/.b64`），不是浮点值语义 | `v1_b0 L82 ld.shared.b32`；`dump` fp16：`L84 ld.shared.b16`；`dump` double：`L82 ld.shared.b64` | 已验证 |
| A14 | 相位 3：`out[batch_id*stride + i] = smem_out[i]`，同样 ILP 宽向量（`ld.shared.v2/v4` + `st.global.v2/v4`） | `v1_b0 L143-L158`（`L151 ld.shared.u32`/`L154 st.global.u32`）；`v2_b0 L142-L159`（`ld.shared.v2`@L153, 步 1024 B）；`v4_b0 L140-L161`（`ld.shared.v4`@L153, 步 2048 B）；fp16/ILP=8（v4, 步 2048 B） | 已验证 |
| A15 | `smem_tmp`：`.extern .shared .align 16 .b8`，**命名空间作用域**的 `extern __shared__` | `dump L317 .extern .shared .align 16 .b8 _ZN13kernelcatcher14tensor_product8smem_tmpE[];`；`v1_b0 L46 mov.b32 %r11,_ZN…8smem_tmpE` | 已验证 |
| A16 | fallback kernel：**不用共享内存**，gmem→gmem 直搬；grid/block 同上 | `fb_b0` 全文无 `bar.sync`、无 `smem_tmp` | 已验证 |
| A17 | fallback：1-D 分支的元素基址是 **32 bit 截断** `(int32)(stride*blockIdx.x)`；二维分支用 64 bit 基址 + 32 bit 相对索引 | `fb_b0 L30 cvt.u32.u64 %r2,%rd3` 与 `L46 add.s32 %r3,%r8,%r2`；对比 `L83-L84 cvt.s64.s32 %rd14,%r8; add.s64 %rd15,%rd4,%rd14` | 已验证 |
| A18 | fallback 里 `num_segments<1` 与 `batch_size<=ctaid` 合并成一次判定 | `fb_b0 L25-L27 or.pred %p3,%p1,%p2` | 已验证 |
| A19 | 所有循环都带 `.pragma "nounroll"`（源码头里有 `#pragma unroll 1`） | 每个切片的每个循环前都有 `.pragma "nounroll"`（重建后逐 kernel 计数与原版相同：vectorised 6 处/kernel、fallback 4 处/kernel，合计 26×6+8×4 = 188） | 已验证 |

### A12 的含义（为什么需要 B 这个开关）

令 `j = a*v1 + b`（`a<v2, b<v1`）：

* **B=false**：`out[off + a*v1 + b] = in[off + b*v2 + a]`
  → `out` 是 `(v2 × v1)` 行主序块，`in` 是 `(v1 × v2)` 行主序块。
* **B=true**：`out[off + a*v2 + b] = in[off + b*v1 + a]`（此时 `a<v1, b<v2`）
  → `out` 是 `(v1 × v2)` 行主序块，`in` 是 `(v2 × v1)` 行主序块。

两者互为**逆运算**：把 B=false 的输出再喂给 B=true（同 `segment_info`）会得到原输入。
这正是 `cuequivariance_ops_torch/segmented_transpose.py:54` 反向传播写
`segmented_transpose(grad_output, segment_info, not input_contiguous_as_info)` 的原因。

## 3. 事实表 B：host wrapper（x86-64 反汇编可证，PTX 里看不到）

| # | 事实 | 证据 | 判定 |
|---|---|---|---|
| B1 | `if (batch_size == 0) return;` | `HOST 0x412d1 test r8,r8; jne …` | 已验证 |
| B2 | `smem_bytes = 2 * align16(stride*sizeof(DataT))` | `HOST 0x412f0-0x41353 lea rax,[r9*4]; lea rbx,[rax+0x1e]; add rax,0xf; cmovns; sar rbx,4; shl rbx,5` → `((stride*4+15)/16)*32` | 已验证 |
| B3 | smem 超过设备 opt-in 上限时改走 fallback kernel（`smem=0`、无 opt-in） | `HOST 0x4135f cmp rax,rbx; jl 0x417c8`；`0x417cf xor r8d,r8d`(=smem 0) 然后同 grid/block 发射 | 已验证 |
| B4 | 上限来自缓存设备属性 **97 = `cudaDevAttrMaxSharedMemoryPerBlockOptin`** | `HOST 0x41329 mov esi,0x61`(=97) → `0x41342 call` → `0x41357 cmp` | 已验证 |
| B5 | 发射前调 `cudaFuncSetAttribute(kernel, MaxDynamicSharedMemorySize(=8), smem)` | `HOST 0x4136a mov esi,0x8` → `0x41376 call 0x25d490` → 与 `utils::set_smem_optin` 完全一致 | 已验证 |
| B6 | 选择规则 = `utils::is_aligned<DataT,W>({out,in},{stride})`，`W ∈ {16,8,4,2}`，取**满足的最大 W**，`ILP = W/sizeof(DataT)` | float `0x43409-0x4342b`（`or`两指针、`test al,0xf`、`lea rdx,[r9*4]; and edx,0xc`）→ 16 B；`0x43470-0x434c1`（`&7`、`stride&1`）→ 8 B；否则标量。half `0x4ac95-0x4ad38` 四级（16/8/4 B → ILP 8/4/2，余 1）。double `0x44d83-0x44dec` 两级（16 B → ILP 2，余 1） | 已验证 |
| B7 | B 是**运行期 bool**，在发射器内部再分派到 `B=true/false` 两个实例 | `HOST 0x41357 test cl,cl; je 0x41548`（两段几乎相同的代码，只差选中的 kernel） | 已验证 |
| B8 | NVTX 区间名是字面量 `"kernelcatcher::tensor_product::segmented_transpose"` | `HOST 0x433e5 lea rdi,[rip+…]=0x2b6590` 的 `.rodata` 内容 | 已验证 |
| B9 | 发射后 `cudaGetLastError()`，失败则抛格式化异常 | `HOST 0x4344a call 0x254370; test eax,eax; jne 错误分支(snprintf + __cxa_throw)` | 已验证 |
| B10 | **ILP 选择启发式不是推断，就是 B6**（因此 `.so` 的实例集合与 dtype 一一对应，无需 `// INFERRED`） | B6 的实例集合 = `all_syms` 的 26 个实例，完全吻合 | 已验证 |
| B11 | fallback 的触发条件只有「smem 放不下」，与对齐无关（对齐不足时用的是**标量 vectorised kernel ILP=1**，不是 fallback） | B6 的 else 分支仍调用 vectorised 发射器（`0x428c0`/`0x44230`），B3 才是 fallback | 已验证 |

## 4. 推断项 / 歧义项

代码里共 2 处 `// AMBIGUOUS:` 标注（N 的语义、fallback 的 32 bit 基址截断）。
**没有 `// INFERRED` 项**：ILP 选择的启发式原本准备「拍一个合理值」，但从 host 反汇编里直接读出来了（§3 B6），
所以它不是推断而是事实。下面 C1-C5 是仍然带推断成分的条目：

| # | 推断 | 依据 / 另一种读法 |
|---|---|---|
| C1 | 源码头里用 `#pragma unroll 1`（不是编译选项） | 依据：每条循环前都有 `.pragma "nounroll"`，nvcc 只在源码出现该 pragma 时生成它。**结论已由重建版复现**（逐 kernel 6/4 处，合计 188，与原版一致） |
| C2 | `N` 的语义（见 §1） | `// AMBIGUOUS`：另一种读法不改变任何代码，只影响注释 |
| C3 | fallback 的 32 bit 基址截断是**原样保留**还是「原版 bug」 | `// AMBIGUOUS`：这里照抄 PTX（大于 2^31 元素时行为不同）；「正确写法」应全 64 bit |
| C4 | phase2 的 `dst` 指针在源码头里是 `for` 内重算还是步进指针 | 原版是步进指针（strength reduction）；重建版让编译器自己决定，结果等价 |
| C5 | host 侧 `smem_bytes` 用 `2*align16(...)` 而不是 `align16 + stride*sizeof` | 已被 B2 证明是 `2*align16`，非推断 |

## 5. 与你给的解码的差异（我确认对的部分就不重复了）

1. **命名**：`v1/v2/v4` 是 **ILP**（`Li1E/Li2E/Li4E`），`N` 恒为 4。所以「N = vector width (1/2/4/8)」
   不成立；`.so` 里确实没有 float 的 ILP=8，但**有 fp16/bf16 的 ILP=8**、double 只有 1/2。
2. **相位 1 的起点**：`i = tid` 只对 ILP=1 成立；通式是 `i = tid*ILP`、步长 `128*ILP`、
   每次搬 ILP 个元素（`ld.global.v2/v4`）。且**没有尾部处理**，`stride % ILP == 0` 是硬要求。
3. **`byte_shift` 的算法**：你写的 `(stride*sizeof+15) & ~15` 与 PTX 完全一致 ✓（PTX 多出来的
   `shr.s64 63 / shr.u64 60` 只是编译器对负数的 round-to-zero 修正）。
4. **二维转置公式**：你的 `dst[v0+a*v1+b]=src[v0+b*v2+a]` 只对 **B=false** 成立；
   B=true 时 `src` 索引换成 `(j%v2)*v1 + j/v2`，输出布局也从 `(v2×v1)` 变成 `(v1×v2)`。
   你写的「`a`=v2 维、`b`=v1 维」在 B=true 下要整体对调。
5. **`segment_info` 第 4 个字段**：确实在记录里（`ld.global.v4` 一起读进来），但**全程未使用**。
6. **`smem_tmp`**：确认是 `.extern .shared .align 16 .b8`，且必须是**命名空间作用域**的
   `extern __shared__` 声明，否则 mangled name 会带函数作用域前缀。
7. 你未提到但存在的部分：`batch_size <= blockIdx.x` 早退、`num_segments<1` 跳过相位 2、
   第二个 barrier 无条件执行、host 侧的 `2*align16` 共享内存/`cudaFuncSetAttribute` opt-in/
   smem 超限转 fallback、以及 ILP 的 16 B 对齐选择链（§2/§3）。

## 6. 复现

```bash
cd /home/lyt/work/cueq/portkit
export CUDA_HOME=/home/linuxbrew/.linuxbrew/lib/python3.15/site-packages/nvidia/cu13
export PATH=$CUDA_HOME/bin:$PATH

# 编译（结果见 tests/compile_segmented_transpose.log）
nvcc -std=c++17 -ptx -arch=sm_90 -I src/native/include src/native/src/segmented_transpose.cu -o /tmp/st90.ptx
nvcc -std=c++17 -ptx -arch=sm_80 -I src/native/include src/native/src/segmented_transpose.cu -o /tmp/st80.ptx
nvcc -std=c++17 -ptx -arch=sm_90 -DKC_PORT_GENERIC_BACKEND=1 -I src/native/include \
     src/native/src/segmented_transpose.cu -o /tmp/st90_generic.ptx

# 补充证据：从 138 MB dump 里切出本文引用的两个 kernel（不修改 dump）
awk '/^\.visible \.entry _ZN13kernelcatcher14tensor_product26segmented_transpose_kernelI6__halfLi4ELb0ELi8EEE/{f=1} f{print} f&&/^}/{exit}' \
  decomp/libcue_ops.ptx.all > /tmp/half_ilp8.ptx
awk '/^\.visible \.entry _ZN13kernelcatcher14tensor_product26segmented_transpose_kernelIdLi4ELb0ELi2EEE/{f=1} f{print} f&&/^}/{exit}' \
  decomp/libcue_ops.ptx.all > /tmp/dbl_ilp2.ptx

# 符号集合比对（重建 vs .so）
grep -oE '^\.visible \.entry [^ (]+' /tmp/st90.ptx | awk '{print $3}' | sort -u > /tmp/mine.txt
grep -o '_ZN13kernelcatcher14tensor_product[0-9]*segmented_transpose[a-zA-Z_]*I[^ ]*' \
  decomp/all_syms.txt | sort -u > /tmp/so.txt
diff /tmp/so.txt /tmp/mine.txt     # 34 vs 34，逐字节相同

# host 侧反汇编（本文 §3 的全部地址）
objdump -d --start-address=0x433d0 --stop-address=0x43718 -M intel \
  ../x/cuequivariance_ops_cu13-0.14.0-py3-none-manylinux_2_24_x86_64.manylinux_2_28_x86_64/cuequivariance_ops/lib/libcue_ops.so
```

## 7. 已知的 codegen 偏差（语义无关，逐条列出以免被当成漏还原）

| 偏差 | 原因 |
|---|---|
| `.param .u64` / `mov.u32` / `ld.global.u32` vs 原版 `.param .u64 .ptr` / `mov.b32` / `ld.global.b32` | nvcc 13.5 的排版差异（原版用的是带 ABI `.ptr` 标注的构建） |
| 重建版每个 vectorised kernel 多一条入口处的 `cvta.to.global` | 同上（参数没有 `.ptr` 标注，必须显式转空间）；`ld.global` 目标一致 |
| `double`/ILP=1：原版把 8 B 搬运经一个 64 bit 标量（多 4×`mov.b64` + 2 对 `mov.pred`） | 原版源码经过了一个 64 bit 中间量；重建版直接 64 bit 搬运，位相同 |
| 原版把段拷贝强度削减成两个步进指针；重建版每次重算元素索引（≤ +8 条指令） | 编译器的 strength reduction 选择，`st.global`/`ld.global` 顺序一致 |
| 指令总数：float/ILP=1 原版 134 vs 重建 138 | 上述几条之和；**操作序列（相位 1→bar→段循环→bar→相位 3、全部循环界表达式、`div/mad` 索引式）完全一致** |

逐 kernel 指令数差（`mine - so`，34 个全覆盖；口径 = 去掉 `.reg/.param/.pragma` 行与寄存器编号后的指令条数，与原版同名 kernel 逐条对比，脚本见本节末）：

| 差值 | kernel 数 | 说明 |
|---|---|---|
| +2 | 18（全部 ILP≥2 的 vectorised） | 仅入口多两条 `cvta.to.global` |
| +4 | 6（float/half/bf16 的 ILP=1） | 同上 + 标量路径的两处指针重算 |
| +8 | 8（全部 fallback） | 原版把 gmem 拷贝强度削减成两个步进指针 |
| −27 | 2（`double`, ILP=1） | 原版把 8 B 搬运经 64 bit 标量（`mov.b64` 打包/解包 + 两对 `mov.pred`），重建版直接 `v2.u32` |

对比脚本（临时文件，可随时重建）：按 `.visible .entry` 切分 `/tmp/st90.ptx` 与
`decomp/libcue_ops.ptx.all`，对同名 entry 去掉寄存器编号 / 标签 / `.reg|.param|.pragma` 后统计指令条数。

/*
 * Reconstruction of cuEquivariance 0.14.0 `uniform_1d` -- C++ reference
 * interpreter + NVRTC delegation for the generated kernel.
 *
 * The CUDA-side entry points declared in
 *   cuequivariance_ops/equivariance/uniform1d/api.hh
 * are reproduced here verbatim:
 *
 *   extern int run_uniform_1d_cpu(KC_UNIFORM_1D_CPU_ARGUMENTS);
 *   extern int run_uniform_1d_cuda(KC_UNIFORM_1D_CPU_ARGUMENTS,
 *                                  bool ignore_first_batch_size_in_cache_key,
 *                                  void* stream);
 *   extern int64_t compile_uniform_1d_cuda(KC_UNIFORM_1D_PROBLEM_ARGUMENTS);
 *   extern int execute_uniform_1d_cuda(int64_t handle, int first_batch_size,
 *                                     std::vector<void*> const& buffers,
 *                                     std::vector<size_t> const& buffer_bytes,
 *                                     bool zero_output_buffers, void* stream);
 *
 * `run_uniform_1d_cpu` is a plain C++ interpreter of the very same semantics as
 * the emitted kernel (see src/codegen/uniform1d_codegen.py):
 *
 *   for every (operation, path):
 *     out[o][row_o * W_o + seg_o * E + k] += coeff * prod_{inputs} in[row_i * W_i + seg_i * E + k]
 *
 * where `row_*` is produced by the BatchDimension recursion
 *
 *   offset = 0
 *   for axis in 0 .. num_axes-1:
 *     kBatched -> offset * batch_sizes[axis]  + batch_idx_axis
 *     kShared  -> offset * 1                  + 0
 *     kIndexed -> offset * index_extent[r]    + idx_r[buffer_offset(num_buffers + r)]
 *
 * (the recursion into the index buffer is the "// INFERRED"/CONFIRMED note in the
 * generator; libcue_ops.so's calculateBufferOffset does exactly this, including
 * the 100-level recursion cap and signed int32/int64 index reads).
 *
 * Compiles with both nvcc and plain g++/clang++ -std=c++17 (no CUDA types are
 * used outside the NVRTC-guarded blocks).  Set KC_U1D_REFERENCE_SELFTEST to get
 * a small `main()` that runs deterministic problems and prints the results; that
 * is what tests/run_generator_tests.py uses to cross-check this interpreter
 * against the Python plan evaluator.
 */

#include "equivariance/uniform1d/api.hh"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>

#if __has_include(<nvrtc.h>)
#include <nvrtc.h>
#define KC_U1D_HAVE_NVRTC 1
#else
#define KC_U1D_HAVE_NVRTC 0
#endif

#if KC_U1D_HAVE_NVRTC && __has_include(<cuda.h>)
#include <cuda.h>
#define KC_U1D_HAVE_CUDA_DRIVER 1
#else
#define KC_U1D_HAVE_CUDA_DRIVER 0
#endif

#if KC_U1D_HAVE_CUDA_DRIVER
#include <atomic>
#include <unordered_map>
#endif

namespace kernelcatcher::equivariance::uniform_1d {

using namespace kernelcatcher::utils;

// --------------------------------------------------------------------------- //
// documented return codes (0 == ok)
// --------------------------------------------------------------------------- //

enum ReturnCode : int {
  kOk = 0,
  kErrorInvalidArgument = 1,      // NumPy/batch/dtype sizes do not line up
  kErrorUnsupportedDtype = 2,     // IO buffer dtype is not real (or index dtype not int)
  kErrorUnsupportedMathDtype = 3, // math_dtype is not fp32/fp64/fp16/bf16
  kErrorOperationWithoutOutput = 4,
  kErrorBufferTooSmall = 5,       // buffer_bytes / buffers vector too short
  kErrorIndexOutOfRange = 6,      // an index buffer value points outside its buffer
  kErrorRecursionTooDeep = 7,     // calculateBufferOffset depth > 100
  kErrorNvrtcUnavailable = 10,    // libnvrtc was not available at compile time
  kErrorNvrtcCompileFailed = 11,
  kErrorCudaDriverFailed = 12,
  kErrorInvalidHandle = 13,       // "Invalid uniform1d handle"
};

namespace {

// --------------------------------------------------------------------------- //
// error reporting
// --------------------------------------------------------------------------- //

std::string& error_slot() {
  static std::string message;
  return message;
}

int fail(int code, std::string const& message) {
  error_slot() = message;
  return code;
}

// --------------------------------------------------------------------------- //
// fp16 / bf16 bit-level helpers (identical in host and device compilation)
// --------------------------------------------------------------------------- //

inline uint32_t float_bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

inline float bits_float(uint32_t bits) {
  float value = 0.0f;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

// IEEE binary16, round-to-nearest-even.
inline uint16_t f32_to_f16_bits(float value) {
  uint32_t x = float_bits(value);
  uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
  int32_t exponent = static_cast<int32_t>((x >> 23) & 0xFFu) - 127;
  uint32_t mantissa = x & 0x7FFFFFu;

  if (((x >> 23) & 0xFFu) == 0xFFu) {  // inf / nan
    if (mantissa == 0) return static_cast<uint16_t>(sign | 0x7C00u);
    uint16_t payload = static_cast<uint16_t>(mantissa >> 13);
    if (payload == 0) payload = 1;
    return static_cast<uint16_t>(sign | 0x7C00u | payload);
  }
  if (exponent > 15) return static_cast<uint16_t>(sign | 0x7C00u);  // overflow
  if (exponent < -25) return sign;                                  // underflow

  if (exponent < -14) {  // subnormal
    mantissa |= 0x800000u;
    int shift = (-14 - exponent) + 13;
    uint32_t rounded = mantissa >> shift;
    uint32_t remainder = mantissa & ((1u << shift) - 1u);
    uint32_t half = 1u << (shift - 1);
    if (remainder > half || (remainder == half && (rounded & 1u))) rounded += 1;
    return static_cast<uint16_t>(sign | rounded);
  }

  uint32_t rounded = mantissa >> 13;
  uint32_t remainder = mantissa & 0x1FFFu;
  uint16_t result_exp = static_cast<uint16_t>(exponent + 15);
  if (remainder > 0x1000u || (remainder == 0x1000u && (rounded & 1u))) {
    rounded += 1;
    if (rounded == 0x400u) {
      rounded = 0;
      result_exp = static_cast<uint16_t>(result_exp + 1);
      if (result_exp >= 0x1Fu) return static_cast<uint16_t>(sign | 0x7C00u);
    }
  }
  return static_cast<uint16_t>(sign | (result_exp << 10) | rounded);
}

inline float f16_bits_to_f32(uint16_t half) {
  uint32_t sign = static_cast<uint32_t>(half & 0x8000u) << 16;
  uint32_t exponent = (half >> 10) & 0x1Fu;
  uint32_t mantissa = half & 0x3FFu;
  uint32_t bits = 0;
  if (exponent == 0) {
    if (mantissa == 0) {
      bits = sign;
    } else {  // subnormal
      uint32_t e = 127 - 15 + 1;
      while (!(mantissa & 0x400u)) {
        mantissa <<= 1;
        e -= 1;
      }
      mantissa &= 0x3FFu;
      bits = sign | (e << 23) | (mantissa << 13);
    }
  } else if (exponent == 0x1Fu) {
    bits = sign | 0x7F800000u | (mantissa << 13);
  } else {
    bits = sign | ((exponent - 15 + 127) << 23) | (mantissa << 13);
  }
  return bits_float(bits);
}

inline uint16_t f32_to_bf16_bits(float value) {
  uint32_t x = float_bits(value);
  if ((x & 0x7F800000u) == 0x7F800000u && (x & 0x007FFFFFu) != 0) {
    return static_cast<uint16_t>((x >> 16) | 0x0040u);  // keep NaN quiet
  }
  uint32_t rounding = 0x7FFFu + ((x >> 16) & 1u);
  return static_cast<uint16_t>((x + rounding) >> 16);
}

inline float bf16_bits_to_f32(uint16_t bits) {
  return bits_float(static_cast<uint32_t>(bits) << 16);
}

// --------------------------------------------------------------------------- //
// problem view (keeps the 19-argument macro readable everywhere below)
// --------------------------------------------------------------------------- //

struct ProblemView {
  Datatype math_dtype = Datatype::kFloat32;
  int operand_extent = 1;
  int num_inputs = 0;
  int num_outputs = 0;
  int num_index = 0;
  std::vector<Dimension> const* buffer_dim = nullptr;
  std::vector<int> const* buffer_num_segments = nullptr;
  std::vector<std::vector<BatchDimension>> const* batch_dim = nullptr;
  std::vector<std::vector<int>> const* index_configuration = nullptr;
  std::vector<int> const* index_extent = nullptr;
  std::vector<Datatype> const* dtypes = nullptr;
  std::vector<std::vector<int>> const* operations = nullptr;
  std::vector<int> const* num_paths = nullptr;
  std::vector<int> const* path_indices_start = nullptr;
  std::vector<int> const* path_coefficients_start = nullptr;
  std::vector<int> const* path_indices = nullptr;
  std::vector<double> const* path_coefficients = nullptr;
  std::vector<int> const* batch_sizes = nullptr;

  int num_buffers() const { return num_inputs + num_outputs; }
  int num_all_buffers() const { return num_buffers() + num_index; }
  int num_axes() const { return static_cast<int>(batch_sizes->size()); }
  bool is_output(int buffer_id) const {
    return buffer_id >= num_inputs && buffer_id < num_buffers();
  }
};

// INFERRED: the torch binding supplies batch_dim / index_configuration for the IO
// buffers only; index buffers then default to identity indexing (kBatched, no
// further indirection).  The Python generator pads the same way.
inline int batch_kind(ProblemView const& p, int buffer_id, int axis) {
  if (buffer_id >= static_cast<int>(p.batch_dim->size())) {
    return static_cast<int>(BatchDimension::kBatched);
  }
  return static_cast<int>((*p.batch_dim)[buffer_id][axis]);
}

inline int index_local(ProblemView const& p, int buffer_id, int axis) {
  if (buffer_id >= static_cast<int>(p.index_configuration->size())) return -1;
  return (*p.index_configuration)[buffer_id][axis];
}

ProblemView make_view(KC_UNIFORM_1D_PROBLEM_ARGUMENTS) {
  (void)name;  // the CPU interpreter / emitter do not need the kernel name
  ProblemView p;
  p.math_dtype = math_dtype;
  p.operand_extent = operand_extent;
  p.num_inputs = num_inputs;
  p.num_outputs = num_outputs;
  p.num_index = num_index;
  p.buffer_dim = &buffer_dim;
  p.buffer_num_segments = &buffer_num_segments;
  p.batch_dim = &batch_dim;
  p.index_configuration = &index_configuration;
  p.index_extent = &index_extent;
  p.dtypes = &dtypes;
  p.operations = &operations;
  p.num_paths = &num_paths;
  p.path_indices_start = &path_indices_start;
  p.path_coefficients_start = &path_coefficients_start;
  p.path_indices = &path_indices;
  p.path_coefficients = &path_coefficients;
  p.batch_sizes = &batch_sizes;
  return p;
}

// --------------------------------------------------------------------------- //
// geometry
// --------------------------------------------------------------------------- //

bool kc_is_real_dtype(Datatype dtype) {
  switch (dtype) {
    case Datatype::kFloat32:
    case Datatype::kFloat64:
    case Datatype::kFloat16:
    case Datatype::kBFloat16: return true;
    default: return false;
  }
}

bool is_index_dtype(Datatype dtype) {
  return dtype == Datatype::kInt32 || dtype == Datatype::kInt64;
}

int64_t axis_extent(ProblemView const& p, int buffer_id, int axis) {
  int kind = batch_kind(p, buffer_id, axis);
  if (kind == static_cast<int>(BatchDimension::kBatched)) {
    return (*p.batch_sizes)[axis];
  }
  if (kind == static_cast<int>(BatchDimension::kShared)) return 1;
  int local = index_local(p, buffer_id, axis);
  return (*p.index_extent)[local];
}

int64_t buffer_row_width(ProblemView const& p, int buffer_id) {
  if (buffer_id >= p.num_buffers()) {
    return (*p.index_extent)[buffer_id - p.num_buffers()];  // 1-D index buffer
  }
  int64_t segments = (*p.buffer_num_segments)[buffer_id];
  if ((*p.buffer_dim)[buffer_id] == Dimension::kOneDimensional) {
    return segments * p.operand_extent;
  }
  return segments;
}

int64_t buffer_num_rows(ProblemView const& p, int buffer_id) {
  if (buffer_id >= p.num_buffers()) return 1;  // index buffers are flat 1-D arrays
  int64_t rows = 1;
  for (int axis = 0; axis < p.num_axes(); ++axis) {
    rows *= axis_extent(p, buffer_id, axis);
  }
  return rows;
}

int64_t buffer_num_elements(ProblemView const& p, int buffer_id) {
  return buffer_num_rows(p, buffer_id) * buffer_row_width(p, buffer_id);
}

// --------------------------------------------------------------------------- //
// element access (buffer dtype <-> double)
// --------------------------------------------------------------------------- //

inline double load_element(Datatype dtype, void const* base, int64_t index) {
  switch (dtype) {
    case Datatype::kFloat32:
      return static_cast<double>(static_cast<float const*>(base)[index]);
    case Datatype::kFloat64:
      return static_cast<double const*>(base)[index];
    case Datatype::kFloat16:
      return static_cast<double>(f16_bits_to_f32(static_cast<uint16_t const*>(base)[index]));
    case Datatype::kBFloat16:
      return static_cast<double>(bf16_bits_to_f32(static_cast<uint16_t const*>(base)[index]));
    case Datatype::kInt32:
      return static_cast<double>(static_cast<int32_t const*>(base)[index]);
    case Datatype::kInt64:
      return static_cast<double>(static_cast<int64_t const*>(base)[index]);
    default:
      return 0.0;
  }
}

inline void store_element(Datatype dtype, void* base, int64_t index, double value) {
  switch (dtype) {
    case Datatype::kFloat32:
      static_cast<float*>(base)[index] = static_cast<float>(value);
      break;
    case Datatype::kFloat64:
      static_cast<double*>(base)[index] = value;
      break;
    case Datatype::kFloat16:
      static_cast<uint16_t*>(base)[index] = f32_to_f16_bits(static_cast<float>(value));
      break;
    case Datatype::kBFloat16:
      static_cast<uint16_t*>(base)[index] = f32_to_bf16_bits(static_cast<float>(value));
      break;
    case Datatype::kInt32:
      static_cast<int32_t*>(base)[index] = static_cast<int32_t>(value);
      break;
    case Datatype::kInt64:
      static_cast<int64_t*>(base)[index] = static_cast<int64_t>(value);
      break;
    default:
      break;
  }
}

inline int64_t load_index_value(Datatype dtype, void const* base, int64_t index) {
  // signed widen, exactly like the generated kernel's kc_load_index_<r>()
  if (dtype == Datatype::kInt32) {
    return static_cast<int64_t>(static_cast<int32_t const*>(base)[index]);
  }
  return static_cast<int64_t const*>(base)[index];
}

// --------------------------------------------------------------------------- //
// math policies: emulate the chosen math_dtype on the CPU
// --------------------------------------------------------------------------- //

struct MathFloat32 {
  static double round(double value) { return static_cast<double>(static_cast<float>(value)); }
};

struct MathFloat64 {
  static double round(double value) { return value; }
};

struct MathFloat16 {
  static double round(double value) {
    return static_cast<double>(f16_bits_to_f32(f32_to_f16_bits(static_cast<float>(value))));
  }
};

struct MathBFloat16 {
  static double round(double value) {
    return static_cast<double>(bf16_bits_to_f32(f32_to_bf16_bits(static_cast<float>(value))));
  }
};

// --------------------------------------------------------------------------- //
// validation
// --------------------------------------------------------------------------- //

int validate(ProblemView const& p) {
  if (p.num_inputs < 0) return fail(kErrorInvalidArgument, "num_inputs must be non-negative");
  if (p.num_outputs < 0) return fail(kErrorInvalidArgument, "num_outputs must be non-negative");
  if (p.num_index < 0) return fail(kErrorInvalidArgument, "num_index must be non-negative");
  if (p.operand_extent < 1) return fail(kErrorInvalidArgument, "need operand_extent >= 1");
  if (p.batch_sizes->empty()) {
    return fail(kErrorInvalidArgument, "batch_sizes must have at least one element (axis 0)");
  }
  for (int axis = 0; axis < p.num_axes(); ++axis) {
    if ((*p.batch_sizes)[axis] < 0) {
      return fail(kErrorInvalidArgument, "batch_sizes[axis] must be non-negative");
    }
  }
  int nb = p.num_buffers();
  if (static_cast<int>(p.buffer_dim->size()) != nb ||
      static_cast<int>(p.buffer_num_segments->size()) != nb) {
    return fail(kErrorInvalidArgument, "buffer_dim / buffer_num_segments size mismatch");
  }
  if (static_cast<int>(p.dtypes->size()) != p.num_all_buffers()) {
    return fail(kErrorInvalidArgument, "dtypes size mismatch");
  }
  int batch_dim_size = static_cast<int>(p.batch_dim->size());
  int index_conf_size = static_cast<int>(p.index_configuration->size());
  if (batch_dim_size < nb || index_conf_size < nb ||
      (batch_dim_size != nb && batch_dim_size != p.num_all_buffers()) ||
      (index_conf_size != nb && index_conf_size != p.num_all_buffers())) {
    return fail(kErrorInvalidArgument, "batch_dim / index_buffer size mismatch");
  }
  if (static_cast<int>(p.index_extent->size()) != p.num_index) {
    return fail(kErrorInvalidArgument, "index_buffer extents size mismatch");
  }
  for (int b = 0; b < p.num_all_buffers(); ++b) {
    if (b < batch_dim_size && static_cast<int>((*p.batch_dim)[b].size()) != p.num_axes()) {
      return fail(kErrorInvalidArgument, "batch_dim[buffer] has wrong size");
    }
    if (b < index_conf_size &&
        static_cast<int>((*p.index_configuration)[b].size()) != p.num_axes()) {
      return fail(kErrorInvalidArgument, "index_buffer[buffer] has wrong size");
    }
    for (int axis = 0; axis < p.num_axes(); ++axis) {
      int kind = batch_kind(p, b, axis);
      if (kind < 0 || kind > 2) {
        return fail(kErrorInvalidArgument, "batch_dim value out of range");
      }
      int local = index_local(p, b, axis);
      if (local < -1 || local >= p.num_index) {
        return fail(kErrorInvalidArgument, "index_buffer[buffer][axis] is invalid (must be >= -1)");
      }
    }
  }
  if (!kc_is_real_dtype(p.math_dtype)) {
    return fail(kErrorUnsupportedMathDtype, "math_dtype must be fp32 or fp64 or fp16 or bf16");
  }
  for (int b = 0; b < nb; ++b) {
    int dim = static_cast<int>((*p.buffer_dim)[b]);
    if (dim != static_cast<int>(Dimension::kScalar) &&
        dim != static_cast<int>(Dimension::kOneDimensional)) {
      return fail(kErrorInvalidArgument, "buffer_dim value out of range");
    }
    if ((*p.buffer_num_segments)[b] < 0) {
      return fail(kErrorInvalidArgument, "buffer_num_segments must be non-negative");
    }
    if (!kc_is_real_dtype((*p.dtypes)[b])) {
      return fail(kErrorUnsupportedDtype, "unexpected buffer dtype (IO buffers must be real)");
    }
  }
  for (int r = 0; r < p.num_index; ++r) {
    if (!is_index_dtype((*p.dtypes)[nb + r])) {
      return fail(kErrorUnsupportedDtype, "unexpected index buffer dtype (must be int32/int64)");
    }
    if ((*p.index_extent)[r] < 0) {
      return fail(kErrorInvalidArgument, "index_extent must be non-negative");
    }
  }
  if (p.math_dtype == Datatype::kFloat16) {
    for (int b = 0; b < nb; ++b) {
      if ((*p.dtypes)[b] == Datatype::kBFloat16) {
        return fail(kErrorUnsupportedDtype,
                    "bf16 input buffers with fp16 math_dtype are not supported");
      }
    }
  }
  if (p.math_dtype == Datatype::kBFloat16) {
    for (int b = 0; b < nb; ++b) {
      if ((*p.dtypes)[b] == Datatype::kFloat16) {
        return fail(kErrorUnsupportedDtype,
                    "fp16 input buffers with bf16 math_dtype are not supported");
      }
    }
  }
  if (p.num_paths->size() != p.operations->size() ||
      p.path_indices_start->size() != p.operations->size() ||
      p.path_coefficients_start->size() != p.operations->size()) {
    return fail(kErrorInvalidArgument, "per-operation arrays size mismatch");
  }
  for (size_t op_index = 0; op_index < p.operations->size(); ++op_index) {
    std::vector<int> const& operation = (*p.operations)[op_index];
    if (operation.empty()) {
      return fail(kErrorInvalidArgument, "operation is empty");
    }
    int outputs = 0;
    for (int buffer_id : operation) {
      if (buffer_id < 0 || buffer_id >= nb) {
        return fail(kErrorInvalidArgument, "operation references an unknown buffer");
      }
      if (p.is_output(buffer_id)) outputs += 1;
    }
    if (outputs == 0) {
      return fail(kErrorOperationWithoutOutput, "operation does not contain an output buffer");
    }
    if (outputs != 1) {
      return fail(kErrorOperationWithoutOutput,
                  "operation contains more than one output buffer");
    }
    int n_paths = (*p.num_paths)[op_index];
    if (n_paths < 0) return fail(kErrorInvalidArgument, "num_paths must be non-negative");
    int64_t i0 = (*p.path_indices_start)[op_index];
    int64_t c0 = (*p.path_coefficients_start)[op_index];
    int64_t used_indices = i0 + static_cast<int64_t>(n_paths) *
                                     static_cast<int64_t>(operation.size());
    if (i0 < 0 || used_indices > static_cast<int64_t>(p.path_indices->size())) {
      return fail(kErrorInvalidArgument, "path_indices out of range");
    }
    if (c0 < 0 || c0 + n_paths > static_cast<int64_t>(p.path_coefficients->size())) {
      return fail(kErrorInvalidArgument, "path_coefficients out of range");
    }
  }
  return kOk;
}

// --------------------------------------------------------------------------- //
// the BatchDimension recursion (row offset), depth capped like libcue_ops.so
// --------------------------------------------------------------------------- //

int64_t row_offset(ProblemView const& p,
                   int buffer_id,
                   std::vector<int64_t> const& coords,
                   std::vector<void*> const& buffers,
                   int depth) {
  if (depth > 100) return -1;  // "calculateBufferOffset recursion depth exceeded 100"
  int64_t offset = 0;
  for (int axis = 0; axis < p.num_axes(); ++axis) {
    int kind = batch_kind(p, buffer_id, axis);
    if (kind == static_cast<int>(BatchDimension::kShared)) continue;
    if (kind == static_cast<int>(BatchDimension::kBatched)) {
      offset = offset * (*p.batch_sizes)[axis] + coords[axis];
      continue;
    }
    int local = index_local(p, buffer_id, axis);
    int global_index = p.num_buffers() + local;
    int64_t position = row_offset(p, global_index, coords, buffers, depth + 1);
    if (position < 0) return -1;
    int64_t limit = buffer_num_elements(p, global_index);
    if (position >= limit) return -2;
    Datatype dtype = (*p.dtypes)[global_index];
    int64_t value = load_index_value(dtype, buffers[global_index], position);
    offset = offset * (*p.index_extent)[local] + value;
  }
  return offset;
}

// --------------------------------------------------------------------------- //
// CPU interpreter
// --------------------------------------------------------------------------- //

template <class Math>
int run_cpu_impl(ProblemView const& p,
                 std::vector<void*> const& buffers,
                 std::vector<size_t> const& buffer_bytes,
                 bool zero_output_buffers) {
  int rc = validate(p);
  if (rc != kOk) return rc;

  int nb = p.num_buffers();
  if (static_cast<int>(buffers.size()) < p.num_all_buffers() ||
      static_cast<int>(buffer_bytes.size()) < p.num_all_buffers()) {
    return fail(kErrorInvalidArgument, "buffers / buffer_bytes size mismatch");
  }
  for (int b = 0; b < nb; ++b) {
    if (buffers[b] == nullptr) {
      return fail(kErrorInvalidArgument, "null buffer pointer");
    }
  }
  for (int r = 0; r < p.num_index; ++r) {
    if (buffers[nb + r] == nullptr) {
      return fail(kErrorInvalidArgument, "null index buffer pointer");
    }
  }
  for (int b = 0; b < p.num_all_buffers(); ++b) {
    size_t dtype_size = static_cast<size_t>(size_of((*p.dtypes)[b]));
    if (dtype_size == static_cast<size_t>(-1)) {
      return fail(kErrorUnsupportedDtype, "unsupported data type");
    }
    size_t needed = static_cast<size_t>(buffer_num_elements(p, b)) * dtype_size;
    if (buffer_bytes[b] < needed) {
      return fail(kErrorBufferTooSmall, "buffer is smaller than the problem requires");
    }
  }

  if (zero_output_buffers) {
    for (int b = p.num_inputs; b < nb; ++b) {
      std::memset(buffers[b], 0, buffer_bytes[b]);
    }
  }

  int64_t total_batch = 1;
  for (int axis = 0; axis < p.num_axes(); ++axis) {
    total_batch *= (*p.batch_sizes)[axis];
  }
  if (total_batch == 0) return kOk;

  std::vector<int64_t> coords(static_cast<size_t>(p.num_axes()), 0);
  std::vector<int64_t> rows;

  for (int64_t flat = 0; flat < total_batch; ++flat) {
    // decompose the flat batch index (row-major over the batch axes)
    {
      int64_t rest = flat;
      for (int axis = p.num_axes() - 1; axis >= 0; --axis) {
        int64_t size = (*p.batch_sizes)[axis];
        coords[axis] = size > 0 ? (rest % size) : 0;
        rest = size > 0 ? (rest / size) : rest;
      }
    }

    for (size_t op_index = 0; op_index < p.operations->size(); ++op_index) {
      std::vector<int> const& operation = (*p.operations)[op_index];
      int out_pos = -1;
      for (size_t pos = 0; pos < operation.size(); ++pos) {
        if (p.is_output(operation[pos])) out_pos = static_cast<int>(pos);
      }
      if (out_pos < 0) {
        return fail(kErrorOperationWithoutOutput, "operation does not contain an output buffer");
      }

      // per-operand row offsets do not depend on the path
      rows.assign(operation.size(), 0);
      for (size_t pos = 0; pos < operation.size(); ++pos) {
        int64_t row = row_offset(p, operation[pos], coords, buffers, 0);
        if (row == -1) return fail(kErrorRecursionTooDeep, "calculateBufferOffset recursion depth exceeded 100");
        if (row == -2) return fail(kErrorIndexOutOfRange, "index buffer value out of range");
        rows[pos] = row;
      }

      bool any_1d = false;
      for (int buffer_id : operation) {
        if ((*p.buffer_dim)[buffer_id] == Dimension::kOneDimensional) any_1d = true;
      }
      int k_count = any_1d ? p.operand_extent : 1;

      int n_paths = (*p.num_paths)[op_index];
      int n_ops = static_cast<int>(operation.size());
      for (int path = 0; path < n_paths; ++path) {
        int64_t index_base = (*p.path_indices_start)[op_index] +
                             static_cast<int64_t>(path) * n_ops;
        double coefficient = (*p.path_coefficients)[
            (*p.path_coefficients_start)[op_index] + path];

        for (int k = 0; k < k_count; ++k) {
          double acc = Math::round(coefficient);
          for (int pos = 0; pos < n_ops; ++pos) {
            if (pos == out_pos) continue;
            int buffer_id = operation[pos];
            int segment = (*p.path_indices)[index_base + pos];
            int64_t width = buffer_row_width(p, buffer_id);
            int64_t offset;
            if ((*p.buffer_dim)[buffer_id] == Dimension::kOneDimensional) {
              offset = rows[pos] * width + static_cast<int64_t>(segment) * p.operand_extent + k;
            } else {
              offset = rows[pos] * width + segment;
            }
            int64_t limit = buffer_num_elements(p, buffer_id);
            if (offset < 0 || offset >= limit) {
              return fail(kErrorIndexOutOfRange, "element offset out of range");
            }
            Datatype dtype = (*p.dtypes)[buffer_id];
            acc = Math::round(acc * load_element(dtype, buffers[buffer_id], offset));
          }

          int out_buffer = operation[out_pos];
          int segment = (*p.path_indices)[index_base + out_pos];
          int64_t width = buffer_row_width(p, out_buffer);
          int64_t offset;
          if ((*p.buffer_dim)[out_buffer] == Dimension::kOneDimensional) {
            offset = rows[out_pos] * width +
                     static_cast<int64_t>(segment) * p.operand_extent + k;
          } else {
            offset = rows[out_pos] * width + segment;
          }
          int64_t limit = buffer_num_elements(p, out_buffer);
          if (offset < 0 || offset >= limit) {
            return fail(kErrorIndexOutOfRange, "output offset out of range");
          }
          Datatype dtype = (*p.dtypes)[out_buffer];
          double previous = load_element(dtype, buffers[out_buffer], offset);
          store_element(dtype, buffers[out_buffer], offset, Math::round(previous + acc));
        }
      }
    }
  }
  return kOk;
}

int run_cpu_dispatch(ProblemView const& p,
                     std::vector<void*> const& buffers,
                     std::vector<size_t> const& buffer_bytes,
                     bool zero_output_buffers) {
  switch (p.math_dtype) {
    case Datatype::kFloat32:
      return run_cpu_impl<MathFloat32>(p, buffers, buffer_bytes, zero_output_buffers);
    case Datatype::kFloat64:
      return run_cpu_impl<MathFloat64>(p, buffers, buffer_bytes, zero_output_buffers);
    case Datatype::kFloat16:
      return run_cpu_impl<MathFloat16>(p, buffers, buffer_bytes, zero_output_buffers);
    case Datatype::kBFloat16:
      return run_cpu_impl<MathBFloat16>(p, buffers, buffer_bytes, zero_output_buffers);
    default:
      return fail(kErrorUnsupportedMathDtype, "Unsupported math data type");
  }
}

}  // namespace

// --------------------------------------------------------------------------- //
// public: error message accessor
// --------------------------------------------------------------------------- //

std::string const& uniform_1d_last_error() { return error_slot(); }

// --------------------------------------------------------------------------- //
// public: CPU reference
// --------------------------------------------------------------------------- //

extern int run_uniform_1d_cpu(KC_UNIFORM_1D_CPU_ARGUMENTS) {
  error_slot().clear();
  ProblemView p = make_view(name, math_dtype, operand_extent, num_inputs, num_outputs,
                            num_index, buffer_dim, buffer_num_segments, batch_dim,
                            index_configuration, index_extent, dtypes, operations,
                            num_paths, path_indices_start, path_coefficients_start,
                            path_indices, path_coefficients, batch_sizes);
  return run_cpu_dispatch(p, buffers, buffer_bytes, zero_output_buffers);
}

// --------------------------------------------------------------------------- //
// CUDA source emission (mirrors src/codegen/uniform1d_codegen.py, generic backend)
// --------------------------------------------------------------------------- //

namespace {

std::string ctype_of(Datatype dtype) {
  switch (dtype) {
    case Datatype::kFloat32: return "float";
    case Datatype::kFloat64: return "double";
    case Datatype::kFloat16: return "__half";
    case Datatype::kBFloat16: return "__nv_bfloat16";
    case Datatype::kInt32: return "int";
    case Datatype::kInt64: return "long long";
    default: return "void";
  }
}

std::string math_ctype_of(Datatype dtype) {
  switch (dtype) {
    case Datatype::kFloat64: return "double";
    case Datatype::kFloat16: return "__half";
    case Datatype::kBFloat16: return "__nv_bfloat16";
    default: return "float";
  }
}

char const* tag_of(Datatype dtype) {
  switch (dtype) {
    case Datatype::kFloat32: return "f32";
    case Datatype::kFloat64: return "f64";
    case Datatype::kFloat16: return "f16";
    case Datatype::kBFloat16: return "bf16";
    case Datatype::kInt32: return "i32";
    case Datatype::kInt64: return "i64";
    default: return "x";
  }
}

std::string num(int64_t value) { return std::to_string(value); }

// exact round-trip formatting for path coefficients (std::to_string has 6 digits)
std::string fmt_double(double value) {
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "%.17g", value);
  std::string text(buffer);
  if (text.find('.') == std::string::npos && text.find('e') == std::string::npos &&
      text.find("inf") == std::string::npos && text.find("nan") == std::string::npos) {
    text += ".0";
  }
  return text;
}

std::string sanitize(std::string const& name) {
  std::string out;
  for (char c : name) {
    bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
              c == '_';
    out.push_back(ok ? c : '_');
  }
  if (out.empty() || (out[0] >= '0' && out[0] <= '9')) out = "u1d_" + out;
  return out;
}

std::string render_row(ProblemView const& p, int buffer_id, int depth) {
  std::string acc = "0";
  if (depth > 100) return acc;
  for (int axis = 0; axis < p.num_axes(); ++axis) {
    int kind = batch_kind(p, buffer_id, axis);
    if (kind == static_cast<int>(BatchDimension::kShared)) continue;
    int64_t extent = axis_extent(p, buffer_id, axis);
    std::string term;
    if (kind == static_cast<int>(BatchDimension::kBatched)) {
      term = "kc_c" + num(axis);
    } else {
      int local = index_local(p, buffer_id, axis);
      int global_index = p.num_buffers() + local;
      term = "kc_load_index_" + num(local) + "(kc_b" + num(global_index) + ", " +
             render_row(p, global_index, depth + 1) + ")";
    }
    acc = "(" + acc + " * " + num(extent) + " + " + term + ")";
  }
  if (acc == "0") acc = "(long)0";
  return "(long)" + acc;
}

std::string render_index(ProblemView const& p, int buffer_id, int segment, bool with_k) {
  int64_t width = buffer_row_width(p, buffer_id);
  bool is_1d = (buffer_id < p.num_buffers()) &&
               ((*p.buffer_dim)[buffer_id] == Dimension::kOneDimensional);
  int64_t inner = is_1d ? static_cast<int64_t>(segment) * p.operand_extent : segment;
  std::string text = render_row(p, buffer_id, 0) + " * " + num(width) + " + " + num(inner);
  if (is_1d && p.operand_extent > 1) {
    if (with_k) text += " + kc_k";
  }
  return "(" + text + ")";
}

std::string emit_source(ProblemView const& p) {
  std::string out;
  std::string base = sanitize(std::string("u1d_problem"));
  std::string ns = "kc_u1d_ref_" + base;
  std::string entry = base + "_u1d_kernel";
  std::string launcher = base + "_u1d_launch";
  std::string math_t = math_ctype_of(p.math_dtype);
  int nb = p.num_buffers();

  out += "// uniform_1d kernel emitted by uniform1d_reference.cu (generic backend)\n";
  out += "#include <cuda_runtime.h>\n#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n\n";
  out += "namespace " + ns + " {\n\n";
  out += "using math_t = " + math_t + ";\n";
  out += "constexpr int kBlockSize = 128;\n";
  {
    int64_t total_batch = 1;
    for (int axis = 0; axis < p.num_axes(); ++axis) total_batch *= (*p.batch_sizes)[axis];
    out += "constexpr long kBatchTotal = " + num(total_batch) + ";\n\n";
  }

  // load helpers
  out += "__device__ __forceinline__ math_t kc_ld_f32(const float* __restrict__ p, long i) { return (math_t)p[i]; }\n";
  out += "__device__ __forceinline__ math_t kc_ld_f64(const double* __restrict__ p, long i) { return (math_t)p[i]; }\n";
  out += "__device__ __forceinline__ math_t kc_ld_f16(const __half* __restrict__ p, long i) { return (math_t)__half2float(p[i]); }\n";
  out += "__device__ __forceinline__ math_t kc_ld_bf16(const __nv_bfloat16* __restrict__ p, long i) { return (math_t)__bfloat162float(p[i]); }\n";
  for (int r = 0; r < p.num_index; ++r) {
    out += "__device__ __forceinline__ long kc_load_index_" + num(r) + "(const " +
           ctype_of((*p.dtypes)[nb + r]) + "* __restrict__ p, long i) { return (long)p[i]; }\n";
  }
  out += "\n";

  // kernel
  out += "extern \"C\" __global__ void __launch_bounds__(kBlockSize) " + entry + "(\n";
  for (int b = 0; b < p.num_all_buffers(); ++b) {
    out += std::string("    ") + (p.is_output(b) ? "" : "const ") + ctype_of((*p.dtypes)[b]) +
           "* __restrict__ kc_b" + num(b) + (b + 1 == p.num_all_buffers() ? "\n" : ",\n");
  }
  out += ") {\n";
  out += "  const long kc_batch = (long)blockIdx.y;\n";
  out += "  const long kc_e = (long)blockIdx.x * (long)blockDim.x + (long)threadIdx.x;\n";

  int max_width = 0;
  for (int b = p.num_inputs; b < nb; ++b) {
    int64_t width = buffer_row_width(p, b);
    if (width > max_width) max_width = static_cast<int>(width);
  }

  // coordinate decomposition
  for (int axis = 0; axis < p.num_axes(); ++axis) {
    int64_t stride = 1;
    for (int inner = axis + 1; inner < p.num_axes(); ++inner) {
      stride *= (*p.batch_sizes)[inner] > 0 ? (*p.batch_sizes)[inner] : 1;
    }
    int64_t size = (*p.batch_sizes)[axis] > 0 ? (*p.batch_sizes)[axis] : 1;
    if (size == 1) {
      out += "  const int kc_c" + num(axis) + " = 0;\n";
    } else if (stride == 1) {
      out += "  const int kc_c" + num(axis) + " = (int)(kc_batch % " + num(size) + ");\n";
    } else {
      out += "  const int kc_c" + num(axis) + " = (int)((kc_batch / " + num(stride) +
             ") % " + num(size) + ");\n";
    }
  }

  for (int out_buffer = p.num_inputs; out_buffer < nb; ++out_buffer) {
    int64_t width = buffer_row_width(p, out_buffer);
    bool out_1d = (*p.buffer_dim)[out_buffer] == Dimension::kOneDimensional;
    int64_t segments = (*p.buffer_num_segments)[out_buffer];
    out += "\n  // output buffer " + num(out_buffer) + " (row width " + num(width) + ")\n";
    out += "  if (kc_e < " + num(width) + ") {\n";
    if (out_1d && p.operand_extent > 1) {
      out += "    const int kc_seg = (int)(kc_e / " + num(p.operand_extent) + ");\n";
      out += "    const int kc_k = (int)(kc_e - (long)kc_seg * " + num(p.operand_extent) + ");\n";
    } else {
      out += "    const int kc_seg = (int)kc_e;\n";
    }

    // per segment: emit the paths whose output segment matches
    out += "    switch (kc_seg) {\n";
    for (int64_t seg = 0; seg < segments; ++seg) {
      // find paths for this output segment (across all operations writing it)
      std::string body;
      int emitted = 0;
      for (size_t op_index = 0; op_index < p.operations->size(); ++op_index) {
        std::vector<int> const& operation = (*p.operations)[op_index];
        int out_pos = -1;
        for (size_t pos = 0; pos < operation.size(); ++pos) {
          if (p.is_output(operation[pos])) out_pos = static_cast<int>(pos);
        }
        if (out_pos < 0 || operation[out_pos] != out_buffer) continue;
        int n_paths = (*p.num_paths)[op_index];
        int n_ops = static_cast<int>(operation.size());
        bool any_1d = false;
        for (int buffer_id : operation) {
          if ((*p.buffer_dim)[buffer_id] == Dimension::kOneDimensional) any_1d = true;
        }
        int k_count = (out_1d || !any_1d) ? 0 : p.operand_extent;
        for (int path = 0; path < n_paths; ++path) {
          int64_t base = (*p.path_indices_start)[op_index] +
                         static_cast<int64_t>(path) * n_ops;
          if ((*p.path_indices)[base + out_pos] != seg) continue;
          double coefficient = (*p.path_coefficients)[
              (*p.path_coefficients_start)[op_index] + path];
          std::string statement = "kc_acc += (math_t)" + fmt_double(coefficient);
          for (int pos = 0; pos < n_ops; ++pos) {
            if (pos == out_pos) continue;
            int buffer_id = operation[pos];
            int segment = (*p.path_indices)[base + pos];
            statement += " * kc_ld_" + std::string(tag_of((*p.dtypes)[buffer_id])) + "(kc_b" +
                         num(buffer_id) + ", " + render_index(p, buffer_id, segment, true) + ")";
          }
          statement += ";";
          if (k_count > 1) {
            body += "        for (int kc_k = 0; kc_k < " + num(k_count) + "; ++kc_k) {\n";
            body += "          " + statement + "\n";
            body += "        }\n";
          } else {
            body += "        " + statement + "\n";
          }
          emitted += 1;
        }
      }
      if (emitted == 0) continue;
      out += "      case " + num(seg) + ": {\n";
      out += "        math_t kc_acc = (math_t)0;\n";
      out += body;
      bool is_1d_out = out_1d;
      int64_t inner = is_1d_out ? seg * p.operand_extent : seg;
      std::string store = std::string("kc_b") + num(out_buffer) + "[" + render_row(p, out_buffer, 0) +
                          " * " + num(width) + " + " + num(inner) + "]";
      std::string store_text;
      switch ((*p.dtypes)[out_buffer]) {
        case Datatype::kFloat16:
          store_text = "kc_b" + num(out_buffer) + "[" + render_row(p, out_buffer, 0) + " * " +
                       num(width) + " + " + num(inner) + "] = __float2half_rn((float)kc_acc);";
          break;
        case Datatype::kBFloat16:
          store_text = "kc_b" + num(out_buffer) + "[" + render_row(p, out_buffer, 0) + " * " +
                       num(width) + " + " + num(inner) +
                       "] = __float2bfloat16_rn((float)kc_acc);";
          break;
        default:
          store_text = "kc_b" + num(out_buffer) + "[" + render_row(p, out_buffer, 0) + " * " +
                       num(width) + " + " + num(inner) + "] += kc_acc;";
          break;
      }
      out += "        " + store_text + "\n";
      out += "      } break;\n";
      (void)store;
    }
    out += "      default: break;\n";
    out += "    }\n";
    out += "  }\n";
  }
  out += "}\n\n";

  // launcher
  out += "extern \"C\" int " + launcher + "(\n";
  for (int b = 0; b < p.num_all_buffers(); ++b) {
    out += std::string("    ") + (p.is_output(b) ? "" : "const ") + ctype_of((*p.dtypes)[b]) +
           "* kc_b" + num(b) + ",\n";
  }
  out += "    int zero_output_buffers,\n    cudaStream_t stream) {\n";
  out += "  if (zero_output_buffers) {\n";
  for (int b = p.num_inputs; b < nb; ++b) {
    size_t bytes = static_cast<size_t>(buffer_num_elements(p, b)) *
                   static_cast<size_t>(size_of((*p.dtypes)[b]));
    out += "    cudaMemsetAsync(kc_b" + num(b) + ", 0, " + num(static_cast<int64_t>(bytes)) +
           ", stream);\n";
  }
  out += "  }\n";
  out += "  dim3 grid((unsigned)((" + num(max_width) + " + kBlockSize - 1) / kBlockSize), "
         "(unsigned)kBatchTotal, 1);\n";
  out += "  dim3 block(kBlockSize, 1, 1);\n";
  out += "  " + entry + "<<<grid, block, 0, stream>>>(";
  for (int b = 0; b < p.num_all_buffers(); ++b) {
    out += "kc_b" + num(b) + (b + 1 == p.num_all_buffers() ? "" : ", ");
  }
  out += ");\n  return (int)cudaGetLastError();\n}\n\n";
  out += "}  // namespace " + ns + "\n";
  (void)launcher;
  return out;
}

}  // namespace

// --------------------------------------------------------------------------- //
// public: NVRTC compile / execute
// --------------------------------------------------------------------------- //

namespace {

#if KC_U1D_HAVE_CUDA_DRIVER
struct CompiledPlan {
  CUmodule module = nullptr;
  CUfunction function = nullptr;
  int num_inputs = 0;
  int num_outputs = 0;
  int num_all_buffers = 0;
  int max_width = 1;
  int total_batch = 1;
};

std::unordered_map<int64_t, CompiledPlan>& registry() {
  static std::unordered_map<int64_t, CompiledPlan> table;
  return table;
}

std::atomic<int64_t>& next_handle() {
  static std::atomic<int64_t> value{1};
  return value;
}
#endif

}  // namespace

// Returns a positive opaque handle (>= 1) on success, or `-ReturnCode` on failure;
// the reason is always available through uniform_1d_last_error().  Handles are
// validated by execute_uniform_1d_cuda ("Invalid uniform1d handle").
extern int64_t compile_uniform_1d_cuda(KC_UNIFORM_1D_PROBLEM_ARGUMENTS) {
  error_slot().clear();
  ProblemView p = make_view(name, math_dtype, operand_extent, num_inputs, num_outputs,
                            num_index, buffer_dim, buffer_num_segments, batch_dim,
                            index_configuration, index_extent, dtypes, operations,
                            num_paths, path_indices_start, path_coefficients_start,
                            path_indices, path_coefficients, batch_sizes);
  int rc = validate(p);
  if (rc != kOk) return -static_cast<int64_t>(rc);

#if !(KC_U1D_HAVE_NVRTC && KC_U1D_HAVE_CUDA_DRIVER)
  // No NVRTC in this build: report it, never fake a handle.
  (void)emit_source(p);
  fail(kErrorNvrtcUnavailable,
       "uniform_1d: built without libnvrtc (<nvrtc.h> not found at compile time)");
  return -static_cast<int64_t>(kErrorNvrtcUnavailable);
#else
  std::string source = emit_source(p);
  nvrtcProgram program = nullptr;
  nvrtcResult status = nvrtcCreateProgram(&program, source.c_str(), "uniform_1d.cu", 0,
                                          nullptr, nullptr);
  if (status != NVRTC_SUCCESS) {
    return -static_cast<int64_t>(fail(kErrorNvrtcCompileFailed, "nvrtcCreateProgram failed"));
  }
  const char* options[] = {"--gpu-architecture=compute_90", "--std=c++17"};
  status = nvrtcCompileProgram(program, 2, options);
  if (status != NVRTC_SUCCESS) {
    size_t log_size = 0;
    nvrtcGetProgramLogSize(program, &log_size);
    std::string log(log_size, '\0');
    nvrtcGetProgramLog(program, &log[0]);
    nvrtcDestroyProgram(&program);
    return -static_cast<int64_t>(fail(kErrorNvrtcCompileFailed, "nvrtc: " + log));
  }
  size_t ptx_size = 0;
  if (nvrtcGetPTXSize(program, &ptx_size) != NVRTC_SUCCESS) {
    nvrtcDestroyProgram(&program);
    return -static_cast<int64_t>(fail(kErrorNvrtcCompileFailed, "nvrtcGetPTXSize failed"));
  }
  std::string ptx(ptx_size, '\0');
  nvrtcGetPTX(program, &ptx[0]);
  nvrtcDestroyProgram(&program);

  if (cuInit(0) != CUDA_SUCCESS) {
    return -static_cast<int64_t>(fail(kErrorCudaDriverFailed, "cuInit failed"));
  }
  CompiledPlan plan;
  if (cuModuleLoadData(&plan.module, ptx.c_str()) != CUDA_SUCCESS) {
    return -static_cast<int64_t>(fail(kErrorCudaDriverFailed, "cuModuleLoadData failed"));
  }
  std::string kernel_name = sanitize("u1d_problem") + "_u1d_kernel";
  if (cuModuleGetFunction(&plan.function, plan.module, kernel_name.c_str()) != CUDA_SUCCESS) {
    cuModuleUnload(plan.module);
    return -static_cast<int64_t>(fail(kErrorCudaDriverFailed, "kernel not found"));
  }
  plan.num_inputs = p.num_inputs;
  plan.num_outputs = p.num_outputs;
  plan.num_all_buffers = p.num_all_buffers();
  for (int b = p.num_inputs; b < p.num_buffers(); ++b) {
    int64_t width = buffer_row_width(p, b);
    if (width > plan.max_width) plan.max_width = static_cast<int>(width);
  }
  plan.total_batch = 1;
  for (int axis = 0; axis < p.num_axes(); ++axis) plan.total_batch *= (*p.batch_sizes)[axis];
  int64_t handle = next_handle().fetch_add(1);
  registry()[handle] = plan;
  return handle;
#endif
}

extern int execute_uniform_1d_cuda(int64_t handle,
                                   int first_batch_size,
                                   std::vector<void*> const& buffers,
                                   std::vector<size_t> const& buffer_bytes,
                                   bool zero_output_buffers,
                                   void* stream) {
  error_slot().clear();
#if !(KC_U1D_HAVE_NVRTC && KC_U1D_HAVE_CUDA_DRIVER)
  (void)handle;
  (void)first_batch_size;
  (void)buffers;
  (void)buffer_bytes;
  (void)zero_output_buffers;
  (void)stream;
  return fail(kErrorNvrtcUnavailable,
              "uniform_1d: built without libnvrtc, execute_uniform_1d_cuda is unavailable");
#else
  auto& table = registry();
  auto it = table.find(handle);
  if (it == table.end()) {
    return fail(kErrorInvalidHandle, "Invalid uniform1d handle");
  }
  CompiledPlan& plan = it->second;
  if (first_batch_size < 0) {
    return fail(kErrorInvalidArgument, "first_batch_size must be non-negative");
  }
  if (static_cast<int>(buffers.size()) < plan.num_all_buffers) {
    return fail(kErrorInvalidArgument, "buffers size mismatch");
  }
  if (zero_output_buffers) {
    for (int b = plan.num_inputs; b < plan.num_inputs + plan.num_outputs; ++b) {
      if (cuMemsetD8Async(reinterpret_cast<CUdeviceptr>(buffers[b]), 0,
                          buffer_bytes[b], reinterpret_cast<CUstream>(stream)) != CUDA_SUCCESS) {
        return fail(kErrorCudaDriverFailed, "cuMemsetD8Async failed");
      }
    }
  }
  std::vector<void*> parameters(buffers.begin(), buffers.begin() + plan.num_all_buffers);
  unsigned gx = static_cast<unsigned>((plan.max_width + 127) / 128);
  unsigned gy = static_cast<unsigned>(plan.total_batch);
  CUresult status = cuLaunchKernel(plan.function, gx, gy, 1, 128, 1, 1, 0,
                                   reinterpret_cast<CUstream>(stream), parameters.data(),
                                   nullptr);
  if (status != CUDA_SUCCESS) {
    return fail(kErrorCudaDriverFailed, "cuLaunchKernel failed");
  }
  return kOk;
#endif
}

extern int run_uniform_1d_cuda(KC_UNIFORM_1D_CPU_ARGUMENTS,
                               bool ignore_first_batch_size_in_cache_key,
                               void* stream) {
  error_slot().clear();
  (void)ignore_first_batch_size_in_cache_key;  // no cross-call cache in this scaffold
  ProblemView p = make_view(name, math_dtype, operand_extent, num_inputs, num_outputs,
                            num_index, buffer_dim, buffer_num_segments, batch_dim,
                            index_configuration, index_extent, dtypes, operations,
                            num_paths, path_indices_start, path_coefficients_start,
                            path_indices, path_coefficients, batch_sizes);
  int64_t handle = compile_uniform_1d_cuda(
      name, math_dtype, operand_extent, num_inputs, num_outputs, num_index, buffer_dim,
      buffer_num_segments, batch_dim, index_configuration, index_extent, dtypes,
      operations, num_paths, path_indices_start, path_coefficients_start, path_indices,
      path_coefficients, batch_sizes);
  if (handle < 0) return static_cast<int>(-handle);
  int first_batch_size = (*p.batch_sizes).empty() ? 0 : (*p.batch_sizes)[0];
  return execute_uniform_1d_cuda(handle, first_batch_size, buffers, buffer_bytes,
                                 zero_output_buffers, stream);
}

// --------------------------------------------------------------------------- //
// optional self test (g++ -DKC_U1D_REFERENCE_SELFTEST ...) -- no GPU required
// --------------------------------------------------------------------------- //


#ifdef KC_U1D_EMIT_MAIN

int emit_main() {
  // same problem as the first self-test case, only to exercise emit_source()
  std::vector<Dimension> dims{Dimension::kOneDimensional, Dimension::kOneDimensional,
                              Dimension::kOneDimensional};
  std::vector<int> buffer_num_segments{3, 2, 3};
  std::vector<std::vector<BatchDimension>> batch_dim{
      {BatchDimension::kBatched}, {BatchDimension::kBatched}, {BatchDimension::kBatched}};
  std::vector<std::vector<int>> index_configuration{{-1}, {-1}, {-1}};
  std::vector<int> index_extent{};
  std::vector<Datatype> dtypes{Datatype::kFloat32, Datatype::kFloat32, Datatype::kFloat32};
  std::vector<std::vector<int>> operations{{0, 1, 2}};
  std::vector<int> num_paths{2};
  std::vector<int> path_indices_start{0};
  std::vector<int> path_coefficients_start{0};
  std::vector<int> path_indices{0, 0, 0, 2, 1, 2};
  std::vector<double> path_coefficients{1.0, -0.5};
  std::vector<int> batch_sizes{4};

  ProblemView p;
  p.math_dtype = Datatype::kFloat32;
  p.operand_extent = 3;
  p.num_inputs = 2;
  p.num_outputs = 1;
  p.num_index = 0;
  p.buffer_dim = &dims;
  p.buffer_num_segments = &buffer_num_segments;
  p.batch_dim = &batch_dim;
  p.index_configuration = &index_configuration;
  p.index_extent = &index_extent;
  p.dtypes = &dtypes;
  p.operations = &operations;
  p.num_paths = &num_paths;
  p.path_indices_start = &path_indices_start;
  p.path_coefficients_start = &path_coefficients_start;
  p.path_indices = &path_indices;
  p.path_coefficients = &path_coefficients;
  p.batch_sizes = &batch_sizes;

  std::string source = emit_source(p);
  std::fwrite(source.data(), 1, source.size(), stdout);
  return 0;
}

}  // namespace kernelcatcher::equivariance::uniform_1d

int main() { return kernelcatcher::equivariance::uniform_1d::emit_main(); }

namespace kernelcatcher::equivariance::uniform_1d {
#endif  // KC_U1D_EMIT_MAIN

#ifdef KC_U1D_REFERENCE_SELFTEST

namespace {

double selftest_value(int i) {
  // exactly representable in every dtype used below (multiples of 1/8)
  return static_cast<double>(((i * 37) % 11) - 5) / 8.0;
}

int run_one(std::string const& label,
            std::vector<int> const& buffer_dim,
            std::vector<int> const& buffer_num_segments,
            std::vector<std::vector<BatchDimension>> const& batch_dim,
            std::vector<std::vector<int>> const& index_configuration,
            std::vector<int> const& index_extent,
            std::vector<Datatype> const& dtypes,
            std::vector<std::vector<int>> const& operations,
            std::vector<int> const& num_paths,
            std::vector<int> const& path_indices_start,
            std::vector<int> const& path_coefficients_start,
            std::vector<int> const& path_indices,
            std::vector<double> const& path_coefficients,
            int operand_extent,
            int num_inputs,
            int num_outputs,
            int num_index,
            std::vector<int> const& batch_sizes) {
  std::vector<Dimension> dims;
  for (int d : buffer_dim) dims.push_back(d == 0 ? Dimension::kScalar : Dimension::kOneDimensional);

  ProblemView p;
  p.math_dtype = Datatype::kFloat64;
  p.operand_extent = operand_extent;
  p.num_inputs = num_inputs;
  p.num_outputs = num_outputs;
  p.num_index = num_index;
  p.buffer_dim = &dims;
  p.buffer_num_segments = &buffer_num_segments;
  p.batch_dim = &batch_dim;
  p.index_configuration = &index_configuration;
  p.index_extent = &index_extent;
  p.dtypes = &dtypes;
  p.operations = &operations;
  p.num_paths = &num_paths;
  p.path_indices_start = &path_indices_start;
  p.path_coefficients_start = &path_coefficients_start;
  p.path_indices = &path_indices;
  p.path_coefficients = &path_coefficients;
  p.batch_sizes = &batch_sizes;

  int nb = num_inputs + num_outputs;
  std::vector<std::vector<uint8_t>> storage;
  std::vector<void*> buffers;
  std::vector<size_t> bytes;
  storage.reserve(static_cast<size_t>(p.num_all_buffers()));
  for (int b = 0; b < p.num_all_buffers(); ++b) {
    size_t count = static_cast<size_t>(buffer_num_elements(p, b));
    size_t dtype_size = static_cast<size_t>(size_of(dtypes[b]));
    storage.emplace_back(count * dtype_size + dtype_size, 0);
    buffers.push_back(storage.back().data());
    bytes.push_back(count * dtype_size);
  }
  // inputs
  for (int b = 0; b < num_inputs; ++b) {
    size_t count = static_cast<size_t>(buffer_num_elements(p, b));
    for (size_t i = 0; i < count; ++i) {
      store_element(dtypes[b], buffers[b], static_cast<int64_t>(i),
                    selftest_value(static_cast<int>(i) + 3 * b));
    }
  }
  // index buffers: a fixed permutation per index buffer
  for (int r = 0; r < num_index; ++r) {
    int gid = nb + r;
    int64_t extent = index_extent[r];
    for (int64_t i = 0; i < extent; ++i) {
      int64_t value = (i * 5 + 3) % extent;
      store_element(dtypes[gid], buffers[gid], i, static_cast<double>(value));
    }
  }
  // zero the outputs (zero_output_buffers == true)
  for (int b = num_inputs; b < nb; ++b) std::memset(buffers[b], 0, bytes[b]);

  int rc = run_cpu_dispatch(p, buffers, bytes, /*zero_output_buffers=*/false);
  std::printf("CASE %s rc=%d\n", label.c_str(), rc);
  for (int b = num_inputs; b < nb; ++b) {
    int64_t count = buffer_num_elements(p, b);
    std::printf("BUF %d", b);
    for (int64_t i = 0; i < count; ++i) {
      std::printf(" %.17g", load_element(dtypes[b], buffers[b], i));
    }
    std::printf("\n");
  }
  for (int r = 0; r < num_index; ++r) {
    int gid = nb + r;
    int64_t count = buffer_num_elements(p, gid);
    std::printf("IDX %d", r);
    for (int64_t i = 0; i < count; ++i) {
      std::printf(" %.0f", load_element(dtypes[gid], buffers[gid], i));
    }
    std::printf("\n");
  }
  return rc;
}

}  // namespace

int selftest_main() {
  int failures = 0;

  // (1) all batched, 2 inputs -> 1 output, 2 paths
  failures += run_one(
      "batched",
      /*buffer_dim=*/{1, 1, 1},
      /*buffer_num_segments=*/{3, 2, 3},
      /*batch_dim=*/{{BatchDimension::kBatched},
                     {BatchDimension::kBatched},
                     {BatchDimension::kBatched}},
      /*index_configuration=*/{{-1}, {-1}, {-1}},
      /*index_extent=*/{},
      /*dtypes=*/{Datatype::kFloat64, Datatype::kFloat64, Datatype::kFloat64},
      /*operations=*/{{0, 1, 2}},
      /*num_paths=*/{2},
      /*path_indices_start=*/{0},
      /*path_coefficients_start=*/{0},
      /*path_indices=*/{0, 0, 0, 2, 1, 2},
      /*path_coefficients=*/{1.0, -0.5},
      /*operand_extent=*/3,
      /*num_inputs=*/2,
      /*num_outputs=*/1,
      /*num_index=*/0,
      /*batch_sizes=*/{4});

  // (2) indexed operand
  failures += run_one(
      "indexed",
      /*buffer_dim=*/{1, 1, 1},
      /*buffer_num_segments=*/{2, 2, 2},
      /*batch_dim=*/{{BatchDimension::kBatched},
                     {BatchDimension::kIndexed},
                     {BatchDimension::kBatched}},
      /*index_configuration=*/{{-1}, {0}, {-1}},
      /*index_extent=*/{6},
      /*dtypes=*/{Datatype::kFloat64, Datatype::kFloat64, Datatype::kFloat64,
                  Datatype::kInt32},
      /*operations=*/{{0, 1, 2}},
      /*num_paths=*/{2},
      /*path_indices_start=*/{0},
      /*path_coefficients_start=*/{0},
      /*path_indices=*/{0, 0, 0, 1, 1, 1},
      /*path_coefficients=*/{0.25, 2.0},
      /*operand_extent=*/2,
      /*num_inputs=*/2,
      /*num_outputs=*/1,
      /*num_index=*/1,
      /*batch_sizes=*/{6});

  // (3) scalar output contracted over 1-D operands, two batch axes
  failures += run_one(
      "scalar_out_2axes",
      /*buffer_dim=*/{1, 1, 0},
      /*buffer_num_segments=*/{2, 2, 1},
      /*batch_dim=*/{{BatchDimension::kBatched, BatchDimension::kShared},
                     {BatchDimension::kShared, BatchDimension::kBatched},
                     {BatchDimension::kBatched, BatchDimension::kBatched}},
      /*index_configuration=*/{{-1, -1}, {-1, -1}, {-1, -1}},
      /*index_extent=*/{},
      /*dtypes=*/{Datatype::kFloat64, Datatype::kFloat64, Datatype::kFloat64},
      /*operations=*/{{0, 1, 2}},
      /*num_paths=*/{2},
      /*path_indices_start=*/{0},
      /*path_coefficients_start=*/{0},
      /*path_indices=*/{0, 0, 0, 1, 1, 0},
      /*path_coefficients=*/{1.5, -0.25},
      /*operand_extent=*/4,
      /*num_inputs=*/2,
      /*num_outputs=*/1,
      /*num_index=*/0,
      /*batch_sizes=*/{2, 3});

  return failures == 0 ? 0 : 1;
}

#endif  // KC_U1D_REFERENCE_SELFTEST

}  // namespace kernelcatcher::equivariance::uniform_1d

#ifdef KC_U1D_REFERENCE_SELFTEST
int main() { return kernelcatcher::equivariance::uniform_1d::selftest_main(); }
#endif

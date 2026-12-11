// SPDX-License-Identifier: Apache-2.0
// PyTorch C++ extension (_ext) for PPU-ZW810E cuEquivariance 0.14.0.
// Binds cuequivariance_ops_torch._ext.cuequivariance_ops_torch_ext directly
// to our natively PPU-compiled libcue_ops.so.

#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <chrono>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include "common/common.hpp"
#include "equivariance/fused_tensor_product.cuh"
#include "equivariance/segmented_transpose.cuh"
#include "equivariance/indexed_linear.hh"
#include "equivariance/uniform1d/api.hh"
#include "gpu_timing_kernels.hh"

namespace py = pybind11;

namespace kernelcatcher::equivariance::uniform_1d {
extern std::string const& uniform_1d_last_error();
}

namespace {

using kernelcatcher::tensor_product::ConnectionModeT;
using kernelcatcher::tensor_product::tp_data_sizes;
using kernelcatcher::tensor_product::tp_info;
using kernelcatcher::utils::Datatype;

template <typename MathT>
struct PyTpInfo {
  torch::Tensor csr;
  torch::Tensor offsets;
  torch::Tensor cg;
  tp_info<MathT> info{};

  PyTpInfo(torch::Tensor csr_in, torch::Tensor offsets_in, torch::Tensor cg_in)
      : csr(csr_in.contiguous()), offsets(offsets_in.contiguous()), cg(cg_in.contiguous()) {
    TORCH_CHECK(csr.scalar_type() == torch::kInt32, "path_csr_offsets must be int32");
    TORCH_CHECK(offsets.scalar_type() == torch::kInt32, "path_offsets must be int32");
    info.path_csr_offsets = csr.data_ptr<int32_t>();
    info.path_offsets_and_dims = offsets.data_ptr<int32_t>();
    info.path_cg_values = reinterpret_cast<const MathT*>(cg.data_ptr());
    info.num_target_segments = static_cast<int32_t>(csr.numel() > 0 ? csr.numel() - 1 : 0);
    info.num_paths = static_cast<int32_t>(cg.numel());
  }
};

inline bool tensor_nonempty(const std::optional<torch::Tensor>& t) {
  return t.has_value() && t->defined() && t->numel() > 0;
}

template <typename T>
inline T* opt_mut_ptr(const std::optional<torch::Tensor>& t) {
  return tensor_nonempty(t) ? reinterpret_cast<T*>(t->data_ptr()) : nullptr;
}

template <typename T>
inline const T* opt_const_ptr(const std::optional<torch::Tensor>& t) {
  return tensor_nonempty(t) ? reinterpret_cast<const T*>(t->data_ptr()) : nullptr;
}

inline tp_data_sizes make_sizes(int64_t batch_size, int64_t stride_o,
                                const torch::Tensor& in0, const torch::Tensor& in1,
                                const std::optional<torch::Tensor>& in2) {
  tp_data_sizes s{};
  s.batch_size = static_cast<int>(batch_size);
  s.stride_a = in0.dim() >= 2 ? static_cast<int>(in0.size(1)) : static_cast<int>(in0.numel());
  s.stride_b = in1.dim() >= 2 ? static_cast<int>(in1.size(1)) : static_cast<int>(in1.numel());
  s.stride_o = static_cast<int>(stride_o);
  s.shared_a = (in0.size(0) == 1 && batch_size > 1);
  s.shared_b = (in1.size(0) == 1 && batch_size > 1);
  if (tensor_nonempty(in2)) {
    s.stride_w = in2->dim() >= 2 ? static_cast<int>(in2->size(1)) : static_cast<int>(in2->numel());
    s.shared_w = (in2->size(0) == 1 && batch_size > 1);
  } else {
    s.stride_w = 0;
    s.shared_w = true;
  }
  return s;
}

template <typename DataT, typename MathT>
void bind_ftp_combo(py::module_& m, const std::string& dt_tag, const std::string& math_tag) {
  const std::string suffix = "_" + dt_tag + "_" + dt_tag + "_" + dt_tag + "_" + dt_tag + "_" + math_tag;

  m.def(
      ("fused_tensor_product_fwd" + suffix).c_str(),
      [](torch::Tensor out, torch::Tensor in0, torch::Tensor in1,
         std::optional<torch::Tensor> in2, ConnectionModeT mode,
         const PyTpInfo<MathT>& info_fwd, uint64_t stream_id) {
        auto sizes = make_sizes(out.size(0), out.size(1), in0, in1, in2);
        kernelcatcher::tensor_product::fused_tensor_product_fwd<DataT, DataT, DataT, DataT, MathT>(
            reinterpret_cast<DataT*>(out.data_ptr()),
            reinterpret_cast<const DataT*>(in0.data_ptr()),
            reinterpret_cast<const DataT*>(in1.data_ptr()),
            opt_const_ptr<DataT>(in2),
            mode,
            info_fwd.info,
            sizes,
            reinterpret_cast<cudaStream_t>(stream_id));
      },
      py::arg("out"), py::arg("in0"), py::arg("in1"), py::arg("in2"),
      py::arg("mode"), py::arg("info_fwd"), py::arg("stream_id") = 0);

  m.def(
      ("fused_tensor_product_bwd" + suffix).c_str(),
      [](std::optional<torch::Tensor> grad_in0,
         std::optional<torch::Tensor> grad_in1,
         std::optional<torch::Tensor> grad_in2,
         torch::Tensor grad_out,
         torch::Tensor in0,
         torch::Tensor in1,
         std::optional<torch::Tensor> in2,
         ConnectionModeT mode,
         const PyTpInfo<MathT>& info_a,
         const PyTpInfo<MathT>& info_b,
         const PyTpInfo<MathT>& info_w,
         uint64_t stream_id) {
        auto sizes = make_sizes(grad_out.size(0), grad_out.size(1), in0, in1, in2);
        kernelcatcher::tensor_product::fused_tensor_product_bwd<DataT, DataT, DataT, DataT, MathT>(
            opt_mut_ptr<DataT>(grad_in0),
            opt_mut_ptr<DataT>(grad_in1),
            opt_mut_ptr<DataT>(grad_in2),
            reinterpret_cast<const DataT*>(grad_out.data_ptr()),
            reinterpret_cast<const DataT*>(in0.data_ptr()),
            reinterpret_cast<const DataT*>(in1.data_ptr()),
            opt_const_ptr<DataT>(in2),
            mode,
            info_a.info,
            info_b.info,
            info_w.info,
            sizes,
            reinterpret_cast<cudaStream_t>(stream_id));
      },
      py::arg("grad_in0"), py::arg("grad_in1"), py::arg("grad_in2"),
      py::arg("grad_out"), py::arg("in0"), py::arg("in1"), py::arg("in2"),
      py::arg("mode"), py::arg("info_a"), py::arg("info_b"), py::arg("info_w"),
      py::arg("stream_id") = 0);

  m.def(
      ("fused_tensor_product_bwd_bwd" + suffix).c_str(),
      [](std::optional<torch::Tensor> grad_in0,
         std::optional<torch::Tensor> grad_in1,
         std::optional<torch::Tensor> grad_in2,
         torch::Tensor grad_grad_out,
         std::optional<torch::Tensor> grad_grad_in0,
         std::optional<torch::Tensor> grad_grad_in1,
         std::optional<torch::Tensor> grad_grad_in2,
         torch::Tensor grad_out,
         torch::Tensor in0,
         torch::Tensor in1,
         std::optional<torch::Tensor> in2,
         ConnectionModeT mode,
         const PyTpInfo<MathT>& info_fwd,
         const PyTpInfo<MathT>& info_a,
         const PyTpInfo<MathT>& info_b,
         const PyTpInfo<MathT>& info_w,
         uint64_t stream_id) {
        auto sizes = make_sizes(grad_out.size(0), grad_out.size(1), in0, in1, in2);
        kernelcatcher::tensor_product::fused_tensor_product_bwd_bwd<DataT, DataT, DataT, DataT, MathT>(
            opt_mut_ptr<DataT>(grad_in0),
            opt_mut_ptr<DataT>(grad_in1),
            opt_mut_ptr<DataT>(grad_in2),
            reinterpret_cast<DataT*>(grad_grad_out.data_ptr()),
            opt_const_ptr<DataT>(grad_grad_in0),
            opt_const_ptr<DataT>(grad_grad_in1),
            opt_const_ptr<DataT>(grad_grad_in2),
            reinterpret_cast<const DataT*>(grad_out.data_ptr()),
            reinterpret_cast<const DataT*>(in0.data_ptr()),
            reinterpret_cast<const DataT*>(in1.data_ptr()),
            opt_const_ptr<DataT>(in2),
            mode,
            info_fwd.info,
            info_a.info,
            info_b.info,
            info_w.info,
            sizes,
            reinterpret_cast<cudaStream_t>(stream_id));
      },
      py::arg("grad_in0"), py::arg("grad_in1"), py::arg("grad_in2"),
      py::arg("grad_grad_out"),
      py::arg("grad_grad_in0"), py::arg("grad_grad_in1"), py::arg("grad_grad_in2"),
      py::arg("grad_out"), py::arg("in0"), py::arg("in1"), py::arg("in2"),
      py::arg("mode"), py::arg("info_fwd"), py::arg("info_a"), py::arg("info_b"), py::arg("info_w"),
      py::arg("stream_id") = 0);
}

inline Datatype torch_dtype_to_kc(torch::ScalarType st) {
  switch (st) {
    case torch::kFloat32: return Datatype::kFloat32;
    case torch::kFloat64: return Datatype::kFloat64;
    case torch::kFloat16: return Datatype::kFloat16;
    case torch::kBFloat16: return Datatype::kBFloat16;
    case torch::kInt32: return Datatype::kInt32;
    case torch::kInt64: return Datatype::kInt64;
    default: throw std::invalid_argument("Unsupported torch dtype for cuequivariance_ops");
  }
}

void segmented_transpose_impl(torch::Tensor dst, torch::Tensor src,
                              torch::Tensor segment_info,
                              bool input_contiguous_as_info,
                              uint64_t stream_id) {
  TORCH_CHECK(src.is_cuda() && dst.is_cuda(), "segmented_transpose expects CUDA/PPU tensors");
  auto seg_i32 = (segment_info.scalar_type() == torch::kInt32 ? segment_info : segment_info.to(torch::kInt32)).contiguous();
  const int64_t stride = src.dim() >= 1 ? src.size(-1) : 0;
  const int64_t batch_size = stride > 0 ? (src.numel() / stride) : 0;
  const int32_t num_segments = static_cast<int32_t>(seg_i32.numel() / 4);
  auto stream = reinterpret_cast<cudaStream_t>(stream_id);

  switch (src.scalar_type()) {
    case torch::kFloat32:
      kernelcatcher::tensor_product::segmented_transpose<float>(
          reinterpret_cast<float*>(dst.data_ptr()),
          reinterpret_cast<const float*>(src.data_ptr()),
          seg_i32.data_ptr<int32_t>(), num_segments, batch_size, stride,
          input_contiguous_as_info, stream);
      break;
    case torch::kFloat64:
      kernelcatcher::tensor_product::segmented_transpose<double>(
          reinterpret_cast<double*>(dst.data_ptr()),
          reinterpret_cast<const double*>(src.data_ptr()),
          seg_i32.data_ptr<int32_t>(), num_segments, batch_size, stride,
          input_contiguous_as_info, stream);
      break;
    case torch::kFloat16:
      kernelcatcher::tensor_product::segmented_transpose<__half>(
          reinterpret_cast<__half*>(dst.data_ptr()),
          reinterpret_cast<const __half*>(src.data_ptr()),
          seg_i32.data_ptr<int32_t>(), num_segments, batch_size, stride,
          input_contiguous_as_info, stream);
      break;
    case torch::kBFloat16:
      kernelcatcher::tensor_product::segmented_transpose<__nv_bfloat16>(
          reinterpret_cast<__nv_bfloat16*>(dst.data_ptr()),
          reinterpret_cast<const __nv_bfloat16*>(src.data_ptr()),
          seg_i32.data_ptr<int32_t>(), num_segments, batch_size, stride,
          input_contiguous_as_info, stream);
      break;
    default:
      throw std::invalid_argument("Unsupported dtype for segmented_transpose");
  }
}

void indexed_linear_B_impl(torch::Tensor out, torch::Tensor A, torch::Tensor B,
                           torch::Tensor counts, torch::Tensor workspace,
                           bool transpose_B, int Z, int C, int u, int v,
                           double coefficient, uint64_t stream_id) {
  auto counts_i32 = (counts.scalar_type() == torch::kInt32 ? counts : counts.to(torch::kInt32)).contiguous();
  int rc = kernelcatcher::equivariance::indexed_linear::run_indexed_linear_B(
      transpose_B,
      A.data_ptr(), B.data_ptr(), counts_i32.data_ptr<int32_t>(), out.data_ptr(),
      torch_dtype_to_kc(A.scalar_type()),
      torch_dtype_to_kc(B.scalar_type()),
      torch_dtype_to_kc(out.scalar_type()),
      Z, C, u, v, coefficient, /*compute_type=*/1,
      workspace.data_ptr(), workspace.nbytes(),
      reinterpret_cast<void*>(stream_id));
  if (rc != 0) {
    throw std::runtime_error("indexed_linear_B failed with rc=" + std::to_string(rc));
  }
}

void indexed_linear_C_impl(torch::Tensor out, torch::Tensor A, torch::Tensor B,
                           torch::Tensor counts, torch::Tensor workspace,
                           int Z, int C, int u, int v,
                           double coefficient, uint64_t stream_id) {
  auto counts_i32 = (counts.scalar_type() == torch::kInt32 ? counts : counts.to(torch::kInt32)).contiguous();
  int rc = kernelcatcher::equivariance::indexed_linear::run_indexed_linear_C(
      A.data_ptr(), B.data_ptr(), counts_i32.data_ptr<int32_t>(), out.data_ptr(),
      torch_dtype_to_kc(A.scalar_type()),
      torch_dtype_to_kc(B.scalar_type()),
      torch_dtype_to_kc(out.scalar_type()),
      Z, C, u, v, coefficient, /*compute_type=*/1,
      workspace.data_ptr(), workspace.nbytes(),
      reinterpret_cast<void*>(stream_id));
  if (rc != 0) {
    throw std::runtime_error("indexed_linear_C failed with rc=" + std::to_string(rc));
  }
}

}  // namespace

PYBIND11_MODULE(cuequivariance_ops_torch_ext, m) {
  m.doc() = "PPU-ZW810E native PyTorch extension for cuEquivariance 0.14.0";

  // Hardware capability predicates (PPU-ZW810E is sm_80/ppu_10; no sm100/107/120 cubins)
  m.def("has_sm100f_support", []() { return false; });
  m.def("has_sm107f_support", []() { return false; });
  m.def("has_sm107_support", []() { return false; });
  m.def("has_sm107a_support", []() { return false; });
  m.def("has_sm120f_support", []() { return false; });
  m.def("sm107a_profiles", []() { return std::vector<std::pair<int, float>>{}; });
  m.def("knobs", []() { return std::string(""); });

  // ConnectionMode enum (Python front-end accesses both "1VW"/"1V1V" and "UVW"...)
  py::enum_<ConnectionModeT>(m, "ConnectionMode")
      .value("UVW", ConnectionModeT::kUVW)
      .value("1VW", ConnectionModeT::k1VW)
      .value("U1W", ConnectionModeT::kU1W)
      .value("UVU", ConnectionModeT::kUVU)
      .value("UVV", ConnectionModeT::kUVV)
      .value("UUW", ConnectionModeT::kUUW)
      .value("UUU", ConnectionModeT::kUUU)
      .value("UVUV", ConnectionModeT::kUVUV)
      .value("1V1V", ConnectionModeT::k1V1V)
      .value("U1U1", ConnectionModeT::kU1U1)
      .value("UUVV", ConnectionModeT::kUUVV)
      .value("kUVW", ConnectionModeT::kUVW)
      .value("k1VW", ConnectionModeT::k1VW)
      .value("kU1W", ConnectionModeT::kU1W)
      .value("kUVU", ConnectionModeT::kUVU)
      .value("kUVV", ConnectionModeT::kUVV)
      .value("kUUW", ConnectionModeT::kUUW)
      .value("kUUU", ConnectionModeT::kUUU)
      .value("kUVUV", ConnectionModeT::kUVUV)
      .value("k1V1V", ConnectionModeT::k1V1V)
      .value("kU1U1", ConnectionModeT::kU1U1)
      .value("kUUVV", ConnectionModeT::kUUVV);

  py::class_<PyTpInfo<float>>(m, "tp_info_fp32");
  py::class_<PyTpInfo<double>>(m, "tp_info_fp64");

  m.def("make_tensor_product_info",
        [](torch::Tensor csr, torch::Tensor offsets, torch::Tensor cg) -> py::object {
          if (cg.scalar_type() == torch::kFloat32) {
            return py::cast(PyTpInfo<float>(csr, offsets, cg));
          } else if (cg.scalar_type() == torch::kFloat64) {
            return py::cast(PyTpInfo<double>(csr, offsets, cg));
          }
          throw std::invalid_argument("path_cg_values must be float32 or float64");
        });

  bind_ftp_combo<float, float>(m, "fp32", "fp32");
  bind_ftp_combo<float, double>(m, "fp32", "fp64");
  bind_ftp_combo<double, double>(m, "fp64", "fp64");
  bind_ftp_combo<__half, float>(m, "fp16", "fp32");
  bind_ftp_combo<__nv_bfloat16, float>(m, "bf16", "fp32");

  // segmented_transpose
  m.def("segmented_transpose", &segmented_transpose_impl,
        py::arg("dst"), py::arg("src"), py::arg("segment_info"),
        py::arg("input_contiguous_as_info"), py::arg("stream_id") = 0);

  // indexed_linear
  m.def("indexed_linear_workspace_size",
        [](int C) {
          return kernelcatcher::equivariance::indexed_linear::get_indexed_linear_workspace_size(
              C, nullptr);
        });
  m.def("indexed_linear_B", &indexed_linear_B_impl);
  m.def("indexed_linear_C", &indexed_linear_C_impl);

  // uniform_1d submodule
  auto u1d = m.def_submodule("uniform_1d", "uniform_1d JIT/CPU execution");
  using kernelcatcher::equivariance::uniform_1d::Dimension;
  using kernelcatcher::utils::BatchDimension;

  py::enum_<Datatype>(u1d, "Datatype")
      .value("kFloat32", Datatype::kFloat32)
      .value("kFloat64", Datatype::kFloat64)
      .value("kFloat16", Datatype::kFloat16)
      .value("kBFloat16", Datatype::kBFloat16)
      .value("kInt32", Datatype::kInt32)
      .value("kInt64", Datatype::kInt64);

  py::enum_<Dimension>(u1d, "Dimension")
      .value("kScalar", Dimension::kScalar)
      .value("kOneDimensional", Dimension::kOneDimensional);

  py::enum_<BatchDimension>(u1d, "BatchDimension")
      .value("kBatched", BatchDimension::kBatched)
      .value("kShared", BatchDimension::kShared)
      .value("kIndexed", BatchDimension::kIndexed);

  u1d.def(
      "run",
      [](std::string const& name,
         Datatype math_dtype,
         int operand_extent,
         int num_inputs,
         int num_outputs,
         int num_index,
         std::vector<Dimension> const& buffer_dim,
         std::vector<int> const& buffer_num_segments,
         std::vector<BatchDimension> const& batch_dim_1d,
         std::vector<int> const& index_config_1d,
         std::vector<int> const& index_extent,
         std::vector<Datatype> const& dtypes,
         std::vector<std::vector<int>> const& operations,
         std::vector<int> const& num_paths,
         std::vector<int> const& path_indices_start,
         std::vector<int> const& path_coefficients_start,
         std::vector<int> const& path_indices,
         std::vector<double> const& path_coefficients,
         int batch_size,
         std::vector<torch::Tensor> const& tensors,
         uint64_t stream_id) {
        std::vector<std::vector<BatchDimension>> batch_dim_2d;
        batch_dim_2d.reserve(batch_dim_1d.size());
        for (auto bd : batch_dim_1d) batch_dim_2d.push_back({bd});

        std::vector<std::vector<int>> idx_cfg_2d;
        idx_cfg_2d.reserve(index_config_1d.size());
        for (int ic : index_config_1d) idx_cfg_2d.push_back({ic});

        std::vector<int> batch_sizes{batch_size};
        std::vector<void*> buffers;
        std::vector<size_t> buffer_bytes;
        buffers.reserve(tensors.size());
        buffer_bytes.reserve(tensors.size());
        bool is_cuda = false;
        for (const auto& t : tensors) {
          if (t.is_cuda()) is_cuda = true;
          buffers.push_back(t.data_ptr());
          buffer_bytes.push_back(t.nbytes());
        }

        int rc = 0;
        if (is_cuda) {
          rc = kernelcatcher::equivariance::uniform_1d::run_uniform_1d_cuda(
              name, math_dtype, operand_extent, num_inputs, num_outputs, num_index,
              buffer_dim, buffer_num_segments, batch_dim_2d, idx_cfg_2d, index_extent,
              dtypes, operations, num_paths, path_indices_start, path_coefficients_start,
              path_indices, path_coefficients, batch_sizes,
              buffers, buffer_bytes, /*zero_output_buffers=*/false,
              /*ignore_first_batch_size_in_cache_key=*/true,
              reinterpret_cast<void*>(stream_id));
        } else {
          rc = kernelcatcher::equivariance::uniform_1d::run_uniform_1d_cpu(
              name, math_dtype, operand_extent, num_inputs, num_outputs, num_index,
              buffer_dim, buffer_num_segments, batch_dim_2d, idx_cfg_2d, index_extent,
              dtypes, operations, num_paths, path_indices_start, path_coefficients_start,
              path_indices, path_coefficients, batch_sizes,
              buffers, buffer_bytes, /*zero_output_buffers=*/true);
        }
        if (rc != 0) {
          throw std::runtime_error(
              "uniform_1d failed (rc=" + std::to_string(rc) + "): " +
              kernelcatcher::equivariance::uniform_1d::uniform_1d_last_error());
        }
      });

  // sleep submodule
  auto sleep_mod = m.def_submodule("sleep", "GPU/CPU sleep helpers");
  sleep_mod.def("run_gpu",
                [](torch::Tensor seconds, torch::Tensor elapsed_ticks,
                   torch::Tensor /*input_tensor*/, uint64_t stream_id) {
                  float sec = seconds.item<float>();
                  float elapsed = 0.0f;
                  int rc = kernelcatcher::gpu_utilities::run_sleep(
                      &sec, &elapsed, reinterpret_cast<void*>(stream_id));
                  if (rc != 0) {
                    throw std::runtime_error("sleep.run_gpu failed rc=" + std::to_string(rc));
                  }
                  elapsed_ticks.fill_(elapsed);
                });
  sleep_mod.def("run_cpu",
                [](torch::Tensor seconds, torch::Tensor elapsed_ticks,
                   torch::Tensor /*input_tensor*/) {
                  float sec = seconds.item<float>();
                  auto t0 = std::chrono::steady_clock::now();
                  if (sec > 0.0f) {
                    std::this_thread::sleep_for(std::chrono::duration<double>(sec));
                  }
                  auto t1 = std::chrono::steady_clock::now();
                  double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
                  elapsed_ticks.fill_(static_cast<float>(ns));
                });

  // Stubs for NVIDIA Blackwell/Hopper proprietary CUBIN launchers (not applicable on PPU-ZW810E)
  m.def_submodule("trimul_cutedsl", "Stub submodule (no SM90/SM100/SM107 cubins on PPU)");
  m.def("tri_mul_mxfp8_einsum_cutlass",
        [](py::args, py::kwargs) {
          throw std::runtime_error("MXFP8 CUTLASS requires Blackwell sm_100; unsupported on PPU-ZW810E");
        });
}

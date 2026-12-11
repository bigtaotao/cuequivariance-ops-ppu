/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: LicenseRef-NvidiaProprietary
 *
 * NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
 * property and proprietary rights in and to this material, related
 * documentation and any modifications thereto. Any use, reproduction,
 * disclosure or distribution of this material and related documentation
 * without an express license agreement from NVIDIA CORPORATION or
 * its affiliates is strictly prohibited.
 */

#pragma once

#include <cstdint>
#include <type_traits>
#include <utility>

// Opt-in bias path (-DCUEQ_SM107_BIAS_MIXED_FMA=1): score + bias * (1 / scale) in one mixed FMA,
// the scale folded into the exponent scale. Bit-identical for the power-of-two D64 scale except
// that score + 8 * bias overflows FP32 once |bias| > ~4.25e37 (BF16 bias reaches 3.39e38), so it
// is off by default.
#ifndef CUEQ_SM107_BIAS_MIXED_FMA
#define CUEQ_SM107_BIAS_MIXED_FMA 0
#endif

// Opt-in (-DCUEQ_SM107_ACCURATE_EXP_FMA=1): accurate mode forms each exponent argument as s * scale
// - max * scale in one packed FMA; it overflows once a row max exceeds ~2.4e38 (bias near the BF16
// maximum), so subtracting the max before scaling stays the default.
#ifndef CUEQ_SM107_ACCURATE_EXP_FMA
#define CUEQ_SM107_ACCURATE_EXP_FMA 0
#endif

namespace cudnn_fmha {

// Kernel tiers AUTO (Boolean mask classified in-kernel), FULL and PREFIX. BOOLEAN is the AUTO
// kernel's per-row work mode for a mask with holes and has no kernel of its own.
enum class sm107_mask_mode_t { AUTO, FULL, PREFIX, BOOLEAN };

// Query tiling of a kernel row: two 128-row query tiles per CTA in ping-pong (one CTA per SM), or
// one 128-row tile per CTA with two CTAs per SM.
enum class sm107_query_tiling_t { TWO_TILE_PINGPONG, ONE_TILE_DUAL_CTA };

// The selector override: the routing rule decides, or one row kind takes the whole compiled
// envelope (CUEQ_SM107_FORCE_QUERY_TILING 0 / 1 / 2, read by run_fmha_sm107.cu only).
enum class sm107_query_tiling_override_t {
  SELECT,
  FORCE_TWO_TILE_PINGPONG,
  FORCE_ONE_TILE_DUAL_CTA
};

// Where the triangle bias enters the forward logits.
typedef enum {
  BIAS_SOFTMAX_MIXED_FMA = 0,  // BF16 bias / scale + QK through mixed SIMD FMA
  BIAS_SOFTMAX_MIXED_ADD = 1   // scaled QK + BF16 bias through mixed SIMD add
} bias_path_t;

enum class exp_argument_t { CENTER_THEN_SCALE, SINGLE_FMA };
// Row maxima of Boolean-mask tiles: after the whole mask, or chunked with the reduction
// frontier advanced every 24 scores.
enum class mask_max_schedule_t { AFTER_MASK, CHUNK24_FRONTIER };

// Rows of one query tile; a CTA holds one or two.
constexpr uint32_t sm107_query_tile_rows = 128;

constexpr uint32_t sm107_query_rows_per_cta(sm107_query_tiling_t tiling)
{
  return tiling == sm107_query_tiling_t::ONE_TILE_DUAL_CTA ? sm107_query_tile_rows
                                                           : 2 * sm107_query_tile_rows;
}

constexpr uint32_t sm107_cta_threads(sm107_query_tiling_t tiling)
{
  return tiling == sm107_query_tiling_t::ONE_TILE_DUAL_CTA ? 256 : 512;
}

// The compiled head dimensions, in catalog order: the one owner of the set. Every registry keyed
// by head dimension (profile existence, the scale and shape admission below, the profile
// enumeration and the footprint and launch dispatch of run_fmha_sm107.cu) walks it through the
// two visitors.
constexpr uint32_t sm107_fwd_head_dims[]  = {16, 32, 64, 128};
constexpr size_t sm107_fwd_head_dim_count = sizeof(sm107_fwd_head_dims) / sizeof(uint32_t);

// visit(std::integral_constant<uint32_t, HeadDim>{}) for every compiled head dimension.
template <typename Visit, size_t... Index>
constexpr void sm107_fwd_for_each_head_dim(Visit&& visit, std::index_sequence<Index...>)
{
  (visit(std::integral_constant<uint32_t, sm107_fwd_head_dims[Index]>{}), ...);
}
template <typename Visit>
constexpr void sm107_fwd_for_each_head_dim(Visit&& visit)
{
  sm107_fwd_for_each_head_dim(visit, std::make_index_sequence<sm107_fwd_head_dim_count>{});
}

// Resolves a runtime head dimension to its compile-time value (visit as above); false when D has
// no profile.
template <typename Visit>
constexpr bool sm107_fwd_visit_head_dim(uint32_t D, Visit&& visit)
{
  bool found = false;
  sm107_fwd_for_each_head_dim([&](auto head_dim) {
    if (D == decltype(head_dim)::value) {
      visit(head_dim);
      found = true;
    }
  });
  return found;
}

constexpr bool sm107_fwd_profile_exists(uint32_t D)
{
  for (uint32_t head_dim : sm107_fwd_head_dims) {
    if (D == head_dim) { return true; }
  }
  return false;
}

// The family's opt-in arithmetic knobs, resolved once from the build-time defines into axes; the
// head-dimension profile states them where they apply.
struct sm107_fwd_knobs {
  static_assert(CUEQ_SM107_BIAS_MIXED_FMA == 0 || CUEQ_SM107_BIAS_MIXED_FMA == 1,
                "CUEQ_SM107_BIAS_MIXED_FMA takes 0 or 1");
  static_assert(CUEQ_SM107_ACCURATE_EXP_FMA == 0 || CUEQ_SM107_ACCURATE_EXP_FMA == 1,
                "CUEQ_SM107_ACCURATE_EXP_FMA takes 0 or 1");
  static constexpr bias_path_t bias_path =
    CUEQ_SM107_BIAS_MIXED_FMA ? BIAS_SOFTMAX_MIXED_FMA : BIAS_SOFTMAX_MIXED_ADD;
  static constexpr exp_argument_t exp_argument =
    CUEQ_SM107_ACCURATE_EXP_FMA ? exp_argument_t::SINGLE_FMA : exp_argument_t::CENTER_THEN_SCALE;
};

// One row per compiled head dimension, shared by both row kinds: the key tile, the canonical FP32
// scale the kernels are qualified for, the bias path, the exponent-argument form and the Boolean
// work's row-max schedule.
template <uint32_t HeadDim>
struct sm107_fwd_profile {
  static_assert(sm107_fwd_profile_exists(HeadDim), "no sm107a profile for this head dimension");
  static constexpr uint32_t head_dim = HeadDim;
  static constexpr uint32_t tile_n   = HeadDim == 128 ? 64 : 128;
  static constexpr float scale       = HeadDim == 16   ? 0.25f
                                       : HeadDim == 32 ? 0.1767766952966369f
                                       : HeadDim == 64 ? 0.125f
                                                       : 0.08838834764831845f;
  // The mixed FMA is qualified for the power-of-two D64 scale only.
  static constexpr bias_path_t bias_path =
    HeadDim == 64 ? sm107_fwd_knobs::bias_path : BIAS_SOFTMAX_MIXED_ADD;
  static constexpr exp_argument_t exp_argument = sm107_fwd_knobs::exp_argument;
  // Row-max schedule of a work mode: Boolean work on the 128-key tile reduces its row maxima every
  // 24 scores; other work, and Boolean work on the 64-key tile, after the whole mask.
  static constexpr mask_max_schedule_t mask_max_schedule(bool boolean_work)
  {
    return boolean_work && tile_n == 128 ? mask_max_schedule_t::CHUNK24_FRONTIER
                                         : mask_max_schedule_t::AFTER_MASK;
  }
};

struct sm107_fwd_config {
#if defined(CUDA_HAS_SM107A_SUPPORT) && CUDA_HAS_SM107A_SUPPORT
  static constexpr bool compiled = true;
#else
  static constexpr bool compiled = false;
#endif

  // The key tile the launcher selects: 64 above D64 or when one tile covers the keys, else 128.
  static constexpr uint32_t select_tile_n(uint32_t D, uint32_t key_length)
  {
    return (D > 64 || key_length <= 64) ? 64 : 128;
  }

  // 128-key profiles need S_kv > 64 (shorter lengths select the 64-key tile, which only D128
  // provides); the 64-key D128 profile takes any key length.
  template <uint32_t HeadDim>
  static constexpr bool profile_supported(uint32_t D,
                                          uint32_t selected_tile_n,
                                          uint32_t key_length,
                                          float bmm_scale)
  {
    using profile = sm107_fwd_profile<HeadDim>;
    return D == profile::head_dim && selected_tile_n == profile::tile_n &&
           bmm_scale == profile::scale && (profile::tile_n == 64 || key_length > 64);
  }

  // The canonical FP32 scale the head dimension's profile is qualified for (0 when none).
  static constexpr float qualified_scale(uint32_t D)
  {
    float scale = 0.0f;
    sm107_fwd_visit_head_dim(
      D, [&](auto head_dim) { scale = sm107_fwd_profile<decltype(head_dim)::value>::scale; });
    return scale;
  }
  static constexpr bool scale_qualified(uint32_t D, float bmm_scale)
  {
    return sm107_fwd_profile_exists(D) && bmm_scale == qualified_scale(D);
  }

  // Host admission of a key length (backend catalog): the launcher's multiple-of-8 check and
  // the profile the selected tile resolves to, taken at the canonical scale.
  static constexpr bool key_length_supported(uint32_t D, uint32_t key_length)
  {
    return key_length % 8 == 0 &&
           shape_supported(D, select_tile_n(D, key_length), key_length, qualified_scale(D));
  }

  static constexpr bool shape_supported(uint32_t D,
                                        uint32_t selected_tile_n,
                                        uint32_t key_length,
                                        float bmm_scale)
  {
    bool supported = false;
    sm107_fwd_visit_head_dim(D, [&](auto head_dim) {
      supported =
        profile_supported<decltype(head_dim)::value>(D, selected_tile_n, key_length, bmm_scale);
    });
    return key_length > 0 && supported;
  }

  static constexpr bool supported(uint32_t D,
                                  uint32_t selected_tile_n,
                                  uint32_t key_length,
                                  float bmm_scale,
                                  int major,
                                  int minor)
  {
    return compiled && major == 10 && minor == 7 &&
           shape_supported(D, selected_tile_n, key_length, bmm_scale);
  }

  // The one-tile row is compiled for every head dimension in both softmax modes, in the FULL,
  // PREFIX and AUTO tiers.
  static constexpr bool one_tile_row_compiled(uint32_t D, sm107_mask_mode_t mask_mode)
  {
    return sm107_fwd_profile_exists(D) &&
           (mask_mode == sm107_mask_mode_t::FULL || mask_mode == sm107_mask_mode_t::PREFIX ||
            mask_mode == sm107_mask_mode_t::AUTO);
  }

  // Routing rule (measured crossover, all four head dimensions, 128..1696 heads, both softmax
  // modes): the one-tile row takes the query lengths whose last 256-row ping-pong item would
  // carry a phantom second tile (an odd count of 128-row query tiles, at most
  // `one_tile_max_phantom_query_tiles`), every shape of at most `short_keys` keys (the ping-pong
  // row's shared K/V loads buy nothing there), every accurate D128 shape, and the small grids whose
  // ping-pong items fill fewer than `one_tile_small_work_waves` waves of SMs (the half-size
  // one-tile items halve the last wave's tail); the ping-pong row keeps the rest.
  static constexpr uint32_t pingpong_item_rows =
    sm107_query_rows_per_cta(sm107_query_tiling_t::TWO_TILE_PINGPONG);
  static constexpr uint32_t short_keys = 128;  // measured cutoff, any query length
  // A phantom tile is 1 / (tiles + 1) of the ping-pong row's work; the one-tile row wins up to this
  // tile count (measured: S_qo <= 1152 accurate; S_qo <= 896 fast, which ties or loses at 1152).
  static constexpr uint32_t one_tile_max_phantom_query_tiles(bool fast) { return fast ? 7 : 9; }
  // The fast D128 one-tile row trails the fast ping-pong row by 2-6% at S_qo = S_kv = 512 and 768
  // (CC 10.7, README reference numbers), so the head-dimension term applies to the accurate mode.
  static constexpr uint32_t one_tile_head_dim = 128;  // D128: one-tile at every accurate shape
  static constexpr uint32_t one_tile_small_work_waves = 4;  // ping-pong items / SM count

  // Ping-pong work items of a launch: one 256-row query pair per (b, i, h), one CTA each.
  static constexpr uint32_t pingpong_work_items(uint32_t B, uint32_t I, uint32_t H, uint32_t S_qo)
  {
    return B * I * H * ((S_qo + pingpong_item_rows - 1) / pingpong_item_rows);
  }

  // 128-row query tiles of one (b, i, h).
  static constexpr uint32_t query_tiles(uint32_t S_qo)
  {
    return (S_qo + sm107_query_tile_rows - 1) / sm107_query_tile_rows;
  }

  static constexpr sm107_query_tiling_t select_query_tiling(
    uint32_t D,
    uint32_t S_qo,
    uint32_t S_kv,
    bool fast,
    sm107_mask_mode_t mask_mode,
    uint32_t pingpong_items,
    uint32_t sm_count,
    sm107_query_tiling_override_t query_tiling_override)
  {
    const bool one_tile_row = one_tile_row_compiled(D, mask_mode);
    const bool phantom_tile =
      query_tiles(S_qo) % (pingpong_item_rows / sm107_query_tile_rows) != 0 &&
      query_tiles(S_qo) <= one_tile_max_phantom_query_tiles(fast);
    const bool short_keys_item = S_kv <= short_keys;
    const bool wide_head       = D == one_tile_head_dim && !fast;
    const bool small_work      = pingpong_items < one_tile_small_work_waves * sm_count;
    const bool one_tile =
      query_tiling_override == sm107_query_tiling_override_t::FORCE_ONE_TILE_DUAL_CTA ? one_tile_row
      : query_tiling_override == sm107_query_tiling_override_t::FORCE_TWO_TILE_PINGPONG
        ? false
        : one_tile_row && (phantom_tile || short_keys_item || wide_head || small_work);
    return one_tile ? sm107_query_tiling_t::ONE_TILE_DUAL_CTA
                    : sm107_query_tiling_t::TWO_TILE_PINGPONG;
  }
};

struct sm107_mask_config {
  static constexpr bool supported_head_dim(uint32_t D) { return sm107_fwd_profile_exists(D); }

  // Boolean work: the AUTO kernel and its per-row BOOLEAN work mode.
  static constexpr bool boolean_mask(sm107_mask_mode_t mode)
  {
    return mode == sm107_mask_mode_t::BOOLEAN || mode == sm107_mask_mode_t::AUTO;
  }

  static constexpr sm107_mask_mode_t normalize(bool has_boolean_mask,
                                               bool has_prefix_lengths,
                                               uint32_t key_length,
                                               uint32_t selected_tile_n)
  {
    return has_boolean_mask                                          ? sm107_mask_mode_t::AUTO
           : has_prefix_lengths || key_length % selected_tile_n != 0 ? sm107_mask_mode_t::PREFIX
                                                                     : sm107_mask_mode_t::FULL;
  }
};

}  // namespace cudnn_fmha

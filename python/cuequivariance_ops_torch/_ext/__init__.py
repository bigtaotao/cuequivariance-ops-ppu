# SPDX-License-Identifier: Apache-2.0
"""PPU-ZW810E native extension loader for cuequivariance_ops_torch."""
import cuequivariance_ops  # noqa: F401 - preload libcue_ops.so with RTLD_GLOBAL
from . import cuequivariance_ops_torch_ext as _cext
from .cuequivariance_ops_torch_ext import *  # noqa: F401,F403
from ._ppu_triangle_attention import (
    triangle_attention,
    triangle_attention_bwd,
    zero_invalid_triangle_attention_rows,
)

# Attach triangle attention kernels on both _ext and _ext.cuequivariance_ops_torch_ext
_cext.triangle_attention = triangle_attention
_cext.triangle_attention_bwd = triangle_attention_bwd
_cext.zero_invalid_triangle_attention_rows = zero_invalid_triangle_attention_rows

# SPDX-License-Identifier: Apache-2.0
"""Pure-PyTorch reference implementations of the cuequivariance 0.14.0 kernels.

The single module of interest is :mod:`torch_fallback.zw810e_ops`; it only
depends on ``torch`` and runs on any device/dtype torch itself supports.
Importing this package does *not* import ``cuequivariance`` or
``cuequivariance_ops_torch``.

See ``docs/PORTABLE-FALLBACK.md`` for coverage, performance and the
monkey-patching recipes that wire these functions into the wheel.
"""

from . import zw810e_ops
from .zw810e_ops import *  # noqa: F401,F403
from .zw810e_ops import __all__  # noqa: F401

__all__ = ["zw810e_ops", *zw810e_ops.__all__]

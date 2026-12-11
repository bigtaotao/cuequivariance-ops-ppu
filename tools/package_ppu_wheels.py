#!/usr/bin/env python3
"""Build PEP-427 wheels for PPU-ZW810E cuequivariance-ops-cu13 and cuequivariance-ops-torch-cu13.

Generates clean wheels with:
  - Accurate PEP-427 WHEEL, METADATA, top_level.txt, and SHA-256 RECORD
  - ZERO `nvidia-*` dependencies (prevents shadowing PPU SDK 2.2.1 libraries)
  - Preserved Unix permissions on shared libraries
"""
from __future__ import annotations

import base64
import hashlib
import os
import stat
import zipfile
from pathlib import Path

VERSION = "0.14.0+ppu2.2.1"
KIT_ROOT = Path(__file__).resolve().parent.parent
STAGE_DIR = KIT_ROOT / "build" / "stage"
DIST_DIR = KIT_ROOT / "dist"


def record_entry(arcname: str, data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    b64 = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"{arcname},sha256={b64},{len(data)}"


def write_zip_bytes(zf: zipfile.ZipFile, arcname: str, data: bytes, mode: int = 0o644) -> str:
    zi = zipfile.ZipInfo(arcname)
    zi.date_time = (2026, 12, 10, 0, 0, 0)
    zi.compress_type = zipfile.ZIP_DEFLATED
    zi.external_attr = (stat.S_IFREG | mode) << 16
    zf.writestr(zi, data)
    return record_entry(arcname, data)


def build_wheel(
    *,
    dist_name: str,
    pkg_name: str,
    stage_pkg_dir: Path,
    tag: str,
    metadata: str,
    out_dir: Path,
) -> Path:
    norm_dist = dist_name.replace("-", "_")
    dist_info = f"{norm_dist}-{VERSION}.dist-info"
    whl_path = out_dir / f"{norm_dist}-{VERSION}-{tag}.whl"
    out_dir.mkdir(parents=True, exist_ok=True)

    wheel_meta = (
        "Wheel-Version: 1.0\n"
        "Generator: zw810e-cueq-ppu-builder 1.0\n"
        "Root-Is-Purelib: false\n"
        f"Tag: {tag}\n"
    )
    top_level = f"{pkg_name}\n"

    records: list[str] = []
    pkg_root = stage_pkg_dir / pkg_name
    if not pkg_root.is_dir():
        raise FileNotFoundError(f"Missing staged package directory: {pkg_root}")

    with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(pkg_root.rglob("*")):
            if not file_path.is_file():
                continue
            rel = file_path.relative_to(stage_pkg_dir)
            if "__pycache__" in rel.parts or file_path.suffix in (".pyc", ".pyo"):
                continue
            arcname = rel.as_posix()
            data = file_path.read_bytes()
            is_exec = file_path.suffix == ".so" or ".so." in file_path.name or os.access(file_path, os.X_OK)
            mode = 0o755 if is_exec else 0o644
            records.append(write_zip_bytes(zf, arcname, data, mode=mode))

        records.append(write_zip_bytes(zf, f"{dist_info}/METADATA", metadata.encode("utf-8")))
        records.append(write_zip_bytes(zf, f"{dist_info}/WHEEL", wheel_meta.encode("utf-8")))
        records.append(write_zip_bytes(zf, f"{dist_info}/top_level.txt", top_level.encode("utf-8")))

        record_arcname = f"{dist_info}/RECORD"
        records.append(f"{record_arcname},,")
        write_zip_bytes(zf, record_arcname, ("\n".join(records) + "\n").encode("utf-8"))

    # Safety assertion: no nvidia-* dependency may ever sneak into METADATA
    for line in metadata.splitlines():
        if line.lower().startswith("requires-dist:") and "nvidia-" in line.lower():
            raise RuntimeError(f"Forbidden nvidia-* dependency in {whl_path.name}: {line}")

    return whl_path


def main() -> None:
    ops_metadata = f"""Metadata-Version: 2.2
Name: cuequivariance-ops-cu13
Version: {VERSION}
Summary: cuequivariance-ops (PPU-ZW810E / SDK 2.2.1 CUDA Wrapper 13.0 build)
Author: PPU-ZW810E Port Build (derived from cuEquivariance 0.14.0)
Requires-Python: >=3.10
Classifier: Intended Audience :: Developers
Classifier: Programming Language :: Python :: 3
Classifier: Operating System :: POSIX :: Linux
Description-Content-Type: text/markdown

# cuequivariance-ops-cu13 ({VERSION})

Native PPU-ZW810E (Alibaba T-Head PPU SDK 2.2.1, CUDA Wrapper 13.0, `sm_80`/`ppu_10`)
build of `cuequivariance-ops` (`libcue_ops.so` + Triton support utilities).

- Zero `nvidia-*` PyPI runtime dependencies (uses host/container PPU SDK 2.2.1 libraries directly).
- Native PPU CUDA kernels for `fused_tensor_product` (all 11 connection modes, fwd/bwd/bwd_bwd),
  `segmented_transpose`, `gpu_utilities` (`sleep`), `indexed_linear` (acBLAS `cublasGemmEx`),
  and `uniform_1d` (PPU `libnvrtc.so.13` CUBIN JIT).
"""

    torch_metadata = f"""Metadata-Version: 2.2
Name: cuequivariance-ops-torch-cu13
Version: {VERSION}
Summary: cuequivariance-ops-torch (PPU-ZW810E / SDK 2.2.1 / PyTorch 2.11 / Python 3.12 build)
Author: PPU-ZW810E Port Build (derived from cuEquivariance 0.14.0)
Requires-Python: >=3.12,<3.13
Requires-Dist: cuequivariance-ops-cu13=={VERSION}
Requires-Dist: torch>=2.11
Classifier: Intended Audience :: Developers
Classifier: Programming Language :: Python :: 3.12
Classifier: Operating System :: POSIX :: Linux
Description-Content-Type: text/markdown

# cuequivariance-ops-torch-cu13 ({VERSION})

PyTorch 2.11 / Python 3.12 extension wheel for PPU-ZW810E (SDK 2.2.1, CUDA Wrapper 13.0, Triton 3.7.1).

- Native pybind11 `_ext` binding directly to PPU `libcue_ops.so`.
- Bundled PPU-ZW810E TensorCore Autotuned Triton Flash Triangle Attention (`triangle_attention`)
  plus exact chunked backward, supporting `mask`, `kv_lengths`, and `return_aux`.
- Native PPU Triton execution for `triangle_multiplicative_update`, `attention_pair_bias`,
  and `layer_norm_transpose`.
- Zero `nvidia-*` PyPI runtime dependencies.
"""

    ops_whl = build_wheel(
        dist_name="cuequivariance-ops-cu13",
        pkg_name="cuequivariance_ops",
        stage_pkg_dir=STAGE_DIR / "ops_pkg",
        tag="py3-none-linux_x86_64",
        metadata=ops_metadata,
        out_dir=DIST_DIR,
    )
    torch_whl = build_wheel(
        dist_name="cuequivariance-ops-torch-cu13",
        pkg_name="cuequivariance_ops_torch",
        stage_pkg_dir=STAGE_DIR / "torch_pkg",
        tag="cp312-cp312-linux_x86_64",
        metadata=torch_metadata,
        out_dir=DIST_DIR,
    )

    lines = []
    for p in (ops_whl, torch_whl):
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        sz = p.stat().st_size
        lines.append(f"{h}  {p.name}")
        print(f"BUILT: {p} ({sz / (1024 * 1024):.2f} MiB, sha256={h[:16]}...)")
    (DIST_DIR / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Optional native Rust SIMD acceleration bindings for morph-hrr via ctypes."""
from __future__ import annotations

import ctypes
import platform
from pathlib import Path
from typing import Any

import numpy as np


def _lib_filenames() -> tuple[str, ...]:
    system = platform.system().lower()
    if system == "darwin":
        return ("libmorph_hrr_native.dylib", "libmorph_hrr_native.so")
    if system == "windows":
        return ("morph_hrr_native.dll", "libmorph_hrr_native.dll")
    return ("libmorph_hrr_native.so",)


def _find_library() -> Path | None:
    here = Path(__file__).resolve().parent
    repo_root = here.parents[1] if len(here.parents) >= 2 else here.parent
    search_dirs = (
        here,
        repo_root / "native" / "target" / "release",
        repo_root / "native" / "target" / "debug",
    )
    for directory in search_dirs:
        for name in _lib_filenames():
            candidate = directory / name
            if candidate.is_file():
                return candidate
    return None


def _load_library() -> tuple[ctypes.CDLL | None, Path | None]:
    path = _find_library()
    if path is None:
        return None, None
    try:
        lib = ctypes.CDLL(str(path))
        lib.mhrr_fwht_f32.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        lib.mhrr_fwht_f32.restype = None

        lib.mhrr_fwht_raw_f32.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        lib.mhrr_fwht_raw_f32.restype = None

        lib.mhrr_mix_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
        ]
        lib.mhrr_mix_f32.restype = None

        lib.mhrr_unmix_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
        ]
        lib.mhrr_unmix_f32.restype = None

        lib.mhrr_block2_rotate_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
        ]
        lib.mhrr_block2_rotate_f32.restype = None

        lib.mhrr_block2_rotate_broadcast_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
        ]
        lib.mhrr_block2_rotate_broadcast_f32.restype = None

        lib.mhrr_encode_bytes_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        lib.mhrr_encode_bytes_f32.restype = None

        lib.mhrr_omp_decode_bytes.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_float,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.mhrr_omp_decode_bytes.restype = ctypes.c_int32

        lib.mhrr_qfhr4_batch_sim.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        lib.mhrr_qfhr4_batch_sim.restype = None

        lib.mhrr_int4_affine_batch_sim.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_void_p,
        ]
        lib.mhrr_int4_affine_batch_sim.restype = None
        return lib, path
    except OSError:
        return None, None


_LIB, _LIB_PATH = _load_library()
HAS_NATIVE: bool = _LIB is not None


def _require_lib() -> ctypes.CDLL:
    if _LIB is None:
        raise RuntimeError(
            "Native morph_hrr_native library is not loaded; build native/Cargo.toml first."
        )
    return _LIB


def _as_c_f32(arr: Any) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if not a.flags.c_contiguous:
        a = np.ascontiguousarray(a, dtype=np.float32)
    return a


def _as_c_u8(arr: Any) -> np.ndarray:
    a = np.asarray(arr, dtype=np.uint8)
    if not a.flags.c_contiguous:
        a = np.ascontiguousarray(a, dtype=np.uint8)
    return a


def native_fwht(x: Any, normalize: bool = True) -> np.ndarray:
    """In-place-backed orthonormal FWHT returning a new contiguous float32 array."""
    lib = _require_lib()
    out = np.array(x, dtype=np.float32, order="C", copy=True)
    if out.ndim == 0:
        raise ValueError("fwht requires at least 1 dimension")
    dim = out.shape[-1]
    if out.size == 0 or dim <= 1:
        return out
    rows = out.size // dim
    fn = lib.mhrr_fwht_f32 if normalize else lib.mhrr_fwht_raw_f32
    fn(out.ctypes.data, rows, dim)
    return out


def native_mix(x: Any, s1: Any, s2: Any) -> np.ndarray:
    """Fused two-stage Klartag-Hadamard mixing matching ``OSCEngine.mix``."""
    lib = _require_lib()
    out = np.array(x, dtype=np.float32, order="C", copy=True)
    if out.ndim == 0:
        raise ValueError("mix requires at least 1 dimension")
    dim = out.shape[-1]
    s1_f = _as_c_f32(s1).reshape(-1)
    s2_f = _as_c_f32(s2).reshape(-1)
    if s1_f.shape[0] != dim or s2_f.shape[0] != dim:
        raise ValueError(f"Expected s1 and s2 of length {dim}, got {s1_f.shape[0]}, {s2_f.shape[0]}")
    if out.size == 0 or dim == 0:
        return out
    rows = out.size // dim
    lib.mhrr_mix_f32(out.ctypes.data, s1_f.ctypes.data, s2_f.ctypes.data, rows, dim)
    return out


def native_unmix(y: Any, s1: Any, s2: Any) -> np.ndarray:
    """Fused inverse Klartag-Hadamard mixing matching ``OSCEngine.unmix``."""
    lib = _require_lib()
    out = np.array(y, dtype=np.float32, order="C", copy=True)
    if out.ndim == 0:
        raise ValueError("unmix requires at least 1 dimension")
    dim = out.shape[-1]
    s1_f = _as_c_f32(s1).reshape(-1)
    s2_f = _as_c_f32(s2).reshape(-1)
    if s1_f.shape[0] != dim or s2_f.shape[0] != dim:
        raise ValueError(f"Expected s1 and s2 of length {dim}, got {s1_f.shape[0]}, {s2_f.shape[0]}")
    if out.size == 0 or dim == 0:
        return out
    rows = out.size // dim
    lib.mhrr_unmix_f32(out.ctypes.data, s1_f.ctypes.data, s2_f.ctypes.data, rows, dim)
    return out


def native_block2_rotate(x: Any, cos_theta: Any, sin_theta: Any) -> np.ndarray:
    """Fused 2x2 block-orthogonal rotation matching ``backends.block2_rotate``."""
    lib = _require_lib()
    xf = _as_c_f32(x)
    if xf.ndim == 0:
        raise ValueError("block2_rotate requires at least 1 dimension")
    dim = xf.shape[-1]
    pairs = dim // 2
    if pairs == 0 or xf.size == 0:
        return xf.copy()

    cf = _as_c_f32(cos_theta)
    sf = _as_c_f32(sin_theta)
    out = np.empty(xf.shape, dtype=np.float32, order="C")
    rows = xf.size // dim
    prefix = xf.shape[:-1]

    if cf.shape == (pairs,) and sf.shape == (pairs,):
        lib.mhrr_block2_rotate_broadcast_f32(
            xf.ctypes.data, cf.ctypes.data, sf.ctypes.data, out.ctypes.data, rows, dim
        )
        return out

    target_shape = (*prefix, pairs)
    if cf.shape != target_shape:
        cf = np.ascontiguousarray(np.broadcast_to(cf, target_shape), dtype=np.float32)
    if sf.shape != target_shape:
        sf = np.ascontiguousarray(np.broadcast_to(sf, target_shape), dtype=np.float32)

    lib.mhrr_block2_rotate_f32(
        xf.ctypes.data, cf.ctypes.data, sf.ctypes.data, out.ctypes.data, rows, dim
    )
    return out


def native_encode_bytes(
    data: bytes | bytearray | str | np.ndarray,
    codebook: np.ndarray,
    cos_table: np.ndarray,
    sin_table: np.ndarray,
    eos_weight: float = 0.5,
) -> np.ndarray:
    """Fused shift-equivariant byte sequence encoder matching ``OSCEngine.encode_bytes``."""
    lib = _require_lib()
    if isinstance(data, str):
        raw = data.encode("utf-8")
        data_arr = np.frombuffer(raw, dtype=np.uint8)
    elif isinstance(data, (bytes, bytearray, memoryview)):
        data_arr = np.frombuffer(data, dtype=np.uint8)
    else:
        data_arr = _as_c_u8(data).reshape(-1)

    cb = _as_c_f32(codebook)
    cp = _as_c_f32(cos_table)
    sp = _as_c_f32(sin_table)

    slot_dim = cb.shape[1]
    data_len = int(data_arr.shape[0])
    if data_len >= cp.shape[0]:
        raise ValueError(f"Sequence length {data_len} exceeds max_seq_len={cp.shape[0] - 1}")

    out = np.empty((slot_dim,), dtype=np.float32)
    data_ptr = data_arr.ctypes.data if data_len > 0 else 0
    lib.mhrr_encode_bytes_f32(
        data_ptr,
        data_len,
        cb.ctypes.data,
        cp.ctypes.data,
        sp.ctypes.data,
        float(eos_weight),
        slot_dim,
        out.ctypes.data,
    )
    return out


def native_omp_decode_bytes(
    vec: Any,
    codebook: np.ndarray,
    cos_table: np.ndarray,
    sin_table: np.ndarray,
    max_len: int | None = None,
    eos_weight: float = 0.5,
) -> bytes:
    """Native peel-off OMP + MGS + 1-opt LS byte decoder matching ``OSCEngine.decode_bytes``."""
    lib = _require_lib()
    vf = _as_c_f32(vec).reshape(-1)
    cb = _as_c_f32(codebook)
    cp = _as_c_f32(cos_table)
    sp = _as_c_f32(sin_table)

    slot_dim = int(vf.shape[0])
    table_max_len = int(cp.shape[0]) - 1
    eff_max_len = table_max_len if max_len is None else min(int(max_len), table_max_len)
    if eff_max_len < 0:
        raise ValueError(f"Invalid max_len={eff_max_len}")

    out_buf = np.empty((max(1, eff_max_len),), dtype=np.uint8)
    out_len = ctypes.c_size_t(0)
    rc = lib.mhrr_omp_decode_bytes(
        vf.ctypes.data,
        cb.ctypes.data,
        cp.ctypes.data,
        sp.ctypes.data,
        slot_dim,
        eff_max_len,
        float(eos_weight),
        out_buf.ctypes.data,
        ctypes.byref(out_len),
    )
    if rc != 0:
        raise RuntimeError(f"mhrr_omp_decode_bytes failed with status {rc}")
    return out_buf[: out_len.value].tobytes()


def native_qfhr4_batch_sim(
    query_phases: Any,
    packed_db: Any,
    cos_lut: Any,
    dim: int | None = None,
) -> np.ndarray:
    """Fused 4-bit nibble-packed qFHRR LUT cosine similarity."""
    lib = _require_lib()
    qp = _as_c_u8(query_phases).reshape(-1)
    db = _as_c_u8(packed_db)
    lut = _as_c_f32(cos_lut).reshape(-1)
    if db.ndim != 2:
        raise ValueError(f"packed_db must be 2D (n_items, bytes_per_vec), got {db.shape}")
    n_items = int(db.shape[0])
    if n_items == 0:
        return np.zeros((0,), dtype=np.float32)
    eff_dim = int(qp.shape[0]) if dim is None else int(dim)
    if qp.shape[0] < eff_dim:
        raise ValueError(f"query_phases length {qp.shape[0]} < dim {eff_dim}")
    if db.shape[1] < (eff_dim + 1) // 2:
        raise ValueError(f"packed_db width {db.shape[1]} < {(eff_dim + 1) // 2}")
    if lut.shape[0] < 16:
        raise ValueError(f"cos_lut must have at least 16 entries, got {lut.shape[0]}")

    out = np.empty((n_items,), dtype=np.float32)
    lib.mhrr_qfhr4_batch_sim(
        qp.ctypes.data, db.ctypes.data, lut.ctypes.data, n_items, eff_dim, out.ctypes.data
    )
    return out


def native_int4_affine_batch_sim(
    query_f32: Any,
    packed_db: Any,
    scales: Any | None = None,
    zeros: Any | None = None,
    dim: int | None = None,
) -> np.ndarray:
    """Fused 4-bit nibble-unpack + affine dot-product batch similarity."""
    lib = _require_lib()
    qf = _as_c_f32(query_f32).reshape(-1)
    db = _as_c_u8(packed_db)
    if db.ndim != 2:
        raise ValueError(f"packed_db must be 2D (n_items, bytes_per_vec), got {db.shape}")
    n_items = int(db.shape[0])
    if n_items == 0:
        return np.zeros((0,), dtype=np.float32)
    eff_dim = int(qf.shape[0]) if dim is None else int(dim)
    if qf.shape[0] < eff_dim:
        raise ValueError(f"query_f32 length {qf.shape[0]} < dim {eff_dim}")
    if db.shape[1] < (eff_dim + 1) // 2:
        raise ValueError(f"packed_db width {db.shape[1]} < {(eff_dim + 1) // 2}")

    scales_ptr = 0
    if scales is not None:
        if np.ndim(scales) == 0:
            sc_arr = np.full((n_items,), float(scales), dtype=np.float32)
        else:
            sc_arr = _as_c_f32(scales).reshape(-1)
            if sc_arr.shape[0] != n_items:
                raise ValueError(f"scales length {sc_arr.shape[0]} != n_items {n_items}")
        scales_ptr = sc_arr.ctypes.data

    zeros_ptr = 0
    if zeros is not None:
        if np.ndim(zeros) == 0:
            zp_arr = np.full((n_items,), float(zeros), dtype=np.float32)
        else:
            zp_arr = _as_c_f32(zeros).reshape(-1)
            if zp_arr.shape[0] != n_items:
                raise ValueError(f"zeros length {zp_arr.shape[0]} != n_items {n_items}")
        zeros_ptr = zp_arr.ctypes.data

    out = np.empty((n_items,), dtype=np.float32)
    lib.mhrr_int4_affine_batch_sim(
        qf.ctypes.data,
        db.ctypes.data,
        scales_ptr,
        zeros_ptr,
        n_items,
        eff_dim,
        out.ctypes.data,
    )
    return out


__all__ = [
    "HAS_NATIVE",
    "native_fwht",
    "native_mix",
    "native_unmix",
    "native_block2_rotate",
    "native_encode_bytes",
    "native_omp_decode_bytes",
    "native_qfhr4_batch_sim",
    "native_int4_affine_batch_sim",
]

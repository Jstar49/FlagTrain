# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""MUSA specialization of ``loco_quantized_reduction``.

The operator dequantizes ``num_tensors`` int4/int8 tensors, sums them per output
group, and requantizes the result.  Each output group is an independent
reduction over ``num_tensors * bytes_per_group`` input bytes plus one output
group of ``bytes_per_group`` bytes, so the kernel is memory-bandwidth bound on
MTT S5000.

This copy keeps the generic arithmetic and launch contract, and changes the
kernel for the MUSA backend:

* **Vectorized streaming.**  The reference generic kernel loads through a
  combined mask even when a group is aligned, and relies on scalar pointer
  math.  On MUSA, masked and index-derived accesses lose 128-bit vectorization
  (see the MUSA ops in FlagGems).  Here aligned groups take a mask-free path
  whose offsets carry ``multiple_of``/``max_contiguous`` hints, while only
  unaligned/tail blocks fall back to a masked load/store.  Group, tensor-slice
  and output offsets are aligned to the constexpr tile whenever ``ALIGNED`` is
  set, which the host verifies against the actual base pointers.
* **Register-friendly tile and warp choices.**  The tile is chosen so every
  thread holds at most 32 float32 accumulator values for 8-bit and 64 values
  for the 16384-byte 4-bit tile, while the default launch keeps a 16-byte
  (128-bit) vector per thread: 2 warps per KiB of tile, capped at 16 warps.
  Small groups get an occupancy boost toward ~32 warps per SM (while keeping at
  least 4 bytes per thread, so warp-level coalescing still fills full cache
  lines).  Both 4-bit and 8-bit groups up to 16384 bytes stay single-pass;
  larger groups use the multipass kernel.
* **Multipass with the last chunk kept in registers.**  Pass one reduces every
  chunk except the last into scalar running statistics (no chunk-sized
  statistics vectors, which spilled registers on 4-bit asym).  The last chunk
  is then accumulated once, reduced into the statistics, and requantized
  directly from its live accumulators.  Pass two only recomputes the remaining
  chunks in reverse order, so it reuses the most recent cache lines.  This cuts
  multipass input traffic from 2x to (2 - 1/num_chunks)x and avoids
  materialising the FP32 accumulator in global scratch.
* **Static tensor unrolling.**  Common ``devices_per_node`` values
  (1, 2, 4, 8, 16) unroll the per-tensor accumulation loop; other counts keep
  the runtime loop.  The 4-bit nibble unpack uses two int32 shifts
  (``b >> 4`` and ``(b << 28) >> 28``) instead of the longer mask/xor/subtract
  sequence.

The fused rounding uses the same ties-to-even magic constant as the reference
implementation.  ``num_stages=1`` avoids the MUSA llc crash triggered by
pipelined async copies (see ``_mthreads/deepspeed/mixed_moe_gemm.py``).
"""

import logging
from enum import IntEnum
from typing import List

import torch
import triton
import triton.language as tl

from flag_train.runtime import torch_device_fn
from flag_train.utils import libentry

__all__ = ["loco_quantized_reduction"]

logger = logging.getLogger(__name__)


class QuantizationType(IntEnum):
    Symmetric = 0
    Asymmetric = 1


# Single-pass caps.  8-bit holds one float per input byte, so 16384 bytes with
# 16 warps is 32 accumulator registers per thread.  4-bit holds two floats per
# byte (64 registers/thread at 16384 bytes) and still stays single-pass so the
# input is not re-read a second time for the 16384-byte shapes.
_BLOCK_CAP_I4 = 16384
_BLOCK_CAP_I8 = 16384
_BLOCK_MIN = 64
# Chunk sizes of the multipass kernel (also passed as its `CHUNK` constexpr).
# Both give 32 accumulator registers per thread at 16 warps.
_CHUNK_I4 = 8192
_CHUNK_I8 = 16384
# MTT S5000 / MUSA: 16 warps is the widest launch shape used by the backend's
# reduction and elementwise kernels; stay at or below it.
_MAX_WARPS = 16
# Target resident warps per SM used to size small-group launches.
_WARPS_PER_SM_TARGET = 32
# Only these tensor counts get a statically unrolled accumulation loop.
_STATIC_NUM_TENSORS = (1, 2, 4, 8, 16)
_NUM_STAGES = 1

_SM_COUNT_CACHE = {}


@triton.jit
def _load_slice(
    in_ptr,
    src,
    cmask,
    MASKED: tl.constexpr,
    ALIGNED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if MASKED:
        b8 = tl.load(in_ptr + src, mask=cmask, other=0)
    else:
        if ALIGNED:
            src = tl.max_contiguous(tl.multiple_of(src, 16), BLOCK)
        b8 = tl.load(in_ptr + src)
    return b8


@triton.jit
def _accum_slice(
    in_ptr,
    in_step_ptr,
    j,
    in_byte,
    g,
    cmask,
    epit,
    gpit,
    NUM_BITS: tl.constexpr,
    SYMMETRIC: tl.constexpr,
    MASKED: tl.constexpr,
    ALIGNED: tl.constexpr,
    BLOCK: tl.constexpr,
    acc_hi,
    acc_lo,
):
    src = j * epit + in_byte
    b8 = _load_slice(in_ptr, src, cmask, MASKED, ALIGNED, BLOCK)

    if SYMMETRIC:
        s = tl.load(in_step_ptr + j * gpit + g)
    else:
        s = tl.load(in_step_ptr + j * 2 * gpit + 2 * g)

    if NUM_BITS == 8:
        hi = acc_hi + b8.to(tl.float32) * s
        return hi, hi

    # Signed int4 nibbles packed high nibble first.  The sign-extended int8
    # byte divided by 16 (arithmetic >> 4) is the signed high nibble; shifting
    # the low nibble to the sign bit and back sign-extends it in two ops.
    b = b8.to(tl.int32)
    vh = (b >> 4).to(tl.float32)
    vl = ((b << 28) >> 28).to(tl.float32)
    hi = acc_hi + vh * s
    lo = acc_lo + vl * s
    return hi, lo


@triton.jit
def _accumulate(
    in_ptr,
    in_step_ptr,
    in_byte,
    g,
    cmask,
    epit,
    gpit,
    num_tensors,
    NUM_TENSORS: tl.constexpr,
    NUM_BITS: tl.constexpr,
    SYMMETRIC: tl.constexpr,
    MASKED: tl.constexpr,
    ALIGNED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    acc_hi = tl.zeros((BLOCK,), dtype=tl.float32)
    if NUM_BITS == 4:
        acc_lo = tl.zeros((BLOCK,), dtype=tl.float32)
    else:
        acc_lo = acc_hi

    if NUM_TENSORS > 0:
        for j in tl.static_range(NUM_TENSORS):
            acc_hi, acc_lo = _accum_slice(
                in_ptr,
                in_step_ptr,
                j,
                in_byte,
                g,
                cmask,
                epit,
                gpit,
                NUM_BITS,
                SYMMETRIC,
                MASKED,
                ALIGNED,
                BLOCK,
                acc_hi,
                acc_lo,
            )
    else:
        for j in range(num_tensors):
            acc_hi, acc_lo = _accum_slice(
                in_ptr,
                in_step_ptr,
                j,
                in_byte,
                g,
                cmask,
                epit,
                gpit,
                NUM_BITS,
                SYMMETRIC,
                MASKED,
                ALIGNED,
                BLOCK,
                acc_hi,
                acc_lo,
            )
    return acc_hi, acc_lo


@triton.jit
def _offset_sum(
    in_step_ptr,
    g,
    gpit,
    num_tensors,
    NUM_TENSORS: tl.constexpr,
    NEED: tl.constexpr,
):
    total = tl.zeros((1,), dtype=tl.float32)
    if NEED:
        if NUM_TENSORS > 0:
            for j in tl.static_range(NUM_TENSORS):
                total = total + tl.load(in_step_ptr + j * 2 * gpit + 2 * g + 1)
        else:
            for j in range(num_tensors):
                total = total + tl.load(in_step_ptr + j * 2 * gpit + 2 * g + 1)
    return total


@triton.jit
def _chunk_stats(
    acc_hi,
    acc_lo,
    cmask,
    NUM_BITS: tl.constexpr,
    SYMMETRIC: tl.constexpr,
    MASKED: tl.constexpr,
):
    """Reduce one chunk's accumulators to scalar ``(max, min)``."""
    if SYMMETRIC:
        m = tl.abs(acc_hi)
        if NUM_BITS == 4:
            m = tl.maximum(m, tl.abs(acc_lo))
        if MASKED:
            m = tl.where(cmask, m, 0.0)
        return tl.max(m), 0.0

    hi = acc_hi
    lo = acc_hi
    if NUM_BITS == 4:
        hi = tl.maximum(acc_hi, acc_lo)
        lo = tl.minimum(acc_hi, acc_lo)
    if MASKED:
        hi = tl.where(cmask, hi, float("-inf"))
        lo = tl.where(cmask, lo, float("inf"))
    return tl.max(hi), tl.min(lo)


@triton.jit
def _quant_params(stat, mn, NUM_BITS: tl.constexpr, SYMMETRIC: tl.constexpr):
    LEVELS = 1 << NUM_BITS

    if SYMMETRIC:
        qscale = tl.where(stat == 0.0, 1.0, LEVELS / (2.0 * stat))
        step = tl.where(stat == 0.0, 1.0, 1.0 / qscale)
        off = 0.0
    else:
        rng = stat - mn
        qscale = tl.where(rng == 0.0, 1.0, LEVELS / rng)
        step = tl.where(rng == 0.0, 1.0, 1.0 / qscale)
        off = (stat + mn) * 0.5
    return qscale, step, off


@triton.jit
def _store_params(out_step_ptr, g, step, off, SYMMETRIC: tl.constexpr):
    if SYMMETRIC:
        tl.store(
            out_step_ptr + g + tl.arange(0, 1),
            tl.zeros((1,), tl.float32) + step,
        )
    else:
        k2 = tl.arange(0, 2)
        vals = tl.where(
            k2 == 0,
            tl.zeros((2,), tl.float32) + step,
            tl.zeros((2,), tl.float32) + off,
        )
        tl.store(out_step_ptr + 2 * g + k2, vals)


@triton.jit
def _quantize_store(
    out_ptr,
    out_off,
    cmask,
    acc_hi,
    acc_lo,
    qscale,
    off,
    NUM_BITS: tl.constexpr,
    SYMMETRIC: tl.constexpr,
    MASKED: tl.constexpr,
    ALIGNED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    QMAX = (1 << (NUM_BITS - 1)) - 1
    QMIN = -(1 << (NUM_BITS - 1))

    # 12582912.0 == 1.5 * 2**23 rounds to nearest-even for |x| < 2**22.
    if SYMMETRIC:
        qf = (acc_hi * qscale + 12582912.0) - 12582912.0
    else:
        qf = ((acc_hi - off) * qscale + 12582912.0) - 12582912.0
    qh = tl.maximum(tl.minimum(qf, QMAX), QMIN)

    if NUM_BITS == 8:
        out_v = qh.to(tl.int8)
    else:
        if SYMMETRIC:
            qf_lo = (acc_lo * qscale + 12582912.0) - 12582912.0
        else:
            qf_lo = ((acc_lo - off) * qscale + 12582912.0) - 12582912.0
        ql = tl.maximum(tl.minimum(qf_lo, QMAX), QMIN)
        qh_i = qh.to(tl.int32)
        ql_i = ql.to(tl.int32)
        out_v = ((qh_i << 4) | (ql_i & 15)).to(tl.int8)

    if MASKED:
        tl.store(out_ptr + out_off, out_v, mask=cmask)
    elif ALIGNED:
        dst = tl.max_contiguous(tl.multiple_of(out_off, 16), BLOCK)
        tl.store(out_ptr + dst, out_v)
    else:
        tl.store(out_ptr + out_off, out_v)


@libentry()
@triton.jit
def _musa_dequant_reduce_kernel(
    out_ptr,
    out_step_ptr,
    in_ptr,
    in_step_ptr,
    BYTES_PER_GROUP,
    EPIT,
    GPIT,
    num_tensors,
    NUM_TENSORS: tl.constexpr,
    NUM_BITS: tl.constexpr,
    SYMMETRIC: tl.constexpr,
    BLOCK: tl.constexpr,
    MASKED: tl.constexpr,
    ALIGNED: tl.constexpr,
    I64: tl.constexpr,
):
    pid = tl.program_id(0)
    kb = tl.arange(0, BLOCK)
    cmask = kb < BYTES_PER_GROUP

    if I64:
        gg = pid.to(tl.int64)
        epit = EPIT.to(tl.int64)
        gpit = GPIT.to(tl.int64)
        in_byte = gg * BYTES_PER_GROUP.to(tl.int64) + kb
    else:
        gg = pid
        epit = EPIT
        gpit = GPIT
        in_byte = pid * BYTES_PER_GROUP + kb

    acc_hi, acc_lo = _accumulate(
        in_ptr,
        in_step_ptr,
        in_byte,
        gg,
        cmask,
        epit,
        gpit,
        num_tensors,
        NUM_TENSORS,
        NUM_BITS,
        SYMMETRIC,
        MASKED,
        ALIGNED,
        BLOCK,
    )
    off_sum = _offset_sum(
        in_step_ptr, gg, gpit, num_tensors, NUM_TENSORS, not SYMMETRIC
    )
    stat, mn = _chunk_stats(acc_hi, acc_lo, cmask, NUM_BITS, SYMMETRIC, MASKED)
    qscale, step, off_q = _quant_params(stat, mn, NUM_BITS, SYMMETRIC)
    if SYMMETRIC:
        _store_params(out_step_ptr, gg, step, 0.0, SYMMETRIC)
    else:
        _store_params(out_step_ptr, gg, step, off_q + off_sum, SYMMETRIC)
    _quantize_store(
        out_ptr,
        in_byte,
        cmask,
        acc_hi,
        acc_lo,
        qscale,
        off_q,
        NUM_BITS,
        SYMMETRIC,
        MASKED,
        ALIGNED,
        BLOCK,
    )


@libentry()
@triton.jit
def _musa_dequant_reduce_multipass_kernel(
    out_ptr,
    out_step_ptr,
    in_ptr,
    in_step_ptr,
    BYTES_PER_GROUP,
    EPIT,
    GPIT,
    num_tensors,
    num_chunks,
    NUM_TENSORS: tl.constexpr,
    NUM_BITS: tl.constexpr,
    SYMMETRIC: tl.constexpr,
    CHUNK: tl.constexpr,
    MASKED: tl.constexpr,
    ALIGNED: tl.constexpr,
    I64: tl.constexpr,
):
    pid = tl.program_id(0)
    kc = tl.arange(0, CHUNK)

    if I64:
        gg = pid.to(tl.int64)
        bpg = BYTES_PER_GROUP.to(tl.int64)
        epit = EPIT.to(tl.int64)
        gpit = GPIT.to(tl.int64)
    else:
        gg = pid
        bpg = BYTES_PER_GROUP
        epit = EPIT
        gpit = GPIT

    if SYMMETRIC:
        stat = tl.zeros((1,), dtype=tl.float32)
    else:
        stat = tl.full((1,), float("-inf"), dtype=tl.float32)
    mn = tl.full((1,), float("inf"), dtype=tl.float32)

    # Pass 1 over every chunk but the last.  Scalar running statistics keep the
    # loop free of chunk-sized statistics vectors (which spilled registers).
    for c in range(num_chunks - 1):
        if I64:
            off = c.to(tl.int64) * CHUNK + kc
        else:
            off = c * CHUNK + kc
        in_byte = gg * bpg + off
        cmask = off < BYTES_PER_GROUP
        acc_hi, acc_lo = _accumulate(
            in_ptr,
            in_step_ptr,
            in_byte,
            gg,
            cmask,
            epit,
            gpit,
            num_tensors,
            NUM_TENSORS,
            NUM_BITS,
            SYMMETRIC,
            MASKED,
            ALIGNED,
            CHUNK,
        )
        chunk_stat, chunk_mn = _chunk_stats(
            acc_hi, acc_lo, cmask, NUM_BITS, SYMMETRIC, MASKED
        )
        stat = tl.maximum(stat, chunk_stat)
        if not SYMMETRIC:
            mn = tl.minimum(mn, chunk_mn)

    # Last chunk: accumulate once, finish the statistics, and requantize from
    # the live accumulators instead of reading this chunk a second time.
    c_last = num_chunks - 1
    if I64:
        off = c_last.to(tl.int64) * CHUNK + kc
    else:
        off = c_last * CHUNK + kc
    in_byte = gg * bpg + off
    cmask = off < BYTES_PER_GROUP
    acc_hi, acc_lo = _accumulate(
        in_ptr,
        in_step_ptr,
        in_byte,
        gg,
        cmask,
        epit,
        gpit,
        num_tensors,
        NUM_TENSORS,
        NUM_BITS,
        SYMMETRIC,
        MASKED,
        ALIGNED,
        CHUNK,
    )
    chunk_stat, chunk_mn = _chunk_stats(
        acc_hi, acc_lo, cmask, NUM_BITS, SYMMETRIC, MASKED
    )
    stat = tl.maximum(stat, chunk_stat)
    if not SYMMETRIC:
        mn = tl.minimum(mn, chunk_mn)

    off_sum = _offset_sum(
        in_step_ptr, gg, gpit, num_tensors, NUM_TENSORS, not SYMMETRIC
    )
    qscale, step, off_q = _quant_params(stat, mn, NUM_BITS, SYMMETRIC)
    if SYMMETRIC:
        _store_params(out_step_ptr, gg, step, 0.0, SYMMETRIC)
    else:
        _store_params(out_step_ptr, gg, step, off_q + off_sum, SYMMETRIC)

    _quantize_store(
        out_ptr,
        in_byte,
        cmask,
        acc_hi,
        acc_lo,
        qscale,
        off_q,
        NUM_BITS,
        SYMMETRIC,
        MASKED,
        ALIGNED,
        CHUNK,
    )

    # Pass 2: recompute the remaining chunks in reverse order so the most
    # recently read chunks are the first reused from cache.
    for ci in range(num_chunks - 1):
        c = num_chunks - 2 - ci
        if I64:
            off = c.to(tl.int64) * CHUNK + kc
        else:
            off = c * CHUNK + kc
        in_byte = gg * bpg + off
        cmask = off < BYTES_PER_GROUP
        acc_hi, acc_lo = _accumulate(
            in_ptr,
            in_step_ptr,
            in_byte,
            gg,
            cmask,
            epit,
            gpit,
            num_tensors,
            NUM_TENSORS,
            NUM_BITS,
            SYMMETRIC,
            MASKED,
            ALIGNED,
            CHUNK,
        )
        _quantize_store(
            out_ptr,
            in_byte,
            cmask,
            acc_hi,
            acc_lo,
            qscale,
            off_q,
            NUM_BITS,
            SYMMETRIC,
            MASKED,
            ALIGNED,
            CHUNK,
        )


def _block_cap(num_bits: int) -> int:
    return _BLOCK_CAP_I8 if num_bits == 8 else _BLOCK_CAP_I4


def _chunk_size(num_bits: int) -> int:
    return _CHUNK_I8 if num_bits == 8 else _CHUNK_I4


def _pick_tile(bytes_per_group: int, num_bits: int):
    """Return ``(block, masked, single_pass)``."""
    cap = _block_cap(num_bits)
    cand = min(cap, max(_BLOCK_MIN, triton.next_power_of_2(bytes_per_group)))
    if cand >= bytes_per_group:
        return cand, cand != bytes_per_group, True
    chunk = _chunk_size(num_bits)
    return chunk, (bytes_per_group % chunk) != 0, False


def _sm_count(device) -> int:
    key = str(device)
    cached = _SM_COUNT_CACHE.get(key)
    if cached is not None:
        return cached
    count = 60
    try:
        props = torch_device_fn.get_device_properties(device)
        count = int(getattr(props, "multi_processor_count", 0)) or count
    except Exception:
        try:
            props = torch_device_fn.get_device_properties(
                torch_device_fn.current_device()
            )
            count = int(getattr(props, "multi_processor_count", 0)) or count
        except Exception:
            pass
    _SM_COUNT_CACHE[key] = count
    return count


def _pick_warps(block: int, out_groups: int, device) -> int:
    # Aim for a 128-bit vector per thread (16 bytes/thread); for a 512-byte
    # block that is already one warp, so never go below 2 warps.
    tile_warps = max(2, min(_MAX_WARPS, block // 512))
    # Under-filled grids (small out_groups) get more warps so each SM has
    # enough resident warps to hide memory latency.
    target = _sm_count(device) * _WARPS_PER_SM_TARGET
    needed = (target + out_groups - 1) // out_groups
    occ_warps = min(_MAX_WARPS, 1 << max(0, needed - 1).bit_length())
    # Keep at least 4 bytes per thread so the warp access still fills full
    # cache lines.
    max_warps = max(1, min(_MAX_WARPS, block // 128))
    warps = min(max_warps, max(tile_warps, occ_warps))
    return max(1, 1 << (warps.bit_length() - 1))


def _normalize_quant_type(quant_type) -> QuantizationType:
    if isinstance(quant_type, QuantizationType):
        return quant_type

    if isinstance(quant_type, str):
        s = quant_type.strip().lower()
        if s.startswith("sym"):
            return QuantizationType.Symmetric
        if s.startswith("asym"):
            return QuantizationType.Asymmetric
        raise ValueError(f"unknown quant_type: {quant_type!r}")

    name = getattr(quant_type, "name", None)
    if isinstance(name, str):
        return _normalize_quant_type(name)

    try:
        return QuantizationType(int(quant_type))
    except (TypeError, ValueError) as e:
        raise ValueError(f"unknown quant_type: {quant_type!r}") from e


def loco_quantized_reduction(
    input_vals: torch.Tensor,
    input_scales: torch.Tensor,
    in_groups: int,
    out_groups: int,
    num_bits: int,
    quant_type=QuantizationType.Symmetric,
    devices_per_node: int = 1,
) -> List[torch.Tensor]:
    logger.debug("TRAIN_MTHREADS LOCO_QUANTIZED_REDUCTION")
    num_tensors = int(devices_per_node)
    if num_tensors < 1:
        raise ValueError(f"devices_per_node must be >= 1, got {num_tensors}")
    if num_bits not in (4, 8):
        raise ValueError(f"num_bits must be 4 or 8, got {num_bits}")

    qt = _normalize_quant_type(quant_type)
    symmetric = qt == QuantizationType.Symmetric
    scales_elems = 1 if symmetric else 2

    if input_vals.dtype != torch.int8:
        raise TypeError(f"input_vals must be int8, got {input_vals.dtype}")
    if input_scales.dtype != torch.float32:
        raise TypeError(f"input_scales must be float32, got {input_scales.dtype}")
    if not input_vals.is_contiguous():
        raise ValueError("input_vals must be contiguous")
    if not input_scales.is_contiguous():
        raise ValueError("input_scales must be contiguous")
    if input_vals.device != input_scales.device:
        raise ValueError(
            "input_vals and input_scales must be on the same device, got "
            f"{input_vals.device} and {input_scales.device}"
        )
    if input_vals.dim() == 0:
        raise ValueError("input_vals must have at least one dimension")

    if input_vals.shape[-1] % num_tensors != 0:
        raise ValueError(
            f"last dim {input_vals.shape[-1]} is not divisible by "
            f"devices_per_node={num_tensors}"
        )

    if out_groups < 1:
        raise ValueError(f"out_groups must be >= 1, got {out_groups}")
    if in_groups != out_groups * num_tensors:
        raise ValueError(
            f"in_groups({in_groups}) must equal "
            f"out_groups({out_groups}) * devices_per_node({num_tensors})"
        )

    total_bytes = input_vals.numel()
    if total_bytes == 0:
        raise ValueError("input_vals must contain at least one element")

    groups_per_in_tensor = in_groups // num_tensors
    elems_per_in_tensor = total_bytes // num_tensors

    if elems_per_in_tensor % groups_per_in_tensor != 0:
        raise ValueError(
            f"elems_per_in_tensor({elems_per_in_tensor}) is not divisible by "
            f"groups_per_in_tensor({groups_per_in_tensor})"
        )

    elems_per_in_group = elems_per_in_tensor // groups_per_in_tensor
    if elems_per_in_tensor % out_groups != 0:
        raise ValueError(
            f"elems_per_in_tensor({elems_per_in_tensor}) is not divisible by "
            f"out_groups({out_groups})"
        )
    elems_per_out_group = elems_per_in_tensor // out_groups
    if elems_per_in_group != elems_per_out_group:
        raise RuntimeError(
            "in_groups == out_groups * devices_per_node should make one input "
            f"group per output group, got {elems_per_in_group} vs "
            f"{elems_per_out_group}"
        )

    if input_scales.numel() != in_groups * scales_elems:
        raise ValueError(
            f"input_scales.numel()={input_scales.numel()} must equal "
            f"in_groups({in_groups}) * {scales_elems} = {in_groups * scales_elems}"
        )

    out_shape = list(input_vals.shape)
    out_shape[-1] = out_shape[-1] // num_tensors
    out = torch.empty(out_shape, dtype=torch.int8, device=input_vals.device)
    out_st = torch.empty(
        (out_groups, scales_elems), dtype=torch.float32, device=input_vals.device
    )

    expected_out_bytes = out_groups * elems_per_out_group
    if out.numel() != expected_out_bytes:
        raise ValueError(
            f"output numel({out.numel()}) does not match the number of bytes "
            f"the kernel writes ({expected_out_bytes})"
        )

    block, masked, single_pass = _pick_tile(elems_per_out_group, num_bits)
    aligned = (
        not masked
        and elems_per_out_group % 16 == 0
        and input_vals.data_ptr() % 16 == 0
        and out.data_ptr() % 16 == 0
    )
    static_tensors = num_tensors if num_tensors in _STATIC_NUM_TENSORS else 0
    block_max = max(_BLOCK_CAP_I4, _BLOCK_CAP_I8)

    use_i64 = total_bytes + block_max >= (1 << 31) or in_groups * scales_elems >= (
        1 << 31
    )

    num_warps = _pick_warps(block, out_groups, input_vals.device)

    with torch_device_fn.device(input_vals.device):
        if single_pass:
            _musa_dequant_reduce_kernel[(out_groups,)](
                out,
                out_st,
                input_vals,
                input_scales,
                elems_per_out_group,
                elems_per_in_tensor,
                groups_per_in_tensor,
                num_tensors,
                NUM_TENSORS=static_tensors,
                NUM_BITS=num_bits,
                SYMMETRIC=symmetric,
                BLOCK=block,
                MASKED=masked,
                ALIGNED=aligned,
                I64=use_i64,
                num_warps=num_warps,
                num_stages=_NUM_STAGES,
            )
        else:
            num_chunks = triton.cdiv(elems_per_out_group, block)
            _musa_dequant_reduce_multipass_kernel[(out_groups,)](
                out,
                out_st,
                input_vals,
                input_scales,
                elems_per_out_group,
                elems_per_in_tensor,
                groups_per_in_tensor,
                num_tensors,
                num_chunks,
                NUM_TENSORS=static_tensors,
                NUM_BITS=num_bits,
                SYMMETRIC=symmetric,
                CHUNK=block,
                MASKED=masked,
                ALIGNED=aligned,
                I64=use_i64,
                num_warps=num_warps,
                num_stages=_NUM_STAGES,
            )

    return [out, out_st]

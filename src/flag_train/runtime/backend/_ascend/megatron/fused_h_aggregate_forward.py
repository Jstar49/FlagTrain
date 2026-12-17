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
"""Ascend fused n-stream weighted aggregation (forward).

Same contract, validation and arithmetic as
``flag_train.megatron.fused_h_aggregate_forward``, with the validation
reimplemented here so this backend does not depend on the generic operator
module. What differs is the launch:

* **Persistence, not one program per row block.** The grid is bounded by the
  vector core count (``min(n_blocks, CORE_NUM)``) and each program walks a
  contiguous range of row blocks with a runtime loop. On the sweep's large
  cases the generic launch asks for up to 28672 programs (717 scheduling waves
  on 40 vector cores); here each of the 40 vector cores keeps its working set
  and pays the per-program floor once.
* **A wider tile.** Each tile is sized to the UB lane budget instead of the
  generic 2048 elements: ``BLOCK_M * BLOCK_C`` is 8192 fp32 lanes (96 KiB for
  the accumulator plus the promoted stream operand), with the column tile
  widened first -- whole 2048-column strips when ``C`` allows -- and the row
  block grown to what the budget leaves.
* **A mask-free body when the extents are exact.** ``BLOCK_M`` is taken from
  ``sb & -sb``, so it always divides ``s * b`` and rows never need a mask; the
  column tile is chosen to divide ``C`` whenever a power-of-two divisor
  exists. Only a non-divisible ``C`` keeps the column mask.

``x`` and ``h_pre`` may have different floating dtypes; both are promoted to
fp32 for the accumulation and the result is cast back to ``x.dtype``, the same
precision barrier Megatron applies at the aggregate output.
"""

import functools
import logging
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

from flag_train.runtime import device as runtime_device
from flag_train.runtime import torch_device_fn
from flag_train.runtime.backend._ascend.utils import CORE_NUM

__all__ = ["fused_h_aggregate_forward"]

logger = logging.getLogger(__name__)

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _check_input(tensor, name, rank):
    """Validate one operand, with the generic operator's contract."""
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.dim() != rank:
        raise ValueError(f"{name} must be {rank}-D, got shape {tuple(tensor.shape)}")
    if tensor.dtype not in _SUPPORTED_DTYPES:
        supported = ", ".join(str(dtype) for dtype in _SUPPORTED_DTYPES)
        raise ValueError(f"{name} must have dtype {supported}, got {tensor.dtype}")
    if tensor.device.type == "cpu":
        raise ValueError(f"{name} must be a device tensor, not a CPU tensor")
    if tensor.device.type != runtime_device.name:
        raise ValueError(
            f"{name} must be a {runtime_device.name} tensor, got {tensor.device.type}"
        )


# Lanes of the live fp32 tiles, ``BLOCK_M * BLOCK_C``: the accumulator and the
# promoted stream operand are both fp32 and one more load may be in flight, so
# 3 * 8192 lanes (96 KiB) leaves comfortable headroom under the 192 KiB UB.
_TILE_LANES = 8192
_MAX_BLOCK_C = 2048
_MAX_BLOCK_M = 16
_NUM_WARPS = 8


@functools.lru_cache(maxsize=128)
def _config(C, sb):
    """Persistent tile geometry for one launch.

    The column tile widens first (it is the contiguous axis), and only takes a
    value that divides ``C`` exactly when one exists -- 4096 -> 2048, 7168 ->
    1024. Rows then fill what the lane budget leaves, capped by the largest
    power of two dividing ``s * b`` so the row block is always exact.
    """
    block_c = None
    for candidate in (_MAX_BLOCK_C, 1024, 512, 256, 128, 64, 32):
        if C % candidate == 0:
            block_c = candidate
            break
    if block_c is None:
        block_c = min(_MAX_BLOCK_C, triton.next_power_of_2(C))
    mask_c = C % block_c != 0
    block_m = max(1, min(_MAX_BLOCK_M, _TILE_LANES // block_c, sb & -sb))
    return block_m, block_c, mask_c


@triton.jit
def _row_block_even(
    x_ptr,
    h_ptr,
    out_ptr,
    C,
    stride_x_s,
    stride_x_n,
    blk,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """One row block with every mask dropped (both extents exact)."""
    offs_m = blk * BLOCK_M + tl.arange(0, BLOCK_M)
    for c_start in range(0, C, BLOCK_C):
        offs_c = c_start + tl.arange(0, BLOCK_C)
        acc = tl.zeros((BLOCK_M, BLOCK_C), dtype=tl.float32)
        for i in tl.static_range(N):
            x_i = tl.load(
                x_ptr + offs_m[:, None] * stride_x_s + i * stride_x_n + offs_c[None, :]
            ).to(tl.float32)
            h_i = tl.load(h_ptr + offs_m * N + i).to(tl.float32)
            acc += h_i[:, None] * x_i
        tl.store(
            out_ptr + offs_m[:, None] * C + offs_c[None, :],
            acc.to(out_ptr.dtype.element_ty),
        )


@triton.jit
def _row_block_masked(
    x_ptr,
    h_ptr,
    out_ptr,
    C,
    stride_x_s,
    stride_x_n,
    blk,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """One row block with the column tail masked (rows are exact).

    Only the stream operand and the store carry a mask; the mask stays int32
    (the documented fp32-mask + masked-load combination is a compiler defect
    on this backend).
    """
    offs_m = blk * BLOCK_M + tl.arange(0, BLOCK_M)
    for c_start in range(0, C, BLOCK_C):
        offs_c = c_start + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        acc = tl.zeros((BLOCK_M, BLOCK_C), dtype=tl.float32)
        for i in tl.static_range(N):
            x_i = tl.load(
                x_ptr + offs_m[:, None] * stride_x_s + i * stride_x_n + offs_c[None, :],
                mask=mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            h_i = tl.load(h_ptr + offs_m * N + i).to(tl.float32)
            acc += h_i[:, None] * x_i
        tl.store(
            out_ptr + offs_m[:, None] * C + offs_c[None, :],
            acc.to(out_ptr.dtype.element_ty),
            mask=mask_c[None, :],
        )


@triton.jit
def _h_aggregate_forward_walk_kernel(
    x_ptr,
    h_ptr,
    out_ptr,
    C,
    stride_x_s,
    stride_x_n,
    n_blocks,
    n_programs,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
    MASK_C: tl.constexpr,
):
    """Persistent walk over a contiguous range of row blocks.

    The range is the balanced split ``[pid * n / P, (pid + 1) * n / P)``, so a
    program's blocks are contiguous and no core is left idle when ``n_blocks``
    is not a multiple of the core count. ``blk`` is the loop variable; every
    offset is computed from it each iteration (no cross-iteration dependency).
    """
    pid = tl.program_id(0)
    start = (pid * n_blocks) // n_programs
    end = ((pid + 1) * n_blocks) // n_programs
    for blk in range(start, end):
        if MASK_C:
            _row_block_masked(
                x_ptr,
                h_ptr,
                out_ptr,
                C,
                stride_x_s,
                stride_x_n,
                blk,
                N,
                BLOCK_M,
                BLOCK_C,
            )
        else:
            _row_block_even(
                x_ptr,
                h_ptr,
                out_ptr,
                C,
                stride_x_s,
                stride_x_n,
                blk,
                N,
                BLOCK_M,
                BLOCK_C,
            )


def fused_h_aggregate_forward(
    x: torch.Tensor,
    h_pre: torch.Tensor,
) -> torch.Tensor:
    """Weighted sum of ``n`` streams.

    Args:
        x (Tensor): ``[s, b, n, C]`` fp16, bf16 or fp32 stream activations on
            the active device. A non-contiguous input is copied.
        h_pre (Tensor): ``[s, b, n]`` per-token stream weights. Its dtype may
            differ from ``x``'s; both are promoted for the computation and the
            result is cast back to ``x``'s dtype.

    Returns:
        Tensor: ``[s, b, C]`` in ``x``'s dtype.
    """
    logger.debug("TRAIN_ASCEND FUSED_H_AGGREGATE_FORWARD")
    _check_input(x, "x", 4)
    _check_input(h_pre, "h_pre", 3)
    if x.shape[:3] != h_pre.shape:
        raise ValueError(
            "x and h_pre must agree on the (s, b, n) axes, got "
            f"{tuple(x.shape)} and {tuple(h_pre.shape)}"
        )

    s, b, n, C = x.shape
    out = x.new_empty((s, b, C))
    if s == 0 or b == 0 or C == 0:
        return out
    if n == 0:
        # The empty sum: Megatron's reference returns zeros, not uninitialised
        # memory.
        out.zero_()
        return out

    if not x.is_contiguous():
        x = x.contiguous()
    if not h_pre.is_contiguous():
        h_pre = h_pre.contiguous()

    sb = s * b
    block_m, block_c, mask_c = _config(C, sb)
    n_blocks = triton.cdiv(sb, block_m)
    n_programs = min(n_blocks, CORE_NUM)

    device_index = x.device.index
    if device_index is None:
        device_index = torch_device_fn.current_device()
    guard = (
        nullcontext()
        if torch_device_fn.current_device() == device_index
        else torch_device_fn.device(x.device)
    )

    with guard:
        _h_aggregate_forward_walk_kernel[(n_programs,)](
            x,
            h_pre,
            out,
            C,
            # ``s`` and ``b`` are flattened away, so the row stride is the one
            # between adjacent ``b``, not between adjacent ``s``.
            x.stride(1),
            x.stride(2),
            n_blocks,
            n_programs,
            N=n,
            BLOCK_M=block_m,
            BLOCK_C=block_c,
            MASK_C=mask_c,
            num_warps=_NUM_WARPS,
            num_stages=1,
        )
    return out

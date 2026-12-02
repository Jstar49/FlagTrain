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
"""Ascend fused n-stream weighted aggregation (backward).

Same contract, validation and arithmetic as
``flag_train.megatron.fused_h_aggregate_backward`` -- ``_check_input`` and
``_config`` are imported from it rather than rewritten. What differs is the
launch:

* **Persistence, not one program per row block.** The grid is bounded by the
  vector core count and each program walks its row blocks with a runtime
  loop, so a large token count does not pay the per-program floor once per
  block (the sweep's 8192-block case: 742.6 -> 692.7 us).
* **A mask-free body at the Ascend tile size when every extent is exact.**
  Power-of-two streams, a column tile that divides ``C`` and a row block that
  divides ``s * b`` let the row block drop every mask; out-of-bounds lanes
  contributed zero to both outputs, so the values are unchanged. Three fp32
  tiles are live per program -- the ``[BLOCK_M, n, BLOCK_C]`` operand, its
  ``grad_x`` product and the ``[BLOCK_M, BLOCK_C]`` gradient tile -- so the
  budget counts ``(2n + 1) * BLOCK_M * BLOCK_C`` lanes: 40960 lanes (160 KiB)
  lower on the 192 KiB UB, and the column tile widens first because the
  cross-lane ``grad_h`` reduction pays ``BLOCK_M * n`` rows per tile. Rows
  then fill the leftover budget, at most four. With ``num_warps=8`` and
  ``num_stages=1`` (a second stage no longer fits the UB), the sweep measured
  (256, 32, 4, 4096) fp16 742.6 -> 620.9 us, (256, 32, 8, 4096) 1269.4 ->
  1102.7 us and the 7168-column shape 1438.0 -> 1139.5 us. Anything not exact
  keeps the masked walk at the generic tile geometry.
"""

import logging
from contextlib import nullcontext
from typing import Tuple

import torch
import triton
import triton.language as tl

from flag_train.megatron.fused_h_aggregate_backward import _check_input, _config
from flag_train.runtime import torch_device_fn
from flag_train.runtime.backend._ascend.utils import CORE_NUM
from flag_train.utils import triton_lang_extension as tle

__all__ = ["fused_h_aggregate_backward"]

logger = logging.getLogger(__name__)

# Lanes of the mask-free row-block tiles, ``(2 * n + 1) * BLOCK_M * BLOCK_C``:
# the operand, its grad_x product and the gradient tile are all fp32. 40960
# lanes (160 KiB) is the largest fit measured to lower on the 192 KiB UB with
# one pipeline stage; the two-stage variants of the same tiles overflow.
_EVEN_TILE_LANES = 40960
_EVEN_MIN_BLOCK_C = 32
_EVEN_MAX_BLOCK_M = 4
_EVEN_NUM_WARPS = 8


@triton.jit
def _row_block_masked(
    grad_out_ptr,
    x_ptr,
    h_ptr,
    grad_x_ptr,
    grad_h_ptr,
    sb,
    C,
    stride_x_s,
    stride_x_n,
    pid_m,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """One masked row block for all of ``C`` (the generic body)."""
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < sb
    offs_n = tl.arange(0, N_PAD)
    mask_n = offs_n < N

    h = tl.load(
        h_ptr + offs_m[:, None] * N + offs_n[None, :],
        mask=mask_m[:, None] & mask_n[None, :],
        other=0.0,
    ).to(tl.float32)

    grad_h = tl.zeros((BLOCK_M, N_PAD), dtype=tl.float32)
    for c_start in range(0, C, BLOCK_C):
        offs_c = c_start + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        mask_mc = mask_m[:, None] & mask_c[None, :]
        grad_out = tl.load(
            grad_out_ptr + offs_m[:, None] * C + offs_c[None, :],
            mask=mask_mc,
            other=0.0,
        ).to(tl.float32)

        mask_x = mask_m[:, None, None] & mask_n[None, :, None] & mask_c[None, None, :]
        x = tl.load(
            x_ptr
            + offs_m[:, None, None] * stride_x_s
            + offs_n[None, :, None] * stride_x_n
            + offs_c[None, None, :],
            mask=mask_x,
            other=0.0,
        ).to(tl.float32)

        grad_x = grad_out[:, None, :] * h[:, :, None]
        tl.store(
            grad_x_ptr
            + offs_m[:, None, None] * stride_x_s
            + offs_n[None, :, None] * stride_x_n
            + offs_c[None, None, :],
            grad_x.to(grad_x_ptr.dtype.element_ty),
            mask=mask_x,
        )
        grad_h += tl.sum(grad_out[:, None, :] * x, axis=2)

    tl.store(
        grad_h_ptr + offs_m[:, None] * N + offs_n[None, :],
        grad_h.to(grad_h_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _row_block_even(
    grad_out_ptr,
    x_ptr,
    h_ptr,
    grad_x_ptr,
    grad_h_ptr,
    C,
    stride_x_s,
    stride_x_n,
    pid_m,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """One row block with every mask dropped (all extents exact)."""
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, N)

    h = tl.load(h_ptr + offs_m[:, None] * N + offs_n[None, :]).to(tl.float32)

    grad_h = tl.zeros((BLOCK_M, N), dtype=tl.float32)
    for c_start in range(0, C, BLOCK_C):
        offs_c = c_start + tl.arange(0, BLOCK_C)
        grad_out = tl.load(grad_out_ptr + offs_m[:, None] * C + offs_c[None, :]).to(
            tl.float32
        )
        x = tl.load(
            x_ptr
            + offs_m[:, None, None] * stride_x_s
            + offs_n[None, :, None] * stride_x_n
            + offs_c[None, None, :]
        ).to(tl.float32)

        grad_x = grad_out[:, None, :] * h[:, :, None]
        tl.store(
            grad_x_ptr
            + offs_m[:, None, None] * stride_x_s
            + offs_n[None, :, None] * stride_x_n
            + offs_c[None, None, :],
            grad_x.to(grad_x_ptr.dtype.element_ty),
        )
        grad_h += tl.sum(grad_out[:, None, :] * x, axis=2)

    tl.store(
        grad_h_ptr + offs_m[:, None] * N + offs_n[None, :],
        grad_h.to(grad_h_ptr.dtype.element_ty),
    )


@triton.jit
def _h_aggregate_backward_walk_kernel(
    grad_out_ptr,
    x_ptr,
    h_ptr,
    grad_x_ptr,
    grad_h_ptr,
    sb,
    C,
    stride_x_s,
    stride_x_n,
    n_blocks,
    N: tl.constexpr,
    N_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Persistent masked walk over the row blocks."""
    for pid_m in range(tle.program_id(0), n_blocks, tl.num_programs(0)):
        _row_block_masked(
            grad_out_ptr,
            x_ptr,
            h_ptr,
            grad_x_ptr,
            grad_h_ptr,
            sb,
            C,
            stride_x_s,
            stride_x_n,
            pid_m,
            N,
            N_PAD,
            BLOCK_M,
            BLOCK_C,
        )


@triton.jit
def _h_aggregate_backward_even_kernel(
    grad_out_ptr,
    x_ptr,
    h_ptr,
    grad_x_ptr,
    grad_h_ptr,
    C,
    stride_x_s,
    stride_x_n,
    n_blocks,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Persistent mask-free walk over the row blocks."""
    for pid_m in range(tle.program_id(0), n_blocks, tl.num_programs(0)):
        _row_block_even(
            grad_out_ptr,
            x_ptr,
            h_ptr,
            grad_x_ptr,
            grad_h_ptr,
            C,
            stride_x_s,
            stride_x_n,
            pid_m,
            N,
            BLOCK_M,
            BLOCK_C,
        )


def _even_config(C, n, sb):
    """Mask-free tile geometry, or ``None`` when the extents are not exact."""
    if n & (n - 1) != 0:
        return None
    # ``C & -C`` is the largest power of two dividing C, so the column tile
    # keeps ``C % BLOCK_C == 0`` while widening toward the lane budget. It
    # widens before any row joins: the per-tile ``grad_h`` reduction pays
    # ``BLOCK_M * n`` rows, and n=8 at C=4096 measured 1169 -> 1116 us from the
    # wider, single-row tile alone.
    block_c = min(_EVEN_TILE_LANES // (2 * n + 1), C & -C)
    block_c = 1 << (block_c.bit_length() - 1)
    if block_c < _EVEN_MIN_BLOCK_C:
        return None
    rows = _EVEN_TILE_LANES // (block_c * (2 * n + 1))
    rows = 1 << (rows.bit_length() - 1)
    # Rows fill what the budget leaves, and the block must divide the row
    # count; ``sb & -sb`` is its largest power-of-two divisor.
    block_m = max(1, min(_EVEN_MAX_BLOCK_M, rows, sb & -sb))
    return block_m, block_c


def fused_h_aggregate_backward(
    grad_output: torch.Tensor,
    x: torch.Tensor,
    h_pre: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gradients of ``fused_h_aggregate_forward`` with respect to ``x`` and ``h_pre``.

    Args:
        grad_output (Tensor): ``[s, b, C]`` gradient of the aggregated output.
        x (Tensor): ``[s, b, n, C]`` stream activations the forward read.
        h_pre (Tensor): ``[s, b, n]`` stream weights the forward read.

    Returns:
        Tuple[Tensor, Tensor]: ``grad_x`` of shape ``[s, b, n, C]`` in ``x``'s
        dtype and ``grad_h`` of shape ``[s, b, n]`` in ``h_pre``'s dtype.
    """
    logger.debug("TRAIN_ASCEND FUSED_H_AGGREGATE_BACKWARD")
    _check_input(grad_output, "grad_output", 3)
    _check_input(x, "x", 4)
    _check_input(h_pre, "h_pre", 3)
    if x.shape[:3] != h_pre.shape:
        raise ValueError(
            "x and h_pre must agree on the (s, b, n) axes, got "
            f"{tuple(x.shape)} and {tuple(h_pre.shape)}"
        )

    s, b, n, C = x.shape
    if grad_output.shape != (s, b, C):
        raise ValueError(
            f"grad_output must have shape {(s, b, C)}, got {tuple(grad_output.shape)}"
        )

    grad_x = x.new_empty((s, b, n, C))
    grad_h = h_pre.new_empty((s, b, n))
    if s == 0 or b == 0 or n == 0:
        return grad_x, grad_h
    if C == 0:
        # The reduction is over an empty axis: zero, not whatever the allocator
        # handed back.
        grad_h.zero_()
        return grad_x, grad_h

    if not x.is_contiguous():
        x = x.contiguous()
    if not h_pre.is_contiguous():
        h_pre = h_pre.contiguous()
    if not grad_output.is_contiguous():
        grad_output = grad_output.contiguous()

    sb = s * b
    device_index = x.device.index
    if device_index is None:
        device_index = torch_device_fn.current_device()
    guard = (
        nullcontext()
        if torch_device_fn.current_device() == device_index
        else torch_device_fn.device(x.device)
    )

    even = _even_config(C, n, sb)
    with guard:
        if even is not None:
            block_m, block_c = even
            _h_aggregate_backward_even_kernel[
                (min(triton.cdiv(sb, block_m), CORE_NUM),)
            ](
                grad_output,
                x,
                h_pre,
                grad_x,
                grad_h,
                C,
                # ``s`` and ``b`` are flattened away, so the row stride is the
                # one between adjacent ``b``, not between adjacent ``s``.
                x.stride(1),
                x.stride(2),
                triton.cdiv(sb, block_m),
                N=n,
                BLOCK_M=block_m,
                BLOCK_C=block_c,
                num_warps=_EVEN_NUM_WARPS,
                num_stages=1,
            )
            return grad_x, grad_h

        n_pad = triton.next_power_of_2(n)
        block_m, block_c, num_warps, num_stages = _config(C, n_pad, sb)
        n_blocks = triton.cdiv(sb, block_m)
        _h_aggregate_backward_walk_kernel[(min(n_blocks, CORE_NUM),)](
            grad_output,
            x,
            h_pre,
            grad_x,
            grad_h,
            sb,
            C,
            x.stride(1),
            x.stride(2),
            n_blocks,
            N=n,
            N_PAD=n_pad,
            BLOCK_M=block_m,
            BLOCK_C=block_c,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return grad_x, grad_h

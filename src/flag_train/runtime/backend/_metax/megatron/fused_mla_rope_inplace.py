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

"""In-place MLA rotary embedding (Triton), matching Megatron-LM
``fused_mla_yarn_rope_apply.py::fused_mla_rope_inplace``.

The trailing ``emb_dim`` values of every (row, head) are rotated in place; the
leading ``nope_dim`` prefix is never touched and the very same tensor object /
storage is returned.

Every logical column offset (including ``nope_dim`` and the rotary sub-index)
is multiplied by the actual last-dim stride of ``t`` before it becomes a
physical address, so non-unit inner stride views rotate the right elements.
"""

import torch
import triton
import triton.language as tl

from flag_train.runtime import torch_device_fn

__all__ = ["fused_mla_rope_inplace"]

# position-source selectors (constexpr kernel specialisations)
_POS_NATIVE_DENSE = 0  # SBHD: table row == sequence index
_POS_NATIVE_PACKED = 1  # THD + cu_seqlens_q: context-parallel remap
_POS_EXPLICIT = 2  # position_ids given: packed row -> table index


@triton.jit
def _mla_rope_kernel(
    t_ptr,
    cos_ptr,
    sin_ptr,
    pos_ptr,
    cu_ptr,
    OFF,  # nope_dim * inner stride
    INNER,  # t.stride(-1)
    DIV,  # batch (dense) or 1 (packed)
    ROW0,
    ROW1,
    HSTRIDE,
    NH,  # number of heads
    COS_C0,
    COS_C1,
    SIN_C0,
    SIN_C1,
    CP_RANK,
    CP_SIZE,
    NTAB,
    M: tl.constexpr,
    BH: tl.constexpr,
    REMOVE: tl.constexpr,
    POS_MODE: tl.constexpr,
    INVERSE: tl.constexpr,
    BACKWARD: tl.constexpr,
    LONG: tl.constexpr,
):
    r = tl.program_id(0)
    h0 = tl.program_id(1) * BH

    # row index -> (outer, inner) multipliers; packed layout has DIV == 1
    s = r // DIV
    b = r - s * DIV
    base = s * ROW0 + b * ROW1 + OFF
    if LONG:
        base = base.to(tl.int64)

    # position row of the cos/sin table
    if POS_MODE == 2:
        # position_ids is indexed by the flat row of its own layout
        p = tl.load(pos_ptr + r)
    elif POS_MODE == 1:
        pos = r
        # ends[i] = cu_seqlens_q[i] // cp_size; locate the sequence holding pos
        seq = pos - pos
        for i in range(1, NTAB):
            e = tl.load(cu_ptr + i) // CP_SIZE
            seq += tl.where(e <= pos, 1, 0)
        seq = tl.minimum(seq, NTAB - 2)
        start = tl.load(cu_ptr + seq) // CP_SIZE
        end = tl.load(cu_ptr + seq + 1) // CP_SIZE
        local = pos - start
        length = end - start
        half = length // 2
        p = tl.where(
            local < half,
            local + (CP_RANK * length) // 2,
            local - half + ((2 * CP_SIZE - CP_RANK - 1) * length) // 2,
        )
        last = tl.load(cu_ptr + (NTAB - 1)) // CP_SIZE
        p = tl.where(pos >= last, 0, p)
    else:
        p = s

    hp = h0 + tl.arange(0, BH)
    j = tl.arange(0, M // 2)
    hm = hp < NH

    hoff = base + hp[:, None] * HSTRIDE
    mask = hm[:, None]

    # read side: half-blocks only for the rotation gradient, interleaved else
    if BACKWARD and not REMOVE:
        rx = hoff + j[None, :] * INNER
        ry = hoff + (j + (M // 2))[None, :] * INNER
    else:
        rx = hoff + (2 * j)[None, :] * INNER
        ry = hoff + (2 * j + 1)[None, :] * INNER
    # write side: interleaved when remove_interleaving or backward
    if REMOVE or BACKWARD:
        wx = hoff + (2 * j)[None, :] * INNER
        wy = hoff + (2 * j + 1)[None, :] * INNER
    else:
        wx = hoff + j[None, :] * INNER
        wy = hoff + (j + (M // 2))[None, :] * INNER

    x = tl.load(t_ptr + rx, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(t_ptr + ry, mask=mask, other=0.0).to(tl.float32)

    cl = tl.load(cos_ptr + p * COS_C0 + j * COS_C1).to(tl.float32)
    ch = tl.load(cos_ptr + p * COS_C0 + (j + (M // 2)) * COS_C1).to(tl.float32)
    sl = tl.load(sin_ptr + p * SIN_C0 + j * SIN_C1).to(tl.float32)
    sh = tl.load(sin_ptr + p * SIN_C0 + (j + (M // 2)) * SIN_C1).to(tl.float32)
    if INVERSE:
        sl = -sl
        sh = -sh

    if BACKWARD:
        left = x * cl + y * sh
        right = -x * sl + y * ch
    else:
        left = x * cl - y * sl
        right = y * ch + x * sh

    otype = t_ptr.dtype.element_ty
    if not REMOVE:
        # the old and new element orders overlap on the same storage
        tl.debug_barrier()
    tl.store(t_ptr + wx, left.to(otype), mask=mask)
    tl.store(t_ptr + wy, right.to(otype), mask=mask)


def _rotate(
    t,
    cos,
    sin,
    nope_dim,
    emb_dim,
    cu_seqlens_q,
    cp_rank,
    cp_size,
    inverse,
    remove_interleaving,
    position_ids,
    backward=False,
):
    if t.numel() == 0:
        return t
    shape = t.shape
    strides = t.stride()
    heads = shape[-2]
    inner = strides[-1]
    if len(shape) == 4:
        rows = shape[0] * shape[1]
        div = shape[1]
        row0, row1, hstride = strides[0], strides[1], strides[2]
    else:
        rows = shape[0]
        div = 1
        row0, row1, hstride = strides[0], 0, strides[1]

    use_pos = position_ids is not None
    use_cu = cu_seqlens_q is not None and not use_pos
    if use_pos:
        pos_mode = _POS_EXPLICIT
        positions = (
            position_ids if position_ids.is_contiguous() else position_ids.contiguous()
        )
        cu = t
        ntab = 1
    elif use_cu:
        pos_mode = _POS_NATIVE_PACKED
        positions = t
        cu = cu_seqlens_q if cu_seqlens_q.is_contiguous() else cu_seqlens_q.contiguous()
        ntab = cu.numel()
    else:
        pos_mode = _POS_NATIVE_DENSE
        positions = t
        cu = t
        ntab = 1

    bh = 1 << (heads - 1).bit_length()
    if bh > 8:
        bh = 8
    hchunks = (heads + bh - 1) // bh
    tile = bh * emb_dim
    num_warps = 1 if tile <= 64 else (2 if tile <= 128 else 4)

    with torch_device_fn.device(t.device):
        _mla_rope_kernel[(rows, hchunks)](
            t,
            cos,
            sin,
            positions,
            cu,
            nope_dim * inner,
            inner,
            div,
            row0,
            row1,
            hstride,
            heads,
            cos.stride(0),
            cos.stride(-1),
            sin.stride(0),
            sin.stride(-1),
            cp_rank,
            cp_size,
            ntab,
            emb_dim,
            bh,
            bool(remove_interleaving),
            pos_mode,
            bool(inverse),
            backward,
            t.numel() >= (1 << 31),
            num_warps=num_warps,
            num_stages=1,
        )
    return t


class _MLARope(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        t,
        cos,
        sin,
        nope_dim,
        emb_dim,
        cu_seqlens_q,
        cp_rank,
        cp_size,
        inverse,
        remove_interleaving,
        position_ids,
    ):
        ctx.save_for_backward(cos, sin, position_ids)
        ctx.rotation = (
            nope_dim,
            emb_dim,
            cu_seqlens_q,
            cp_rank,
            cp_size,
            inverse,
            remove_interleaving,
        )
        return _rotate(t, cos, sin, *ctx.rotation, position_ids)

    @staticmethod
    def backward(ctx, grad):
        cos, sin, position_ids = ctx.saved_tensors
        grad = grad.clone(memory_format=torch.contiguous_format)
        return (
            _rotate(grad, cos, sin, *ctx.rotation, position_ids, backward=True),
            *([None] * 10),
        )


def fused_mla_rope_inplace(
    t,
    cos,
    sin,
    nope_dim,
    emb_dim,
    cu_seqlens_q=None,
    cp_rank=0,
    cp_size=1,
    rotary_interleaved=False,
    inverse=False,
    remove_interleaving=False,
    position_ids=None,
):
    if rotary_interleaved:
        raise ValueError("The native entry point requires rotary_interleaved=False")
    args = (
        t,
        cos,
        sin,
        nope_dim,
        emb_dim,
        cu_seqlens_q,
        cp_rank,
        cp_size,
        inverse,
        remove_interleaving,
        position_ids,
    )
    if torch.is_grad_enabled() and t.requires_grad:
        return _MLARope.apply(*args)
    return _rotate(*args)

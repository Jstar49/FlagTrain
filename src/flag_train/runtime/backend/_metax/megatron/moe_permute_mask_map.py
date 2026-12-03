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

"""Triton implementation of TransformerEngine's moe_permute_mask_map forward.

Two-launch architecture (launch count derived only from work, no SM assumptions):
  * ``_moe_count_kernel``: per token-block, per-expert active-route counts into a
    small int32 buffer shaped (num_blocks, EP).
  * ``_moe_map_kernel``: same token blocking; each program rebuilds the global
    per-expert base offsets from the partial-count buffer, then writes the
    row_id_map, the gathered probabilities and the gathered activation rows it
    owns.
All ordering bookkeeping is integer; payload values are only loaded and stored
in their native dtype so bf16/fp16 results are bit-identical to the reference.
The descending destination order required by row_id_map is obtained by iterating
experts in descending id order, since per-expert destination ranges are
increasing in the expert id.

Empty-work fast path (zero tokens OR zero hidden width): the public contract
returns an independent clone of ``inp`` (exact shape), an int32 row map of shape
(0, 2E+1) and an empty probability tensor.  It is checked before any launch.
"""

import torch
import triton
import triton.language as tl

from flag_train.runtime import torch_device_fn

__all__ = ["moe_permute_mask_map"]

_BLOCK_T = 64
_MAX_BLOCK_H = 256


def _pow2(n):
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


@triton.jit
def _moe_count_kernel(
    routing_ptr,  # int32 [T, E] (active iff != 0)
    part_ptr,  # int32 [num_blocks, EP]
    T,
    E: tl.constexpr,
    EP: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    tm = t < T
    er = tl.arange(0, EP)
    cnts = tl.zeros([EP], dtype=tl.int32)
    for e in tl.static_range(E):
        r = tl.load(routing_ptr + t * E + e, mask=tm, other=0)
        c = tl.sum((r != 0).to(tl.int32), axis=0)
        cnts = tl.where(er == e, c, cnts)
    tl.store(part_ptr + pid * EP + er, cnts)


@triton.jit
def _moe_map_kernel(
    routing_ptr,  # int32 [T, E]
    probs_ptr,  # [T, E] or dummy
    pad_ptr,  # int32 [E] or dummy
    inp_ptr,  # [T, H]
    row_ptr,  # int32 [T, 2E+1]
    perm_ptr,  # [N, H]
    pprob_ptr,  # [N] or dummy
    part_ptr,  # int32 [num_blocks, EP]
    T,
    N,
    H,
    E: tl.constexpr,
    EP: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_NB: tl.constexpr,
    HAS_PAD: tl.constexpr,
    HAS_PROBS: tl.constexpr,
):
    pid = tl.program_id(0)
    nb = tl.cdiv(T, BLOCK_T)

    er = tl.arange(0, EP)
    bidx = tl.arange(0, BLOCK_NB)
    ptile = tl.load(
        part_ptr + er[:, None] + bidx[None, :] * EP,
        mask=(er[:, None] < E) & (bidx[None, :] < nb),
        other=0,
    )
    totvec = tl.sum(ptile, axis=1)
    privec = tl.sum(tl.where(bidx[None, :] < pid, ptile, 0), axis=1)
    basevec = tl.cumsum(totvec, axis=0) - totvec

    t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    tm = t < T
    t64 = t.to(tl.int64)
    W: tl.constexpr = 2 * E + 1
    rowp = row_ptr + t * W
    slot = tl.zeros([BLOCK_T], dtype=tl.int32)

    for idx in tl.static_range(E):
        e = E - 1 - idx
        base_e = tl.sum(tl.where(er == e, basevec, 0), axis=0)
        pri_e = tl.sum(tl.where(er == e, privec, 0), axis=0)

        r = tl.load(routing_ptr + t * E + e, mask=tm, other=0)
        act = (r != 0).to(tl.int32)
        rank = tl.cumsum(act, axis=0) - act
        d = base_e + pri_e + rank
        val = (act != 0) & (d < N)
        vi = val.to(tl.int32)

        tl.store(rowp + slot, d, mask=val)
        tl.store(rowp + E + slot, tl.full([BLOCK_T], e, tl.int32), mask=val)

        if HAS_PAD:
            pad_e = tl.load(pad_ptr + e).to(tl.int32)
        else:
            pad_e = 0
        dst = d + pad_e
        w = val & (dst < N)

        if HAS_PROBS:
            p_e = tl.load(probs_ptr + t * E + e, mask=tm, other=0)
            tl.store(pprob_ptr + dst, p_e, mask=w)

        d64 = dst.to(tl.int64)
        for h0 in range(0, H, BLOCK_H):
            ch = h0 + tl.arange(0, BLOCK_H)
            cm = ch < H
            v = tl.load(
                inp_ptr + t64[:, None] * H + ch[None, :],
                mask=tm[:, None] & cm[None, :],
                other=0,
            )
            if HAS_PROBS:
                v = tl.where(p_e[:, None] != 0, v, 0)
            tl.store(
                perm_ptr + d64[:, None] * H + ch[None, :],
                v,
                mask=w[:, None] & cm[None, :],
            )

        slot += vi

    tl.store(row_ptr + t * W + 2 * E, slot, mask=tm)


def _run_contiguous(inp, routing_map, num_out_tokens, probs, pad_offsets):
    T = inp.shape[0]
    H = inp.shape[1]
    E = routing_map.shape[1]
    N = int(num_out_tokens)
    has_probs = probs is not None
    has_pad = pad_offsets is not None

    if inp.numel() == 0:
        return (
            inp.clone(),
            inp.new_empty((0, 2 * E + 1), dtype=torch.int32),
            inp.new_empty(0, dtype=probs.dtype if has_probs else torch.float32),
        )

    permuted = inp.new_zeros((N, H))
    if has_probs:
        permuted_probs = probs.new_zeros((N,))
    else:
        permuted_probs = inp.new_empty((0,), dtype=torch.float32)
    row_id_map = inp.new_empty((T, 2 * E + 1), dtype=torch.int32)

    BLOCK_T = _BLOCK_T
    nb = (T + BLOCK_T - 1) // BLOCK_T
    BLOCK_NB = _pow2(nb)
    EP = _pow2(E)
    BLOCK_H = min(_pow2(H), _MAX_BLOCK_H)

    part = inp.new_empty((nb * EP,), dtype=torch.int32)
    _moe_count_kernel[(nb,)](
        routing_map,
        part,
        T,
        E,
        EP,
        BLOCK_T,
    )
    _moe_map_kernel[(nb,)](
        routing_map,
        probs if has_probs else routing_map,
        pad_offsets if has_pad else routing_map,
        inp,
        row_id_map,
        permuted,
        permuted_probs if has_probs else inp,
        part,
        T,
        N,
        H,
        E,
        EP,
        BLOCK_T,
        BLOCK_H,
        BLOCK_NB,
        has_pad,
        has_probs,
    )
    return permuted, row_id_map, permuted_probs


def moe_permute_mask_map(
    inp, routing_map, num_out_tokens, probs=None, pad_offsets=None
):
    with torch_device_fn.device(inp.device):
        return _run_contiguous(
            inp.contiguous(),
            routing_map.contiguous(),
            num_out_tokens,
            None if probs is None else probs.contiguous(),
            None if pad_offsets is None else pad_offsets.contiguous(),
        )

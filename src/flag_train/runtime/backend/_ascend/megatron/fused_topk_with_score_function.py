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

"""Fused top-k routing with score function (Ascend Triton implementation).

Self-contained implementation of the pinned TransformerEngine router forward
path: probability computation (softmax / sigmoid / sqrtsoftplus), optional
expert bias that only participates in selection, optional grouped routing,
pinned native tie-breaking order, and the two routing-map formats
(boolean bytemap / LSB-first packed bitmap_u8).

All score, selection, normalization and packing arithmetic runs in FP32 on
device inside a single Triton kernel; `probs` is cast back to the input dtype
at the final store.
"""

import torch
import triton
import triton.language as tl

from flag_train.runtime import torch_device_fn

__all__ = ["fused_topk_with_score_function"]

_BIG = tl.constexpr(1073741824)
_EPS = tl.constexpr(1e-20)

# argument below which the log1p Taylor series is used (error ~ y^5/5)
_L1P_T = tl.constexpr(0.0625)

_PLANS = {}

_SF_IDS = {
    "softmax": 0,
    "sigmoid": 1,
    "sqrtsoftplus": 2,
}

_FORMAT_IDS = {
    None: 0,
    0: 0,
    False: 0,
    "bytemap": 0,
    1: 1,
    True: 1,
    "bitmap_u8": 1,
    "bitmap": 1,
}


@triton.jit
def _log1p_stable(y):
    """log1p for y >= 0 without libdevice.log1p (unavailable on this target).

    For small y the naive `log(1 + y)` collapses to 0.0 (the information below
    the 1.0 ulp is lost), which destroys the ordering of saturated softplus
    tails.  A 4-term Taylor series keeps full relative accuracy for y < 0.0625;
    above the cut-over `log(1 + y)` already has <2e-6 relative error.
    """
    ser = y - (y * y) * (0.5 - y * (0.3333333333333333 - y * 0.25))
    return tl.where(y < _L1P_T, ser, tl.log(1.0 + y))


@triton.jit
def _tie_prio(index, WIDTH: tl.constexpr, BITREV: tl.constexpr):
    if BITREV:
        lane = index & 31
        rev = (
            ((lane & 1) << 4)
            | ((lane & 2) << 2)
            | (lane & 4)
            | ((lane & 8) >> 2)
            | ((lane & 16) >> 4)
        )
        return rev * ((WIDTH + 31) // 32) + (index >> 5)
    return index


@triton.jit
def _router_kernel(
    logits_ptr,
    bias_ptr,
    probs_ptr,
    map_ptr,
    num_tokens,
    num_experts,
    SCALE: tl.constexpr,
    SCORE_FN: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    IS_BITMAP: tl.constexpr,
    BITREV: tl.constexpr,
    PRE_SM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    GROUP_TOPK: tl.constexpr,
    KG: tl.constexpr,
    BLOCK_G: tl.constexpr,
    TOPK: tl.constexpr,
    NB: tl.constexpr,
    GS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    e_off = tl.arange(0, BLOCK_E)
    rmask = rows < num_tokens
    emask = e_off < num_experts
    mask = rmask[:, None] & emask[None, :]
    offs = rows[:, None].to(tl.int64) * num_experts + e_off[None, :]

    neg_inf = -float("inf")
    x = tl.load(logits_ptr + offs, mask=mask, other=neg_inf).to(tl.float32)

    # ---- selection priority for equal scores ----
    # native naive path: bit-reversed warp lane order, then index within the lane
    # native radix path: ascending indices for boundary ties
    prio = _tie_prio(e_off, BLOCK_E, BITREV)

    # ---- score computation (fp32) ----
    if SCORE_FN == 0:
        if PRE_SM:
            mx = tl.max(x, 1)
            ex = tl.exp(x - mx[:, None])
            s0 = ex / tl.sum(ex, 1)[:, None]
        else:
            s0 = x
        key = s0
    elif SCORE_FN == 1:
        s0 = tl.sigmoid(x)
        key = s0
    else:
        sp = tl.maximum(x, 0.0) + _log1p_stable(tl.exp(-tl.abs(x)))
        s0 = tl.sqrt(sp)
        key = s0

    if HAS_BIAS:
        b = tl.load(bias_ptr + e_off, mask=emask, other=0.0).to(tl.float32)
        key = key + b[None, :]
        if SCORE_FN == 2:
            s0 = key - b[None, :]

    key = tl.where(emask[None, :], key, neg_inf)

    # ---- optional grouped routing ----
    if NUM_GROUPS > 0 and GROUP_TOPK > 0:
        g_off = tl.arange(0, BLOCK_G)
        g_prio = _tie_prio(g_off, BLOCK_G, BITREV)
        ge = e_off // GS
        gs = tl.zeros((BLOCK_T, BLOCK_G), tl.float32)
        for g in range(NUM_GROUPS):
            gval = tl.where(ge[None, :] == g, key, neg_inf)
            add = tl.zeros((BLOCK_T,), tl.float32)
            for _ in range(KG):
                mv = tl.max(gval, 1)
                gi = tl.min(tl.where(gval == mv[:, None], prio[None, :], _BIG), 1)
                add = add + mv
                gval = tl.where(prio[None, :] == gi[:, None], neg_inf, gval)
            gs = gs + tl.where(g_off[None, :] == g, add[:, None], 0.0)

        gsel = tl.where(g_off[None, :] < NUM_GROUPS, gs, neg_inf)
        keep_e = tl.zeros((BLOCK_T, BLOCK_E), tl.int1)
        for _ in range(GROUP_TOPK):
            mv = tl.max(gsel, 1)
            gi = tl.min(tl.where(gsel == mv[:, None], g_prio[None, :], _BIG), 1)
            hitg = g_prio[None, :] == gi[:, None]
            selected_group = tl.min(tl.where(hitg, g_off[None, :], _BIG), 1)
            keep_e = keep_e | (ge[None, :] == selected_group[:, None])
            gsel = tl.where(hitg, neg_inf, gsel)
        key = tl.where(keep_e, key, neg_inf)

    # ---- top-k selection (max then native tie priority) ----
    sel = tl.zeros((BLOCK_T, BLOCK_E), tl.int1)
    for _ in range(TOPK):
        mv = tl.max(key, 1)
        idx = tl.min(tl.where(key == mv[:, None], prio[None, :], _BIG), 1)
        hit = (prio[None, :] == idx[:, None]) & emask[None, :]
        sel = sel | hit
        key = tl.where(hit, neg_inf, key)

    # ---- probability values ----
    if SCORE_FN == 0:
        if PRE_SM:
            val = tl.where(sel, s0, 0.0) * SCALE
        else:
            mI = tl.max(tl.where(sel, x, neg_inf), 1)
            exx = tl.where(sel, tl.exp(x - mI[:, None]), 0.0)
            sI = tl.sum(exx, 1)
            val = exx / sI[:, None] * SCALE
    else:
        if TOPK > 1:
            n = tl.sum(tl.where(sel, s0, 0.0), 1)
            val = tl.where(sel, s0 / (n[:, None] + _EPS), 0.0) * SCALE
        else:
            val = tl.where(sel, s0, 0.0) * SCALE

    out_ty = probs_ptr.dtype.element_ty
    tl.store(probs_ptr + offs, val.to(out_ty), mask=mask)

    # ---- routing map ----
    if IS_BITMAP:
        sel3 = tl.reshape(sel, (BLOCK_T, BLOCK_E // 8, 8))
        bits = (1 << tl.arange(0, 8))[None, None, :]
        packed = tl.sum(tl.where(sel3, bits, 0), 2)
        bidx = tl.arange(0, BLOCK_E // 8)
        bmask = rmask[:, None] & (bidx[None, :] < NB)
        tl.store(
            map_ptr + rows[:, None].to(tl.int64) * NB + bidx[None, :],
            packed.to(tl.uint8),
            mask=bmask,
        )
    else:
        tl.store(map_ptr + offs, sel.to(tl.uint8), mask=mask)


def _next_pow2(n):
    p = 1
    while p < n:
        p *= 2
    return p


def _score_id(score_function):
    if score_function is None:
        return 0
    for cand in (
        score_function,
        getattr(score_function, "value", None),
        getattr(score_function, "name", None),
    ):
        if cand is None:
            continue
        if isinstance(cand, bool):
            continue
        sf = _SF_IDS.get(cand)
        if sf is not None:
            return sf
        if isinstance(cand, int):
            if 0 <= cand <= 2:
                return cand
            continue
        name = str(cand).lower().replace("_", "").replace("-", "").replace(" ", "")
        for k, v in _SF_IDS.items():
            if name.endswith(k):
                return v
    raise ValueError(f"unsupported score_function: {score_function}")


def _format_id(routing_map_format):
    if routing_map_format is None:
        return 0
    fmt = routing_map_format
    for cand in (fmt, getattr(fmt, "value", None), getattr(fmt, "name", None)):
        if cand is None:
            continue
        if isinstance(cand, str):
            name = cand.lower().replace("-", "_").replace(" ", "")
            if name in _FORMAT_IDS:
                return _FORMAT_IDS[name]
            continue
        if isinstance(cand, (bool, int)) and cand in _FORMAT_IDS:
            return _FORMAT_IDS[cand]
    raise ValueError(f"Unsupported routing map format: {routing_map_format}")


def _build_plan(num_experts, groups):
    block_e = max(8, _next_pow2(num_experts))
    if block_e <= 16:
        block_t = 8
    elif block_e <= 64:
        block_t = 4
    elif block_e <= 256:
        block_t = 2
    else:
        block_t = 1
    return block_t, block_e, _next_pow2(max(groups, 1)), (num_experts + 7) // 8


def fused_topk_with_score_function(
    logits,
    topk,
    use_pre_softmax,
    num_groups,
    group_topk,
    scaling_factor,
    score_function,
    expert_bias,
    routing_map_format="bytemap",
):
    shape = logits.shape
    if len(shape) == 2:
        x = logits
        num_tokens = shape[0]
        num_experts = shape[1]
    else:
        num_experts = shape[-1]
        x = logits.reshape(-1, num_experts)
        num_tokens = x.shape[0]

    is_bitmap = _format_id(routing_map_format) == 1
    sf = _score_id(score_function)
    has_bias = expert_bias is not None
    if has_bias and (
        sf == 0
        or expert_bias.shape != (num_experts,)
        or expert_bias.device != logits.device
        or expert_bias.dtype != torch.float32
        or not expert_bias.is_contiguous()
    ):
        raise ValueError(
            "Expert bias requires sigmoid or sqrtsoftplus and a contiguous FP32 "
            "vector on the input device"
        )

    groups = int(num_groups or 0)
    selected_groups = int(group_topk or 0)
    k = int(topk)
    if not 0 < k <= num_experts:
        raise ValueError("topk must be positive and cannot exceed num_experts")
    if selected_groups > 0:
        if not (
            0 < selected_groups <= groups <= num_experts
            and num_experts % groups == 0
            and k % selected_groups == 0
            and k <= (num_experts // groups) * selected_groups
        ):
            raise ValueError("Invalid expert grouping and group topk")
    else:
        groups = selected_groups = 0

    ckey = (num_experts, groups)
    plan = _PLANS.get(ckey)
    if plan is None:
        plan = _build_plan(num_experts, groups)
        _PLANS[ckey] = plan
    block_t, block_e, block_g, nb = plan
    if sf == _SF_IDS["sqrtsoftplus"]:
        # Multi-row sqrtsoftplus selection can emit empty rows on CANN 9.0.
        block_t = 1

    scale = 1.0 if scaling_factor is None else float(scaling_factor)
    gs = (num_experts // groups) if groups > 0 else num_experts
    kg = (k // selected_groups) if selected_groups > 0 else k
    pre_sm = bool(use_pre_softmax)
    bitrev = k < 16 or num_experts > 8160

    device = x.device
    probs = torch.empty_like(x)
    if is_bitmap:
        rmap = torch.empty((num_tokens, nb), dtype=torch.uint8, device=device)
    else:
        rmap = torch.empty((num_tokens, num_experts), dtype=torch.uint8, device=device)

    if num_tokens:
        grid = ((num_tokens + block_t - 1) // block_t,)
        with torch_device_fn.device(device):
            _router_kernel[grid](
                x,
                expert_bias if has_bias else x,
                probs,
                rmap,
                num_tokens,
                num_experts,
                scale,
                sf,
                has_bias,
                is_bitmap,
                bitrev,
                pre_sm,
                groups,
                selected_groups,
                kg,
                block_g,
                k,
                nb,
                gs,
                block_t,
                block_e,
            )

    if len(shape) != 2:
        probs = probs.view(shape)
        rmap = rmap.view(shape[:-1] + ((nb,) if is_bitmap else (num_experts,)))
    if not is_bitmap:
        rmap = rmap.view(torch.bool)
    return probs, rmap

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

"""Fused DSA indexer loss (forward) implemented with Triton kernels.

Two routes sharing the same math and the same finalize kernel:
  * row kernel (Sk <= 65536): per (batch, query-row block) computes the FP32
    index scores in a single tile over the full key axis, the top-k key
    selection in the reference's order (descending score, ties by ascending key
    index), then evaluates the teacher attention distribution and the per-row
    KL divergence;
  * wide kernel (Sk > 65536): identical math, but the key axis is streamed in
    BLOCK_T-wide key blocks so no program materializes an [BLOCK_S, Sk] tile.
    Per-row softmax statistics (index log-sum-exp, per-teacher-head
    log-sum-exp) are accumulated online, and the upper part of the top-k list is
    produced by successive "next best" key-block sweeps (the running winner is
    compared with a strict greater-than so ties keep the earliest key index).
  * finalize kernel: sums the per-row partials, applies the valid-row gate,
    loss_coeff and the mean / per-token denominator.
"""

import torch
import triton
import triton.language as tl

from flag_train.runtime import torch_device_fn

__all__ = ["fused_dsa_indexer_loss"]

_NEG_INF = tl.constexpr(float("-inf"))
_TINY = tl.constexpr(1e-10)

# next_power_of_2(Sk) * BLOCK_S must stay below the compiler's 1048576-element
# tile limit for the single-tile row kernel, i.e. Sk <= 65536 with BLOCK_S = 16.
_WIDE_SK_THRESHOLD = 65536


@triton.jit
def _dsa_row_kernel(
    q_ptr,
    w_ptr,
    k_ptr,
    tq_ptr,
    tk_ptr,
    mask_ptr,
    lse_ptr,
    vs_ptr,
    ve_ptr,
    kp_ptr,
    topk_ptr,
    part_ptr,
    Sq,
    Sk,
    Di,
    Dh,
    K,
    s_q_s,
    s_q_b,
    s_q_h,
    s_q_d,
    s_w_s,
    s_w_b,
    s_w_h,
    s_k_t,
    s_k_b,
    s_k_d,
    s_tq_s,
    s_tq_b,
    s_tq_h,
    s_tq_d,
    s_tk_t,
    s_tk_b,
    s_tk_h,
    s_tk_d,
    s_m_b,
    s_m_s,
    s_m_t,
    s_l_b,
    s_l_h,
    s_l_s,
    s_vs_s,
    s_ve_s,
    s_kp_t,
    s_o_b,
    s_o_s,
    s_o_t,
    scale,
    scale_ptr,
    I: tl.constexpr,
    H: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_DI: tl.constexpr,
    BLOCK_DH: tl.constexpr,
    USE_RELU: tl.constexpr,
    HAS_MASK: tl.constexpr,
    VARLEN: tl.constexpr,
    HAS_KEYPOS: tl.constexpr,
    HAS_LSE: tl.constexpr,
    TK_HEAD: tl.constexpr,
    SPARSE: tl.constexpr,
    SCALE_IS_PTR: tl.constexpr,
):
    pid_s = tl.program_id(0)
    bidx = tl.program_id(1)

    if SCALE_IS_PTR:
        scale = tl.load(scale_ptr)

    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    ms = offs_s < Sq
    cols = tl.arange(0, BLOCK_T)
    mt = cols < Sk

    # ---------------- index scores ----------------
    score = tl.zeros([BLOCK_S, BLOCK_T], dtype=tl.float32)
    for h in tl.static_range(I):
        acc = tl.zeros([BLOCK_S, BLOCK_T], dtype=tl.float32)
        for d0 in range(0, Di, BLOCK_DI):
            offs_d = d0 + tl.arange(0, BLOCK_DI)
            md = offs_d < Di
            qv = tl.load(
                q_ptr
                + offs_s[:, None] * s_q_s
                + bidx * s_q_b
                + h * s_q_h
                + offs_d[None, :] * s_q_d,
                mask=ms[:, None] & md[None, :],
                other=0.0,
            ).to(tl.float32)
            kv = tl.load(
                k_ptr + cols[:, None] * s_k_t + bidx * s_k_b + offs_d[None, :] * s_k_d,
                mask=mt[:, None] & md[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.dot(qv, tl.trans(kv), input_precision="ieee")
        if USE_RELU:
            acc = tl.maximum(acc, 0.0)
        wv = tl.load(
            w_ptr + offs_s * s_w_s + bidx * s_w_b + h * s_w_h, mask=ms, other=0.0
        ).to(tl.float32)
        score = score + acc * wv[:, None]

    # ---------------- additive teacher mask tile ----------------
    if HAS_MASK:
        mv = tl.load(
            mask_ptr + bidx * s_m_b + offs_s[:, None] * s_m_s + cols[None, :] * s_m_t,
            mask=ms[:, None] & mt[None, :],
            other=0.0,
        )
    else:
        mv = tl.zeros([BLOCK_S, BLOCK_T], dtype=tl.float32)

    # ---------------- key validity / top-k scores ----------------
    alltrue = tl.full([BLOCK_S, BLOCK_T], 1, dtype=tl.int1)
    if VARLEN:
        vstart = tl.load(vs_ptr + offs_s * s_vs_s, mask=ms, other=0)
        vend = tl.load(ve_ptr + offs_s * s_ve_s, mask=ms, other=0)
        if HAS_KEYPOS:
            kp = tl.load(kp_ptr + cols * s_kp_t, mask=mt, other=0)
        else:
            kp = cols
        vmask = (
            mt[None, :]
            & (kp[None, :] >= vstart[:, None])
            & (kp[None, :] < vend[:, None])
        )
        valid = alltrue & vmask
        score_t = tl.where(vmask, score, _NEG_INF)
    else:
        if HAS_MASK:
            valid = alltrue & mt[None, :] & (tl.abs(mv) < float("inf"))
            score_t = tl.where(valid, score + mv, _NEG_INF)
        else:
            # Megatron applies the implicit causal mask to KL, after selecting
            # the indices. An explicit additive mask also affects selection.
            valid = mt[None, :] & (cols[None, :] <= offs_s[:, None])
            score_t = score
    score_t = tl.where(mt[None, :], score_t, _NEG_INF)

    # ---------------- top-k selection in the reference's order ----------------
    # Descending by score, ties broken by ascending key index. Unfilled slots
    # (value == -inf) are emitted as -1.
    cand = score_t
    if SPARSE:
        selacc = tl.zeros([BLOCK_S, BLOCK_T], dtype=tl.float32)
    for j in range(0, K):
        v, ij = tl.max(
            cand, axis=1, return_indices=True, return_indices_tie_break_left=True
        )
        cand = tl.where(cols[None, :] == ij[:, None], _NEG_INF, cand)
        if SPARSE:
            selacc = tl.where(cols[None, :] == ij[:, None], 1.0, selacc)
        tl.store(
            topk_ptr + bidx * s_o_b + offs_s * s_o_s + j * s_o_t,
            tl.where(v == _NEG_INF, -1, ij).to(tl.int64),
            mask=ms,
        )

    # ---------------- KL support ----------------
    if HAS_MASK:
        score_kl = score_t + mv
    else:
        score_kl = score_t
    if SPARSE:
        valid = valid & (selacc > 0.5)

    live = tl.max(tl.where(valid, 1.0, 0.0), axis=1) > 0.0

    s_safe = tl.where(valid, score_kl, _NEG_INF)
    mx = tl.max(s_safe, axis=1)
    mx_safe = tl.where(mx > _NEG_INF, mx, 0.0)
    zq = tl.sum(tl.exp(s_safe - mx_safe[:, None]), axis=1)
    logzq = mx_safe + tl.log(zq)
    index_logp = tl.where(valid, score_kl - logzq[:, None], 0.0)

    # ---------------- teacher probabilities ----------------
    praw = tl.zeros([BLOCK_S, BLOCK_T], dtype=tl.float32)
    if HAS_LSE:
        max_log_mass = tl.full([BLOCK_S], _NEG_INF, tl.float32)
    for h in tl.static_range(H):
        t = tl.zeros([BLOCK_S, BLOCK_T], dtype=tl.float32)
        for d0 in range(0, Dh, BLOCK_DH):
            offs_d = d0 + tl.arange(0, BLOCK_DH)
            md = offs_d < Dh
            qv = tl.load(
                tq_ptr
                + offs_s[:, None] * s_tq_s
                + bidx * s_tq_b
                + h * s_tq_h
                + offs_d[None, :] * s_tq_d,
                mask=ms[:, None] & md[None, :],
                other=0.0,
            ).to(tl.float32)
            if TK_HEAD:
                kv = tl.load(
                    tk_ptr
                    + cols[:, None] * s_tk_t
                    + bidx * s_tk_b
                    + h * s_tk_h
                    + offs_d[None, :] * s_tk_d,
                    mask=mt[:, None] & md[None, :],
                    other=0.0,
                ).to(tl.float32)
            else:
                kv = tl.load(
                    tk_ptr
                    + cols[:, None] * s_tk_t
                    + bidx * s_tk_b
                    + offs_d[None, :] * s_tk_d,
                    mask=mt[:, None] & md[None, :],
                    other=0.0,
                ).to(tl.float32)
            t += tl.dot(qv, tl.trans(kv), input_precision="ieee")
        t = t * scale
        if HAS_MASK and not VARLEN:
            t = t + mv
        t_safe = tl.where(valid, t, _NEG_INF)
        mrow = tl.max(t_safe, axis=1)
        mrow_safe = tl.where(mrow > _NEG_INF, mrow, 0.0)
        z = tl.sum(tl.exp(t_safe - mrow_safe[:, None]), axis=1)
        lse = mrow_safe + tl.log(z)
        lse_use = tl.where(live, lse, 0.0)
        ph = tl.exp(t_safe - lse_use[:, None]) * tl.where(valid, 1.0, 0.0)
        if HAS_LSE:
            ext = tl.load(
                lse_ptr + bidx * s_l_b + h * s_l_h + offs_s * s_l_s,
                mask=ms,
                other=0.0,
            )
            diff = ext - lse
            sp = tl.maximum(diff, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(diff)))
            # A common log shift across heads cancels in the final normalization.
            log_mass = tl.where(live, -sp, _NEG_INF)
            new_max = tl.maximum(max_log_mass, log_mass)
            shift = tl.where(new_max > _NEG_INF, new_max, 0.0)
            praw = praw * tl.exp(max_log_mass - shift)[:, None]
            ph = ph * tl.exp(log_mass - shift)[:, None]
            max_log_mass = new_max
        praw = praw + ph

    mass = tl.sum(praw, axis=1)
    if HAS_LSE:
        denom_p = tl.where(mass > 0.0, mass, 1.0)
    else:
        denom_p = tl.maximum(mass, _TINY)
    p = praw / denom_p[:, None]
    lp = tl.log(tl.maximum(p, _TINY))
    rows = tl.sum(p * (lp - index_logp), axis=1)
    tl.store(part_ptr + bidx * Sq + offs_s, rows, mask=ms)


@triton.jit
def _dsa_final_kernel(
    part_ptr,
    valid_ptr,
    out_ptr,
    R,
    rows_per_b,
    s_v_b,
    s_v_s,
    coeff,
    coeff_ptr,
    HAS_VALID: tl.constexpr,
    PER_TOKEN: tl.constexpr,
    COEFF_IS_PTR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    if COEFF_IS_PTR:
        coeff = tl.load(coeff_ptr)
    acc = 0.0
    den = 0.0
    for off in range(0, R, BLOCK):
        idx = off + tl.arange(0, BLOCK)
        m = idx < R
        v = tl.load(part_ptr + idx, mask=m, other=0.0)
        if HAS_VALID:
            b = idx // rows_per_b
            s = idx % rows_per_b
            f = tl.load(valid_ptr + b * s_v_b + s * s_v_s, mask=m, other=0).to(
                tl.float32
            )
            v = v * f
            den += tl.sum(tl.where(m, f, 0.0))
        else:
            den += tl.sum(tl.where(m, 1.0, 0.0))
        acc += tl.sum(v)
    if PER_TOKEN:
        res = acc * coeff
    else:
        if HAS_VALID:
            den = tl.maximum(den, 1.0)
        res = acc * coeff / den
    tl.store(out_ptr, res)


# ---------------------------------------------------------------------------
# wide-context route: the key axis is streamed in BLOCK_T-wide blocks
# ---------------------------------------------------------------------------


@triton.jit
def _wide_idx_score(
    q_ptr,
    w_ptr,
    k_ptr,
    bidx,
    offs_s,
    ms,
    gcol,
    mt,
    Di,
    s_q_s,
    s_q_b,
    s_q_h,
    s_q_d,
    s_w_s,
    s_w_b,
    s_w_h,
    s_k_t,
    s_k_b,
    s_k_d,
    BLOCK_S: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_DI: tl.constexpr,
    I: tl.constexpr,
    USE_RELU: tl.constexpr,
):
    score = tl.zeros([BLOCK_S, BLOCK_T], dtype=tl.float32)
    for h in tl.static_range(I):
        acc = tl.zeros([BLOCK_S, BLOCK_T], dtype=tl.float32)
        for d0 in range(0, Di, BLOCK_DI):
            offs_d = d0 + tl.arange(0, BLOCK_DI)
            md = offs_d < Di
            qv = tl.load(
                q_ptr
                + offs_s[:, None] * s_q_s
                + bidx * s_q_b
                + h * s_q_h
                + offs_d[None, :] * s_q_d,
                mask=ms[:, None] & md[None, :],
                other=0.0,
            ).to(tl.float32)
            kv = tl.load(
                k_ptr + gcol[:, None] * s_k_t + bidx * s_k_b + offs_d[None, :] * s_k_d,
                mask=mt[:, None] & md[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.dot(qv, tl.trans(kv), input_precision="ieee")
        if USE_RELU:
            acc = tl.maximum(acc, 0.0)
        wv = tl.load(
            w_ptr + offs_s * s_w_s + bidx * s_w_b + h * s_w_h, mask=ms, other=0.0
        ).to(tl.float32)
        score = score + acc * wv[:, None]
    return score


@triton.jit
def _wide_masked(
    score,
    mask_ptr,
    vs_ptr,
    ve_ptr,
    kp_ptr,
    bidx,
    offs_s,
    ms,
    gcol,
    mt,
    s_m_b,
    s_m_s,
    s_m_t,
    s_vs_s,
    s_ve_s,
    s_kp_t,
    vstart,
    vend,
    BLOCK_S: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HAS_MASK: tl.constexpr,
    VARLEN: tl.constexpr,
    HAS_KEYPOS: tl.constexpr,
):
    if HAS_MASK:
        mv = tl.load(
            mask_ptr + bidx * s_m_b + offs_s[:, None] * s_m_s + gcol[None, :] * s_m_t,
            mask=ms[:, None] & mt[None, :],
            other=0.0,
        )
    else:
        mv = tl.zeros([BLOCK_S, BLOCK_T], dtype=tl.float32)
    if VARLEN:
        if HAS_KEYPOS:
            kp = tl.load(kp_ptr + gcol * s_kp_t, mask=mt, other=0)
        else:
            kp = gcol
        vmask = (
            mt[None, :]
            & (kp[None, :] >= vstart[:, None])
            & (kp[None, :] < vend[:, None])
        )
        valid = vmask
        score_t = tl.where(vmask, score, _NEG_INF)
    else:
        if HAS_MASK:
            valid = mt[None, :] & (tl.abs(mv) < float("inf"))
            score_t = tl.where(valid, score + mv, _NEG_INF)
        else:
            valid = mt[None, :] & (gcol[None, :] <= offs_s[:, None])
            score_t = score
    score_t = tl.where(mt[None, :], score_t, _NEG_INF)
    if HAS_MASK:
        score_kl = score_t + mv
    else:
        score_kl = score_t
    return score_t, valid, score_kl, mv


@triton.jit
def _wide_tchr(
    tq_ptr,
    tk_ptr,
    bidx,
    offs_s,
    ms,
    gcol,
    mt,
    h,
    Dh,
    s_tq_s,
    s_tq_b,
    s_tq_h,
    s_tq_d,
    s_tk_t,
    s_tk_b,
    s_tk_h,
    s_tk_d,
    BLOCK_S: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_DH: tl.constexpr,
    TK_HEAD: tl.constexpr,
):
    t = tl.zeros([BLOCK_S, BLOCK_T], dtype=tl.float32)
    for d0 in range(0, Dh, BLOCK_DH):
        offs_d = d0 + tl.arange(0, BLOCK_DH)
        md = offs_d < Dh
        qv = tl.load(
            tq_ptr
            + offs_s[:, None] * s_tq_s
            + bidx * s_tq_b
            + h * s_tq_h
            + offs_d[None, :] * s_tq_d,
            mask=ms[:, None] & md[None, :],
            other=0.0,
        ).to(tl.float32)
        if TK_HEAD:
            kv = tl.load(
                tk_ptr
                + gcol[:, None] * s_tk_t
                + bidx * s_tk_b
                + h * s_tk_h
                + offs_d[None, :] * s_tk_d,
                mask=mt[:, None] & md[None, :],
                other=0.0,
            ).to(tl.float32)
        else:
            kv = tl.load(
                tk_ptr
                + gcol[:, None] * s_tk_t
                + bidx * s_tk_b
                + offs_d[None, :] * s_tk_d,
                mask=mt[:, None] & md[None, :],
                other=0.0,
            ).to(tl.float32)
        t += tl.dot(qv, tl.trans(kv), input_precision="ieee")
    return t


@triton.jit
def _wide_selmask(score_t, kth, ngt, ce_run, K, BLOCK_S: tl.constexpr):
    """Reference top-k support: entries above kth, then the leading ties."""
    eqm = score_t == kth[:, None]
    gtm = score_t > kth[:, None]
    eqi = tl.where(eqm, 1, 0)
    cs = tl.cumsum(eqi, axis=1)
    rank = ngt[:, None] + ce_run[:, None] + cs - 1
    selm = gtm | (eqm & (rank < K))
    ce_new = ce_run + tl.sum(eqi, axis=1)
    return selm, ce_new


@triton.jit
def _dsa_wide_kernel(
    q_ptr,
    w_ptr,
    k_ptr,
    tq_ptr,
    tk_ptr,
    mask_ptr,
    lse_ptr,
    vs_ptr,
    ve_ptr,
    kp_ptr,
    topk_ptr,
    part_ptr,
    Sq,
    Sk,
    Di,
    Dh,
    K,
    NB,
    s_q_s,
    s_q_b,
    s_q_h,
    s_q_d,
    s_w_s,
    s_w_b,
    s_w_h,
    s_k_t,
    s_k_b,
    s_k_d,
    s_tq_s,
    s_tq_b,
    s_tq_h,
    s_tq_d,
    s_tk_t,
    s_tk_b,
    s_tk_h,
    s_tk_d,
    s_m_b,
    s_m_s,
    s_m_t,
    s_l_b,
    s_l_h,
    s_l_s,
    s_vs_s,
    s_ve_s,
    s_kp_t,
    s_o_b,
    s_o_s,
    s_o_t,
    scale,
    scale_ptr,
    I: tl.constexpr,
    H: tl.constexpr,
    HP: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_DI: tl.constexpr,
    BLOCK_DH: tl.constexpr,
    USE_RELU: tl.constexpr,
    HAS_MASK: tl.constexpr,
    VARLEN: tl.constexpr,
    HAS_KEYPOS: tl.constexpr,
    HAS_LSE: tl.constexpr,
    TK_HEAD: tl.constexpr,
    SPARSE: tl.constexpr,
    SCALE_IS_PTR: tl.constexpr,
):
    pid_s = tl.program_id(0)
    bidx = tl.program_id(1)

    if SCALE_IS_PTR:
        scale = tl.load(scale_ptr)

    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    ms = offs_s < Sq
    cols = tl.arange(0, BLOCK_T)
    har = tl.arange(0, HP)

    if VARLEN:
        vstart = tl.load(vs_ptr + offs_s * s_vs_s, mask=ms, other=0)
        vend = tl.load(ve_ptr + offs_s * s_ve_s, mask=ms, other=0)
    else:
        vstart = tl.zeros([BLOCK_S], dtype=tl.int32)
        vend = tl.zeros([BLOCK_S], dtype=tl.int32)

    sv = tl.full([BLOCK_S], _NEG_INF, dtype=tl.float32)
    si = tl.zeros([BLOCK_S], dtype=tl.int32)

    idx_m = tl.full([BLOCK_S], _NEG_INF, dtype=tl.float32)
    idx_z = tl.zeros([BLOCK_S], dtype=tl.float32)
    t_m = tl.full([BLOCK_S, HP], _NEG_INF, dtype=tl.float32)
    t_z = tl.zeros([BLOCK_S, HP], dtype=tl.float32)

    # ---- key-block sweep 1: running maxima, index/teacher statistics ----
    for kb in range(0, NB):
        kbase = kb * BLOCK_T
        gcol = kbase + cols
        mt = gcol < Sk
        score = _wide_idx_score(
            q_ptr,
            w_ptr,
            k_ptr,
            bidx,
            offs_s,
            ms,
            gcol,
            mt,
            Di,
            s_q_s,
            s_q_b,
            s_q_h,
            s_q_d,
            s_w_s,
            s_w_b,
            s_w_h,
            s_k_t,
            s_k_b,
            s_k_d,
            BLOCK_S,
            BLOCK_T,
            BLOCK_DI,
            I,
            USE_RELU,
        )
        score_t, valid, score_kl, mv = _wide_masked(
            score,
            mask_ptr,
            vs_ptr,
            ve_ptr,
            kp_ptr,
            bidx,
            offs_s,
            ms,
            gcol,
            mt,
            s_m_b,
            s_m_s,
            s_m_t,
            s_vs_s,
            s_ve_s,
            s_kp_t,
            vstart,
            vend,
            BLOCK_S,
            BLOCK_T,
            HAS_MASK,
            VARLEN,
            HAS_KEYPOS,
        )
        bv, bi = tl.max(
            score_t, axis=1, return_indices=True, return_indices_tie_break_left=True
        )
        upd = (bv > sv) & ms
        sv = tl.where(upd, bv, sv)
        si = tl.where(upd, kbase + bi, si)
        if not SPARSE:
            s_safe = tl.where(valid, score_kl, _NEG_INF)
            m_new = tl.maximum(idx_m, tl.max(s_safe, axis=1))
            m_safe = tl.where(m_new > _NEG_INF, m_new, 0.0)
            idx_z = idx_z * tl.exp(idx_m - m_safe) + tl.sum(
                tl.exp(s_safe - m_safe[:, None]), axis=1
            )
            idx_m = m_new
            for h in tl.static_range(H):
                t = _wide_tchr(
                    tq_ptr,
                    tk_ptr,
                    bidx,
                    offs_s,
                    ms,
                    gcol,
                    mt,
                    h,
                    Dh,
                    s_tq_s,
                    s_tq_b,
                    s_tq_h,
                    s_tq_d,
                    s_tk_t,
                    s_tk_b,
                    s_tk_h,
                    s_tk_d,
                    BLOCK_S,
                    BLOCK_T,
                    BLOCK_DH,
                    TK_HEAD,
                )
                t = t * scale
                if HAS_MASK and not VARLEN:
                    t = t + mv
                t_safe = tl.where(valid, t, _NEG_INF)
                is_h = har == h
                cur_m = tl.sum(tl.where(is_h[None, :], t_m, 0.0), axis=1)
                cur_z = tl.sum(tl.where(is_h[None, :], t_z, 0.0), axis=1)
                nm = tl.maximum(cur_m, tl.max(t_safe, axis=1))
                nm_safe = tl.where(nm > _NEG_INF, nm, 0.0)
                nz = cur_z * tl.exp(cur_m - nm_safe) + tl.sum(
                    tl.exp(t_safe - nm_safe[:, None]), axis=1
                )
                t_m = tl.where(is_h[None, :], nm[:, None], t_m)
                t_z = tl.where(is_h[None, :], nz[:, None], t_z)

    if K > 0:
        tl.store(
            topk_ptr + bidx * s_o_b + offs_s * s_o_s,
            tl.where(sv == _NEG_INF, -1, si).to(tl.int64),
            mask=ms,
        )

    # ---- further key-block sweeps: next best key of each row ----
    for j in range(1, K):
        nv = tl.full([BLOCK_S], _NEG_INF, dtype=tl.float32)
        ni = tl.zeros([BLOCK_S], dtype=tl.int32)
        for kb in range(0, NB):
            kbase = kb * BLOCK_T
            gcol = kbase + cols
            mt = gcol < Sk
            score = _wide_idx_score(
                q_ptr,
                w_ptr,
                k_ptr,
                bidx,
                offs_s,
                ms,
                gcol,
                mt,
                Di,
                s_q_s,
                s_q_b,
                s_q_h,
                s_q_d,
                s_w_s,
                s_w_b,
                s_w_h,
                s_k_t,
                s_k_b,
                s_k_d,
                BLOCK_S,
                BLOCK_T,
                BLOCK_DI,
                I,
                USE_RELU,
            )
            score_t, valid, score_kl, mv = _wide_masked(
                score,
                mask_ptr,
                vs_ptr,
                ve_ptr,
                kp_ptr,
                bidx,
                offs_s,
                ms,
                gcol,
                mt,
                s_m_b,
                s_m_s,
                s_m_t,
                s_vs_s,
                s_ve_s,
                s_kp_t,
                vstart,
                vend,
                BLOCK_S,
                BLOCK_T,
                HAS_MASK,
                VARLEN,
                HAS_KEYPOS,
            )
            cand = tl.where(
                (score_t < sv[:, None])
                | ((score_t == sv[:, None]) & (gcol[None, :] > si[:, None])),
                score_t,
                _NEG_INF,
            )
            bv, bi = tl.max(
                cand, axis=1, return_indices=True, return_indices_tie_break_left=True
            )
            upd = (bv > nv) & ms
            nv = tl.where(upd, bv, nv)
            ni = tl.where(upd, kbase + bi, ni)
        tl.store(
            topk_ptr + bidx * s_o_b + offs_s * s_o_s + j * s_o_t,
            tl.where(nv == _NEG_INF, -1, ni).to(tl.int64),
            mask=ms,
        )
        sv = nv
        si = ni

    # ---- KL divergence over the reference support ----
    if SPARSE:
        # the support is the selected set: count the strictly greater entries
        # first, then replay the leading-tie rule while streaming again.
        ngt = tl.zeros([BLOCK_S], dtype=tl.int32)
        for kb in range(0, NB):
            kbase = kb * BLOCK_T
            gcol = kbase + cols
            mt = gcol < Sk
            score = _wide_idx_score(
                q_ptr,
                w_ptr,
                k_ptr,
                bidx,
                offs_s,
                ms,
                gcol,
                mt,
                Di,
                s_q_s,
                s_q_b,
                s_q_h,
                s_q_d,
                s_w_s,
                s_w_b,
                s_w_h,
                s_k_t,
                s_k_b,
                s_k_d,
                BLOCK_S,
                BLOCK_T,
                BLOCK_DI,
                I,
                USE_RELU,
            )
            score_t, valid, score_kl, mv = _wide_masked(
                score,
                mask_ptr,
                vs_ptr,
                ve_ptr,
                kp_ptr,
                bidx,
                offs_s,
                ms,
                gcol,
                mt,
                s_m_b,
                s_m_s,
                s_m_t,
                s_vs_s,
                s_ve_s,
                s_kp_t,
                vstart,
                vend,
                BLOCK_S,
                BLOCK_T,
                HAS_MASK,
                VARLEN,
                HAS_KEYPOS,
            )
            ngt += tl.sum(tl.where(score_t > sv[:, None], 1, 0), axis=1)
        # restricted statistics: index and teacher log-sum-exp over the support
        idx_m = tl.full([BLOCK_S], _NEG_INF, dtype=tl.float32)
        idx_z = tl.zeros([BLOCK_S], dtype=tl.float32)
        t_m = tl.full([BLOCK_S, HP], _NEG_INF, dtype=tl.float32)
        t_z = tl.zeros([BLOCK_S, HP], dtype=tl.float32)
        ce_run = tl.zeros([BLOCK_S], dtype=tl.int32)
        for kb in range(0, NB):
            kbase = kb * BLOCK_T
            gcol = kbase + cols
            mt = gcol < Sk
            score = _wide_idx_score(
                q_ptr,
                w_ptr,
                k_ptr,
                bidx,
                offs_s,
                ms,
                gcol,
                mt,
                Di,
                s_q_s,
                s_q_b,
                s_q_h,
                s_q_d,
                s_w_s,
                s_w_b,
                s_w_h,
                s_k_t,
                s_k_b,
                s_k_d,
                BLOCK_S,
                BLOCK_T,
                BLOCK_DI,
                I,
                USE_RELU,
            )
            score_t, valid, score_kl, mv = _wide_masked(
                score,
                mask_ptr,
                vs_ptr,
                ve_ptr,
                kp_ptr,
                bidx,
                offs_s,
                ms,
                gcol,
                mt,
                s_m_b,
                s_m_s,
                s_m_t,
                s_vs_s,
                s_ve_s,
                s_kp_t,
                vstart,
                vend,
                BLOCK_S,
                BLOCK_T,
                HAS_MASK,
                VARLEN,
                HAS_KEYPOS,
            )
            selm, ce_run = _wide_selmask(score_t, sv, ngt, ce_run, K, BLOCK_S)
            valid = valid & selm
            s_safe = tl.where(valid, score_kl, _NEG_INF)
            m_new = tl.maximum(idx_m, tl.max(s_safe, axis=1))
            m_safe = tl.where(m_new > _NEG_INF, m_new, 0.0)
            idx_z = idx_z * tl.exp(idx_m - m_safe) + tl.sum(
                tl.exp(s_safe - m_safe[:, None]), axis=1
            )
            idx_m = m_new
            for h in tl.static_range(H):
                t = _wide_tchr(
                    tq_ptr,
                    tk_ptr,
                    bidx,
                    offs_s,
                    ms,
                    gcol,
                    mt,
                    h,
                    Dh,
                    s_tq_s,
                    s_tq_b,
                    s_tq_h,
                    s_tq_d,
                    s_tk_t,
                    s_tk_b,
                    s_tk_h,
                    s_tk_d,
                    BLOCK_S,
                    BLOCK_T,
                    BLOCK_DH,
                    TK_HEAD,
                )
                t = t * scale
                if HAS_MASK and not VARLEN:
                    t = t + mv
                t_safe = tl.where(valid, t, _NEG_INF)
                is_h = har == h
                cur_m = tl.sum(tl.where(is_h[None, :], t_m, 0.0), axis=1)
                cur_z = tl.sum(tl.where(is_h[None, :], t_z, 0.0), axis=1)
                nm = tl.maximum(cur_m, tl.max(t_safe, axis=1))
                nm_safe = tl.where(nm > _NEG_INF, nm, 0.0)
                nz = cur_z * tl.exp(cur_m - nm_safe) + tl.sum(
                    tl.exp(t_safe - nm_safe[:, None]), axis=1
                )
                t_m = tl.where(is_h[None, :], nm[:, None], t_m)
                t_z = tl.where(is_h[None, :], nz[:, None], t_z)
        kth = sv
    else:
        kth = sv
        ngt = tl.zeros([BLOCK_S], dtype=tl.int32)

    idx_msafe = tl.where(idx_m > _NEG_INF, idx_m, 0.0)
    logzq = idx_msafe + tl.log(idx_z)
    live = idx_m > _NEG_INF
    t_msafe = tl.where(t_m > _NEG_INF, t_m, 0.0)
    lse_h = t_msafe + tl.log(t_z)
    if HAS_LSE:
        ext = tl.load(
            lse_ptr + bidx * s_l_b + offs_s[:, None] * s_l_s + har[None, :] * s_l_h,
            mask=ms[:, None],
            other=0.0,
        )
        diff = ext - lse_h
        sp = tl.maximum(diff, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(diff)))
        log_mass = tl.where(live[:, None], -sp, _NEG_INF)
        shift = tl.max(log_mass, axis=1)
        shift = tl.where(shift > _NEG_INF, shift, 0.0)
        w_h = tl.exp(log_mass - shift[:, None])
    else:
        w_h = tl.zeros([BLOCK_S, HP], dtype=tl.float32)

    num = tl.zeros([BLOCK_S], dtype=tl.float32)
    mass = tl.zeros([BLOCK_S], dtype=tl.float32)
    ce_kl = tl.zeros([BLOCK_S], dtype=tl.int32)
    for kb in range(0, NB):
        kbase = kb * BLOCK_T
        gcol = kbase + cols
        mt = gcol < Sk
        score = _wide_idx_score(
            q_ptr,
            w_ptr,
            k_ptr,
            bidx,
            offs_s,
            ms,
            gcol,
            mt,
            Di,
            s_q_s,
            s_q_b,
            s_q_h,
            s_q_d,
            s_w_s,
            s_w_b,
            s_w_h,
            s_k_t,
            s_k_b,
            s_k_d,
            BLOCK_S,
            BLOCK_T,
            BLOCK_DI,
            I,
            USE_RELU,
        )
        score_t, valid, score_kl, mv = _wide_masked(
            score,
            mask_ptr,
            vs_ptr,
            ve_ptr,
            kp_ptr,
            bidx,
            offs_s,
            ms,
            gcol,
            mt,
            s_m_b,
            s_m_s,
            s_m_t,
            s_vs_s,
            s_ve_s,
            s_kp_t,
            vstart,
            vend,
            BLOCK_S,
            BLOCK_T,
            HAS_MASK,
            VARLEN,
            HAS_KEYPOS,
        )
        if SPARSE:
            selm, ce_kl = _wide_selmask(score_t, kth, ngt, ce_kl, K, BLOCK_S)
            valid = valid & selm
        index_logp = tl.where(valid, score_kl - logzq[:, None], 0.0)
        praw = tl.zeros([BLOCK_S, BLOCK_T], dtype=tl.float32)
        for h in tl.static_range(H):
            t = _wide_tchr(
                tq_ptr,
                tk_ptr,
                bidx,
                offs_s,
                ms,
                gcol,
                mt,
                h,
                Dh,
                s_tq_s,
                s_tq_b,
                s_tq_h,
                s_tq_d,
                s_tk_t,
                s_tk_b,
                s_tk_h,
                s_tk_d,
                BLOCK_S,
                BLOCK_T,
                BLOCK_DH,
                TK_HEAD,
            )
            t = t * scale
            if HAS_MASK and not VARLEN:
                t = t + mv
            is_h = har == h
            lse_hv = tl.sum(tl.where(is_h[None, :], lse_h, 0.0), axis=1)
            lse_use = tl.where(live, lse_hv, 0.0)
            ph = tl.exp(tl.where(valid, t, _NEG_INF) - lse_use[:, None]) * tl.where(
                valid, 1.0, 0.0
            )
            if HAS_LSE:
                wh = tl.sum(tl.where(is_h[None, :], w_h, 0.0), axis=1)
                praw = praw + ph * wh[:, None]
            else:
                praw = praw + ph
        mass = mass + tl.sum(praw, axis=1)
        pp = tl.where(praw > 0.0, praw, 1.0)
        num = num + tl.sum(
            tl.where(praw > 0.0, praw * (tl.log(pp) - index_logp), 0.0), axis=1
        )

    if HAS_LSE:
        denom_p = tl.where(mass > 0.0, mass, 1.0)
    else:
        denom_p = tl.maximum(mass, _TINY)
    rows = num / denom_p - (tl.log(denom_p) / denom_p) * mass
    tl.store(part_ptr + bidx * Sq + offs_s, rows, mask=ms)


def _scalar_arg(x, device):
    if torch.is_tensor(x):
        if x.numel() == 1:
            return 0.0, x.reshape(()), True
        return 0.0, torch.empty(1, device=device, dtype=torch.float32), False
    return float(x), torch.empty(1, device=device, dtype=torch.float32), False


def fused_dsa_indexer_loss(
    q,
    weights,
    k,
    query,
    key,
    softmax_scale,
    topk,
    loss_coeff,
    mask=None,
    sparse_loss=False,
    varlen_starts=None,
    varlen_ends=None,
    key_positions=None,
    query_valid_rows=None,
    calculate_per_token_loss=False,
    use_relu=True,
    non_compressed_lse=None,
):
    Sq, B, I, Di = q.shape
    Sk = k.shape[0]
    device = q.device

    if varlen_starts is not None:
        if mask is not None or varlen_ends is None:
            raise ValueError(
                "Packed bounds require starts and ends without an additive mask"
            )
        if varlen_starts.shape != (Sq,) or varlen_ends.shape != (Sq,):
            raise ValueError("Packed bounds must have one entry per query")
        varlen_starts = varlen_starts.to(device=device, dtype=torch.int64)
        varlen_ends = varlen_ends.to(device=device, dtype=torch.int64)
        if key_positions is not None:
            if key_positions.shape != (Sk,):
                raise ValueError("Packed key positions must have one entry per key")
            key_positions = key_positions.to(device=device, dtype=torch.int64)
    if mask is not None and (
        mask.device != device
        or mask.dtype != torch.float32
        or mask.shape not in ((Sq, Sk), (B, Sq, Sk))
    ):
        raise ValueError(
            "Additive mask must be float32 on the input device with shape [Sq, Sk] or [B, Sq, Sk]"
        )
    if query_valid_rows is not None:
        if query_valid_rows.shape not in ((Sq,), (1, Sq), (B, Sq)):
            raise ValueError("Expected one validity flag per query row")
        query_valid_rows = query_valid_rows.to(device=device, dtype=torch.bool)
    if non_compressed_lse is not None:
        heads = query.shape[-2]
        batches = query.shape[1] if query.ndim == 4 else 1
        if (
            non_compressed_lse.shape != (batches, heads, Sq)
            or non_compressed_lse.device != device
            or non_compressed_lse.requires_grad
        ):
            raise ValueError(
                "External LSE must be detached [B, H, Sq] on the input device"
            )
        non_compressed_lse = non_compressed_lse.float()

    # teacher query/key: the reference inserts a head axis for the 3-d form
    if query.dim() == 3:
        query = query.unsqueeze(1)
        key = key.unsqueeze(1)
    _, _, H, Dh = query.shape
    s_tq_s, s_tq_b, s_tq_h, s_tq_d = query.stride()
    s_tk_t, s_tk_b, s_tk_h, s_tk_d = key.stride()
    tk_head = key.shape[2] != 1 or H == 1

    K = min(int(topk), Sk)
    dummy = torch.empty(1, device=device, dtype=torch.float32)

    mask_ok = mask is not None
    if mask_ok:
        s_m_b, s_m_s, s_m_t = (0, *mask.stride()) if mask.ndim == 2 else mask.stride()
    else:
        s_m_b = s_m_s = s_m_t = 0

    varlen = varlen_starts is not None
    if varlen:
        (s_vs_s,) = varlen_starts.stride()
        (s_ve_s,) = varlen_ends.stride()
    else:
        varlen_starts = varlen_ends = dummy
        s_vs_s = s_ve_s = 0

    has_keypos = key_positions is not None and varlen
    kp = key_positions if has_keypos else dummy
    s_kp_t = kp.stride(0) if has_keypos else 0

    # ---- valid query rows ----
    has_valid = query_valid_rows is not None
    if has_valid:
        vr = query_valid_rows
        if vr.numel() == B * Sq:
            vr = vr.reshape(B, Sq)
            s_v_b, s_v_s = vr.stride()
        elif vr.numel() == Sq:
            vr = vr.reshape(1, Sq)
            s_v_b, s_v_s = 0, vr.stride(1)
        else:
            vr = vr.reshape(1, 1)
            s_v_b, s_v_s = 0, 0
    else:
        vr = torch.empty(1, device=device, dtype=torch.int8)
        s_v_b, s_v_s = 0, 0

    has_lse = non_compressed_lse is not None
    s_l_b, s_l_h, s_l_s = non_compressed_lse.stride() if has_lse else (0, 0, 0)

    scale_v, scale_ptr, scale_is_ptr = _scalar_arg(softmax_scale, device)
    coeff_v, coeff_ptr, coeff_is_ptr = _scalar_arg(loss_coeff, device)

    topk_indices = torch.empty((B, Sq, K), device=device, dtype=torch.int64)
    part = torch.empty(B * Sq, device=device, dtype=torch.float32)
    out = torch.empty((), device=device, dtype=torch.float32)

    BLOCK_DI = max(16, min(256, triton.next_power_of_2(Di)))
    BLOCK_DH = max(16, min(256, triton.next_power_of_2(Dh)))

    with torch_device_fn.device(device):
        if Sk > _WIDE_SK_THRESHOLD:
            BLOCK_S = 4
            BLOCK_T = 1024
            NB = triton.cdiv(Sk, BLOCK_T)
            grid = (triton.cdiv(Sq, BLOCK_S), B)
            _dsa_wide_kernel[grid](
                q,
                weights,
                k,
                query,
                key,
                mask if mask_ok else dummy,
                non_compressed_lse if has_lse else dummy,
                varlen_starts,
                varlen_ends,
                kp,
                topk_indices,
                part,
                Sq,
                Sk,
                Di,
                Dh,
                K,
                NB,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                q.stride(3),
                weights.stride(0),
                weights.stride(1),
                weights.stride(2),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                s_tq_s,
                s_tq_b,
                s_tq_h,
                s_tq_d,
                s_tk_t,
                s_tk_b,
                s_tk_h,
                s_tk_d,
                s_m_b,
                s_m_s,
                s_m_t,
                s_l_b,
                s_l_h,
                s_l_s,
                s_vs_s,
                s_ve_s,
                s_kp_t,
                topk_indices.stride(0),
                topk_indices.stride(1),
                topk_indices.stride(2),
                scale_v,
                scale_ptr,
                I=I,
                H=H,
                HP=triton.next_power_of_2(max(H, 1)),
                BLOCK_S=BLOCK_S,
                BLOCK_T=BLOCK_T,
                BLOCK_DI=BLOCK_DI,
                BLOCK_DH=BLOCK_DH,
                USE_RELU=bool(use_relu),
                HAS_MASK=mask_ok,
                VARLEN=varlen,
                HAS_KEYPOS=has_keypos,
                HAS_LSE=has_lse,
                TK_HEAD=tk_head,
                SPARSE=bool(sparse_loss),
                SCALE_IS_PTR=scale_is_ptr,
                num_warps=4,
                num_stages=1,
            )
        else:
            BLOCK_S = 16
            BLOCK_T = max(16, triton.next_power_of_2(Sk))
            grid = (triton.cdiv(Sq, BLOCK_S), B)
            _dsa_row_kernel[grid](
                q,
                weights,
                k,
                query,
                key,
                mask if mask_ok else dummy,
                non_compressed_lse if has_lse else dummy,
                varlen_starts,
                varlen_ends,
                kp,
                topk_indices,
                part,
                Sq,
                Sk,
                Di,
                Dh,
                K,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                q.stride(3),
                weights.stride(0),
                weights.stride(1),
                weights.stride(2),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                s_tq_s,
                s_tq_b,
                s_tq_h,
                s_tq_d,
                s_tk_t,
                s_tk_b,
                s_tk_h,
                s_tk_d,
                s_m_b,
                s_m_s,
                s_m_t,
                s_l_b,
                s_l_h,
                s_l_s,
                s_vs_s,
                s_ve_s,
                s_kp_t,
                topk_indices.stride(0),
                topk_indices.stride(1),
                topk_indices.stride(2),
                scale_v,
                scale_ptr,
                I=I,
                H=H,
                BLOCK_S=BLOCK_S,
                BLOCK_T=BLOCK_T,
                BLOCK_DI=BLOCK_DI,
                BLOCK_DH=BLOCK_DH,
                USE_RELU=bool(use_relu),
                HAS_MASK=mask_ok,
                VARLEN=varlen,
                HAS_KEYPOS=has_keypos,
                HAS_LSE=has_lse,
                TK_HEAD=tk_head,
                SPARSE=bool(sparse_loss),
                SCALE_IS_PTR=scale_is_ptr,
                num_warps=4,
                num_stages=1,
            )

        grid = (1,)
        _dsa_final_kernel[grid](
            part,
            vr,
            out,
            B * Sq,
            Sq,
            s_v_b,
            s_v_s,
            coeff_v,
            coeff_ptr,
            HAS_VALID=has_valid,
            PER_TOKEN=bool(calculate_per_token_loss),
            COEFF_IS_PTR=coeff_is_ptr,
            BLOCK=1024,
            num_warps=4,
            num_stages=1,
        )
    return topk_indices, out

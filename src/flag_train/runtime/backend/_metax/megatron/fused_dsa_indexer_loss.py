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

Narrow key axis (``Sk <= 1024``), the validated standard path:

  1. ``_dsa_score_kernel`` materializes the FP32 index score matrix
     ``sc[b, s, t]`` in exactly the form the reference feeds to ``topk``:
     ``sum_h relu(q[s,b,h,:] . k[t,b,:]) * w[s,b,h]`` with the additive mask
     applied (or the packed-row key bounds turned into ``-inf``).
  2. ``torch.topk`` orders that matrix along the key axis.  The public output is
     ``topk_indices``, an ``int64`` tensor compared exactly, and the index score
     is ``relu``-clipped so many keys tie at exactly ``0.0``; the device topk tie
     order is neither ascending nor stable, so the *ordering only* is delegated
     to the same primitive the reference uses.
  3. ``_dsa_kl_kernel`` re-reads the scores, marks the selected keys for the
     sparse objective, writes the public indices (``-1`` for selected invalid
     entries), accumulates the per-row KL divergence in FP32 and, when the row
     denominator is derived from the shape, performs the scalar reduction with a
     single atomic add so the measured path stays at two launches.
  4. ``_dsa_final_kernel`` (only when ``query_valid_rows`` defines the
     denominator or ``loss_coeff`` is a tensor) folds the valid-row gate,
     ``loss_coeff`` and the mean / per-token denominator.

Wide key axis (``Sk > 1024``): a whole score row no longer fits in one Triton
program, so the same math is streamed over ``BLOCK_T`` key tiles:

  W1 ``_dsa_wscore_kernel`` gives the tile-parallel FP32 index scores ``sc``.
     (``torch.topk`` then orders ``sc`` exactly as in the narrow path.)
  W2 ``_dsa_wstats_kernel`` reduces every key tile to softmax statistics
     (tile max / tile sum-of-exp) for the index distribution and for each
     teacher head.
  W3 ``_dsa_wcomb_kernel`` folds those tile statistics per query row into
     ``log Z`` of the index distribution, the per-head teacher log-sum-exp and
     the head mixture weights of the optional ``non_compressed_lse`` path.
  W4 ``_dsa_wloss_kernel`` revisits the key tiles, rebuilds the teacher
     probabilities for that tile and accumulates the exact KL numerator plus the
     probability mass, so no key row is ever materialized.
  W5 ``_dsa_wfinal_kernel`` combines the tiles per row, applies the valid-row
     gate, ``loss_coeff`` and the mean / per-token denominator, and writes the
     ``int64`` indices (``-1`` for selected invalid entries).

Every stage is derived from tensor shapes: no physical compute-unit counts,
clock rates or cache capacities are baked in, so the same algorithm transfers
between C500 and C550.
"""

import torch
import triton
import triton.language as tl

from flag_train.runtime import torch_device_fn

__all__ = ["fused_dsa_indexer_loss"]

_NEG_INF = tl.constexpr(float("-inf"))
_TINY = tl.constexpr(1e-10)

# Keys beyond this cannot be held as one [BLOCK_S, BLOCK_T] Triton tile.
_WIDE_SK = 1024


# ---------------------------------------------------------------------------
# narrow key axis
# ---------------------------------------------------------------------------
@triton.jit
def _dsa_score_kernel(
    q_ptr,
    w_ptr,
    k_ptr,
    mask_ptr,
    vs_ptr,
    ve_ptr,
    kp_ptr,
    sc_ptr,
    Sq,
    Sk,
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
    s_m_b,
    s_m_s,
    s_m_t,
    s_vs_s,
    s_ve_s,
    s_kp_t,
    I: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_DI: tl.constexpr,
    USE_RELU: tl.constexpr,
    HAS_MASK: tl.constexpr,
    VARLEN: tl.constexpr,
    HAS_KEYPOS: tl.constexpr,
):
    pid_s = tl.program_id(0)
    bidx = tl.program_id(1)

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

    # ---------------- selection scores (what the reference ranks) ------------
    if HAS_MASK:
        mv = tl.load(
            mask_ptr + bidx * s_m_b + offs_s[:, None] * s_m_s + cols[None, :] * s_m_t,
            mask=ms[:, None] & mt[None, :],
            other=0.0,
        )
        sc = tl.where(mt[None, :] & (tl.abs(mv) < float("inf")), score + mv, _NEG_INF)
    elif VARLEN:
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
        sc = tl.where(vmask, score, _NEG_INF)
    else:
        # The reference's implicit loss mask is applied after selection only.
        sc = score

    tl.store(
        sc_ptr + bidx * (Sq * Sk) + offs_s[:, None] * Sk + cols[None, :],
        sc,
        mask=ms[:, None] & mt[None, :],
    )


@triton.jit
def _dsa_kl_kernel(
    sc_ptr,
    idx_ptr,
    mask_ptr,
    lse_ptr,
    vs_ptr,
    ve_ptr,
    kp_ptr,
    tq_ptr,
    tk_ptr,
    topk_ptr,
    part_ptr,
    Sq,
    Sk,
    Dh,
    s_m_b,
    s_m_s,
    s_m_t,
    s_l_b,
    s_l_h,
    s_l_s,
    s_vs_s,
    s_ve_s,
    s_kp_t,
    s_tq_s,
    s_tq_b,
    s_tq_h,
    s_tq_d,
    s_tk_t,
    s_tk_b,
    s_tk_h,
    s_tk_d,
    s_i_b,
    s_i_s,
    s_i_k,
    s_o_b,
    s_o_s,
    s_o_t,
    scale,
    scale_ptr,
    oscale,
    H: tl.constexpr,
    K: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_DH: tl.constexpr,
    HAS_MASK: tl.constexpr,
    VARLEN: tl.constexpr,
    HAS_KEYPOS: tl.constexpr,
    CAUSAL: tl.constexpr,
    HAS_LSE: tl.constexpr,
    TK_HEAD: tl.constexpr,
    SPARSE: tl.constexpr,
    SCALE_IS_PTR: tl.constexpr,
    FUSE_FINAL: tl.constexpr,
):
    pid_s = tl.program_id(0)
    bidx = tl.program_id(1)

    if SCALE_IS_PTR:
        scale = tl.load(scale_ptr)

    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    ms = offs_s < Sq
    cols = tl.arange(0, BLOCK_T)
    mt = cols < Sk
    row_ok = ms[:, None] & mt[None, :]
    sbase = bidx * (Sq * Sk)

    sc = tl.load(
        sc_ptr + sbase + offs_s[:, None] * Sk + cols[None, :],
        mask=row_ok,
        other=_NEG_INF,
    )

    # ---------------- validity + KL support scores ----------------
    if HAS_MASK:
        mv = tl.load(
            mask_ptr + bidx * s_m_b + offs_s[:, None] * s_m_s + cols[None, :] * s_m_t,
            mask=row_ok,
            other=0.0,
        )
        valid = mt[None, :] & (tl.abs(mv) < float("inf"))
        # the reference adds the additive mask a second time before the KL
        s_kl = sc + mv
    elif VARLEN:
        mv = tl.zeros([BLOCK_S, BLOCK_T], dtype=tl.float32)
        vstart = tl.load(vs_ptr + offs_s * s_vs_s, mask=ms, other=0)
        vend = tl.load(ve_ptr + offs_s * s_ve_s, mask=ms, other=0)
        if HAS_KEYPOS:
            kp = tl.load(kp_ptr + cols * s_kp_t, mask=mt, other=0)
        else:
            kp = cols
        valid = (
            mt[None, :]
            & (kp[None, :] >= vstart[:, None])
            & (kp[None, :] < vend[:, None])
        )
        s_kl = sc
    else:
        mv = tl.zeros([BLOCK_S, BLOCK_T], dtype=tl.float32)
        valid = mt[None, :] & (cols[None, :] <= offs_s[:, None])
        s_kl = sc

    # ---------------- public indices from the device-ordered selection -------
    if SPARSE:
        selacc = tl.zeros([BLOCK_S, BLOCK_T], dtype=tl.float32)
    for j in tl.static_range(K):
        ij = tl.load(
            idx_ptr + bidx * s_i_b + offs_s * s_i_s + j * s_i_k, mask=ms, other=0
        ).to(tl.int32)
        vj = tl.load(sc_ptr + sbase + offs_s * Sk + ij, mask=ms, other=_NEG_INF)
        emit = tl.where(vj == _NEG_INF, -1, ij)
        tl.store(
            topk_ptr + bidx * s_o_b + offs_s * s_o_s + j * s_o_t,
            emit.to(tl.int64),
            mask=ms,
        )
        if SPARSE:
            selacc = tl.where(
                (cols[None, :] == ij[:, None]) & (emit >= 0)[:, None], 1.0, selacc
            )
    if SPARSE:
        valid = valid & (selacc > 0.5)

    live = tl.max(tl.where(valid, 1.0, 0.0), axis=1) > 0.0

    s_safe = tl.where(valid, s_kl, _NEG_INF)
    mx = tl.max(s_safe, axis=1)
    mx_safe = tl.where(mx > _NEG_INF, mx, 0.0)
    zq = tl.sum(tl.exp(s_safe - mx_safe[:, None]), axis=1)
    logzq = mx_safe + tl.log(zq)
    index_logp = tl.where(valid, s_kl - logzq[:, None], 0.0)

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
        if HAS_MASK:
            t = t + mv
        elif CAUSAL:
            t = tl.where(cols[None, :] <= offs_s[:, None], t, _NEG_INF)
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
    if FUSE_FINAL:
        # loss_coeff / row_denominator folded into oscale by the host scalar math
        acc_r = tl.sum(tl.where(ms, rows, 0.0), axis=0)
        tl.atomic_add(part_ptr, acc_r * oscale)
    else:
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
# wide key axis: tile-parallel streaming
# ---------------------------------------------------------------------------
@triton.jit
def _dsa_wscore_kernel(
    q_ptr,
    w_ptr,
    k_ptr,
    mask_ptr,
    vs_ptr,
    ve_ptr,
    kp_ptr,
    sc_ptr,
    Sq,
    Sk,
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
    s_m_b,
    s_m_s,
    s_m_t,
    s_vs_s,
    s_ve_s,
    s_kp_t,
    I: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_DI: tl.constexpr,
    USE_RELU: tl.constexpr,
    HAS_MASK: tl.constexpr,
    VARLEN: tl.constexpr,
    HAS_KEYPOS: tl.constexpr,
):
    pid_s = tl.program_id(0)
    bidx = tl.program_id(1)
    pid_t = tl.program_id(2)

    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    ms = offs_s < Sq
    cols = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    mt = cols < Sk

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

    if HAS_MASK:
        mv = tl.load(
            mask_ptr + bidx * s_m_b + offs_s[:, None] * s_m_s + cols[None, :] * s_m_t,
            mask=ms[:, None] & mt[None, :],
            other=0.0,
        )
        sc = tl.where(mt[None, :] & (tl.abs(mv) < float("inf")), score + mv, _NEG_INF)
    elif VARLEN:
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
        sc = tl.where(vmask, score, _NEG_INF)
    else:
        sc = score

    tl.store(
        sc_ptr + bidx * (Sq * Sk) + offs_s[:, None] * Sk + cols[None, :],
        sc,
        mask=ms[:, None] & mt[None, :],
    )


@triton.jit
def _dsa_wstats_kernel(
    sc_ptr,
    mask_ptr,
    vs_ptr,
    ve_ptr,
    kp_ptr,
    tq_ptr,
    tk_ptr,
    idx_ptr,
    mi_ptr,
    si_ptr,
    mh_ptr,
    sh_ptr,
    Sq,
    Sk,
    Dh,
    NT,
    s_m_b,
    s_m_s,
    s_m_t,
    s_vs_s,
    s_ve_s,
    s_kp_t,
    s_tq_s,
    s_tq_b,
    s_tq_h,
    s_tq_d,
    s_tk_t,
    s_tk_b,
    s_tk_h,
    s_tk_d,
    s_i_b,
    s_i_s,
    s_i_k,
    scale,
    scale_ptr,
    H: tl.constexpr,
    K: tl.constexpr,
    HP: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_DH: tl.constexpr,
    HAS_MASK: tl.constexpr,
    VARLEN: tl.constexpr,
    HAS_KEYPOS: tl.constexpr,
    CAUSAL: tl.constexpr,
    TK_HEAD: tl.constexpr,
    SPARSE: tl.constexpr,
    SCALE_IS_PTR: tl.constexpr,
):
    pid_s = tl.program_id(0)
    bidx = tl.program_id(1)
    pid_t = tl.program_id(2)

    if SCALE_IS_PTR:
        scale = tl.load(scale_ptr)

    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    ms = offs_s < Sq
    cols = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    mt = cols < Sk
    row_ok = ms[:, None] & mt[None, :]
    sbase = bidx * (Sq * Sk)

    sc = tl.load(
        sc_ptr + sbase + offs_s[:, None] * Sk + cols[None, :],
        mask=row_ok,
        other=_NEG_INF,
    )

    if HAS_MASK:
        mv = tl.load(
            mask_ptr + bidx * s_m_b + offs_s[:, None] * s_m_s + cols[None, :] * s_m_t,
            mask=row_ok,
            other=0.0,
        )
        valid = row_ok & (tl.abs(mv) < float("inf"))
        s_kl = sc + mv
    elif VARLEN:
        mv = tl.zeros([BLOCK_S, BLOCK_T], dtype=tl.float32)
        vstart = tl.load(vs_ptr + offs_s * s_vs_s, mask=ms, other=0)
        vend = tl.load(ve_ptr + offs_s * s_ve_s, mask=ms, other=0)
        if HAS_KEYPOS:
            kp = tl.load(kp_ptr + cols * s_kp_t, mask=mt, other=0)
        else:
            kp = cols
        valid = (
            row_ok & (kp[None, :] >= vstart[:, None]) & (kp[None, :] < vend[:, None])
        )
        s_kl = sc
    else:
        mv = tl.zeros([BLOCK_S, BLOCK_T], dtype=tl.float32)
        valid = row_ok & (cols[None, :] <= offs_s[:, None])
        s_kl = sc

    if SPARSE:
        selacc = tl.zeros([BLOCK_S, BLOCK_T], dtype=tl.float32)
        for j in tl.static_range(K):
            ij = tl.load(
                idx_ptr + bidx * s_i_b + offs_s * s_i_s + j * s_i_k, mask=ms, other=0
            ).to(tl.int32)
            vj = tl.load(sc_ptr + sbase + offs_s * Sk + ij, mask=ms, other=_NEG_INF)
            pick = (ij >= 0) & (vj != _NEG_INF)
            selacc = tl.where(
                (cols[None, :] == ij[:, None]) & pick[:, None], 1.0, selacc
            )
        valid = valid & (selacc > 0.5)

    rr = bidx * Sq + offs_s

    # index distribution: tile max / tile sum-of-exp
    st = tl.where(valid, s_kl, _NEG_INF)
    tmax = tl.max(st, axis=1)
    tmax_safe = tl.where(tmax > _NEG_INF, tmax, 0.0)
    tsum = tl.sum(tl.exp(st - tmax_safe[:, None]), axis=1)
    base_i = rr * NT + pid_t
    tl.store(mi_ptr + base_i, tmax, mask=ms)
    tl.store(si_ptr + base_i, tsum, mask=ms)

    # teacher heads: tile max / tile sum-of-exp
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
        if HAS_MASK:
            t = t + mv
        elif CAUSAL:
            t = tl.where(cols[None, :] <= offs_s[:, None], t, _NEG_INF)
        th = tl.where(valid, t, _NEG_INF)
        hmax = tl.max(th, axis=1)
        hmax_safe = tl.where(hmax > _NEG_INF, hmax, 0.0)
        hsum = tl.sum(tl.exp(th - hmax_safe[:, None]), axis=1)
        base_h = rr * (HP * NT) + h * NT + pid_t
        tl.store(mh_ptr + base_h, hmax, mask=ms)
        tl.store(sh_ptr + base_h, hsum, mask=ms)


@triton.jit
def _dsa_wcomb_kernel(
    mi_ptr,
    si_ptr,
    mh_ptr,
    sh_ptr,
    lse_ptr,
    logzq_ptr,
    lseu_ptr,
    wh_ptr,
    dlog_ptr,
    R,
    NT,
    Sq,
    s_l_b,
    s_l_h,
    s_l_s,
    H: tl.constexpr,
    HP: tl.constexpr,
    HAS_LSE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_NT: tl.constexpr,
):
    pid = tl.program_id(0)
    rr = pid * BLOCK_R + tl.arange(0, BLOCK_R)
    mr = rr < R

    # ---- index distribution: fold the tile statistics ----
    m = tl.full([BLOCK_R], _NEG_INF, tl.float32)
    z = tl.zeros([BLOCK_R], tl.float32)
    for c0 in range(0, NT, BLOCK_NT):
        ct = c0 + tl.arange(0, BLOCK_NT)
        msk = mr[:, None] & (ct < NT)[None, :]
        off = rr[:, None] * NT + ct[None, :]
        tm = tl.load(mi_ptr + off, mask=msk, other=_NEG_INF)
        ts = tl.load(si_ptr + off, mask=msk, other=0.0)
        cmax = tl.max(tm, axis=1)
        nm = tl.maximum(m, cmax)
        nm_safe = tl.where(nm > _NEG_INF, nm, 0.0)
        z = z * tl.exp(m - nm_safe) + tl.sum(tl.exp(tm - nm_safe[:, None]) * ts, axis=1)
        m = nm
    live = m > _NEG_INF
    logzq = tl.where(live, m, 0.0) + tl.log(z)
    tl.store(logzq_ptr + rr, logzq, mask=mr)

    # ---- per-head teacher log-sum-exp and mixture weights ----
    lm = tl.full([BLOCK_R, HP], _NEG_INF, tl.float32)
    for h in tl.static_range(H):
        hm = tl.full([BLOCK_R], _NEG_INF, tl.float32)
        hz = tl.zeros([BLOCK_R], tl.float32)
        for c0 in range(0, NT, BLOCK_NT):
            ct = c0 + tl.arange(0, BLOCK_NT)
            msk = mr[:, None] & (ct < NT)[None, :]
            off = rr[:, None] * (HP * NT) + h * NT + ct[None, :]
            tm = tl.load(mh_ptr + off, mask=msk, other=_NEG_INF)
            ts = tl.load(sh_ptr + off, mask=msk, other=0.0)
            cmax = tl.max(tm, axis=1)
            nm = tl.maximum(hm, cmax)
            nm_safe = tl.where(nm > _NEG_INF, nm, 0.0)
            hz = hz * tl.exp(hm - nm_safe) + tl.sum(
                tl.exp(tm - nm_safe[:, None]) * ts, axis=1
            )
            hm = nm
        lse_h = tl.where(hm > _NEG_INF, hm, 0.0) + tl.log(hz)
        tl.store(lseu_ptr + rr * HP + h, tl.where(live, lse_h, 0.0), mask=mr)
        if HAS_LSE:
            b = rr // Sq
            s = rr % Sq
            ext = tl.load(
                lse_ptr + b * s_l_b + h * s_l_h + s * s_l_s, mask=mr, other=0.0
            )
            diff = ext - lse_h
            sp = tl.maximum(diff, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(diff)))
            log_mass = tl.where(live, -sp, _NEG_INF)
        else:
            log_mass = tl.where(live, 0.0, _NEG_INF)
        hs = (tl.arange(0, HP) == h)[None, :]
        lm = tl.where(hs, log_mass[:, None], lm)

    mx = tl.max(lm, axis=1)
    shift = tl.where(mx > _NEG_INF, mx, 0.0)
    w = tl.exp(lm - shift[:, None])
    hcols = tl.arange(0, HP)
    hok = hcols < H
    tl.store(
        wh_ptr + rr[:, None] * HP + hcols[None, :], w, mask=mr[:, None] & hok[None, :]
    )
    denest = tl.sum(w, axis=1)
    dlog = tl.log(tl.where(denest > 0.0, denest, 1.0))
    tl.store(dlog_ptr + rr, dlog, mask=mr)


@triton.jit
def _dsa_wloss_kernel(
    sc_ptr,
    mask_ptr,
    vs_ptr,
    ve_ptr,
    kp_ptr,
    tq_ptr,
    tk_ptr,
    idx_ptr,
    lseu_ptr,
    wh_ptr,
    logzq_ptr,
    dlog_ptr,
    mass_ptr,
    acc_ptr,
    Sq,
    Sk,
    Dh,
    NT,
    s_m_b,
    s_m_s,
    s_m_t,
    s_vs_s,
    s_ve_s,
    s_kp_t,
    s_tq_s,
    s_tq_b,
    s_tq_h,
    s_tq_d,
    s_tk_t,
    s_tk_b,
    s_tk_h,
    s_tk_d,
    s_i_b,
    s_i_s,
    s_i_k,
    scale,
    scale_ptr,
    H: tl.constexpr,
    K: tl.constexpr,
    HP: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_DH: tl.constexpr,
    HAS_MASK: tl.constexpr,
    VARLEN: tl.constexpr,
    HAS_KEYPOS: tl.constexpr,
    CAUSAL: tl.constexpr,
    TK_HEAD: tl.constexpr,
    SPARSE: tl.constexpr,
    SCALE_IS_PTR: tl.constexpr,
):
    pid_s = tl.program_id(0)
    bidx = tl.program_id(1)
    pid_t = tl.program_id(2)

    if SCALE_IS_PTR:
        scale = tl.load(scale_ptr)

    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    ms = offs_s < Sq
    cols = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    mt = cols < Sk
    row_ok = ms[:, None] & mt[None, :]
    sbase = bidx * (Sq * Sk)

    sc = tl.load(
        sc_ptr + sbase + offs_s[:, None] * Sk + cols[None, :],
        mask=row_ok,
        other=_NEG_INF,
    )

    if HAS_MASK:
        mv = tl.load(
            mask_ptr + bidx * s_m_b + offs_s[:, None] * s_m_s + cols[None, :] * s_m_t,
            mask=row_ok,
            other=0.0,
        )
        valid = row_ok & (tl.abs(mv) < float("inf"))
        s_kl = sc + mv
    elif VARLEN:
        mv = tl.zeros([BLOCK_S, BLOCK_T], dtype=tl.float32)
        vstart = tl.load(vs_ptr + offs_s * s_vs_s, mask=ms, other=0)
        vend = tl.load(ve_ptr + offs_s * s_ve_s, mask=ms, other=0)
        if HAS_KEYPOS:
            kp = tl.load(kp_ptr + cols * s_kp_t, mask=mt, other=0)
        else:
            kp = cols
        valid = (
            row_ok & (kp[None, :] >= vstart[:, None]) & (kp[None, :] < vend[:, None])
        )
        s_kl = sc
    else:
        mv = tl.zeros([BLOCK_S, BLOCK_T], dtype=tl.float32)
        valid = row_ok & (cols[None, :] <= offs_s[:, None])
        s_kl = sc

    if SPARSE:
        selacc = tl.zeros([BLOCK_S, BLOCK_T], dtype=tl.float32)
        for j in tl.static_range(K):
            ij = tl.load(
                idx_ptr + bidx * s_i_b + offs_s * s_i_s + j * s_i_k, mask=ms, other=0
            ).to(tl.int32)
            vj = tl.load(sc_ptr + sbase + offs_s * Sk + ij, mask=ms, other=_NEG_INF)
            pick = (ij >= 0) & (vj != _NEG_INF)
            selacc = tl.where(
                (cols[None, :] == ij[:, None]) & pick[:, None], 1.0, selacc
            )
        valid = valid & (selacc > 0.5)

    rr = bidx * Sq + offs_s
    logzq = tl.load(logzq_ptr + rr, mask=ms, other=0.0)
    denest = tl.exp(tl.load(dlog_ptr + rr, mask=ms, other=0.0))
    hcols = tl.arange(0, HP)
    hok = (hcols < H)[None, :]
    wv = tl.load(
        wh_ptr + rr[:, None] * HP + hcols[None, :], mask=ms[:, None] & hok, other=0.0
    )
    lv = tl.load(
        lseu_ptr + rr[:, None] * HP + hcols[None, :], mask=ms[:, None] & hok, other=0.0
    )

    index_logp = tl.where(valid, s_kl - logzq[:, None], 0.0)

    praw = tl.zeros([BLOCK_S, BLOCK_T], dtype=tl.float32)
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
        if HAS_MASK:
            t = t + mv
        elif CAUSAL:
            t = tl.where(cols[None, :] <= offs_s[:, None], t, _NEG_INF)
        th = tl.where(valid, t, _NEG_INF)
        hs = (tl.arange(0, HP) == h)[None, :]
        lseu_h = tl.sum(tl.where(hs, lv, 0.0), axis=1)
        w_h = tl.sum(tl.where(hs, wv, 0.0), axis=1)
        ph = tl.exp(th - lseu_h[:, None]) * tl.where(valid, 1.0, 0.0)
        praw = praw + ph * w_h[:, None]

    mass = tl.sum(praw, axis=1)
    # denominator used for the reference's clamp of the probability floor
    thr = _TINY * denest
    lp = tl.log(tl.maximum(praw, thr[:, None]))
    term = tl.where(praw > 0.0, praw * (lp - index_logp), 0.0)
    acc = tl.sum(term, axis=1)
    base = rr * NT + pid_t
    tl.store(mass_ptr + base, mass, mask=ms)
    tl.store(acc_ptr + base, acc, mask=ms)


@triton.jit
def _dsa_wfinal_kernel(
    sc_ptr,
    mass_ptr,
    acc_ptr,
    dlog_ptr,
    idx_ptr,
    topk_ptr,
    valid_ptr,
    out_ptr,
    R,
    NT,
    Sq,
    Sk,
    s_v_b,
    s_v_s,
    s_i_b,
    s_i_s,
    s_i_k,
    s_o_b,
    s_o_s,
    s_o_t,
    coeff,
    coeff_ptr,
    K: tl.constexpr,
    HAS_VALID: tl.constexpr,
    PER_TOKEN: tl.constexpr,
    HAS_LSE: tl.constexpr,
    COEFF_IS_PTR: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_NT: tl.constexpr,
):
    if COEFF_IS_PTR:
        coeff = tl.load(coeff_ptr)
    acc_sum = 0.0
    den = 0.0
    for r0 in range(0, R, BLOCK_R):
        rr = r0 + tl.arange(0, BLOCK_R)
        mr = rr < R
        mass = tl.zeros([BLOCK_R], dtype=tl.float32)
        accv = tl.zeros([BLOCK_R], dtype=tl.float32)
        for c0 in range(0, NT, BLOCK_NT):
            ct = c0 + tl.arange(0, BLOCK_NT)
            msk = mr[:, None] & (ct < NT)[None, :]
            off = rr[:, None] * NT + ct[None, :]
            mass += tl.sum(tl.load(mass_ptr + off, mask=msk, other=0.0), axis=1)
            accv += tl.sum(tl.load(acc_ptr + off, mask=msk, other=0.0), axis=1)
        dlog = tl.load(dlog_ptr + rr, mask=mr, other=0.0)
        if HAS_LSE:
            denom = tl.where(mass > 0.0, mass, 1.0)
        else:
            denom = tl.maximum(mass, _TINY)
        rows = (accv - mass * dlog) / denom
        b = rr // Sq
        s = rr % Sq
        if HAS_VALID:
            f = tl.load(valid_ptr + b * s_v_b + s * s_v_s, mask=mr, other=0).to(
                tl.float32
            )
        else:
            f = tl.where(mr, 1.0, 0.0)
        acc_sum += tl.sum(tl.where(mr, rows * f, 0.0))
        den += tl.sum(tl.where(mr, f, 0.0))
        for j in tl.static_range(K):
            ij = tl.load(
                idx_ptr + b * s_i_b + s * s_i_s + j * s_i_k, mask=mr, other=0
            ).to(tl.int32)
            vj = tl.load(sc_ptr + b * (Sq * Sk) + s * Sk + ij, mask=mr, other=_NEG_INF)
            emit = tl.where(vj == _NEG_INF, -1, ij)
            tl.store(
                topk_ptr + b * s_o_b + s * s_o_s + j * s_o_t,
                emit.to(tl.int64),
                mask=mr,
            )
    if PER_TOKEN:
        res = acc_sum * coeff
    else:
        if HAS_VALID:
            den = tl.maximum(den, 1.0)
        res = acc_sum * coeff / den
    tl.store(out_ptr, res)


def _scalar_arg(x):
    if torch.is_tensor(x):
        if x.numel() == 1:
            return 0.0, x.reshape(()), True
        return 0.0, None, False
    return float(x), None, False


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

    # A whole score row cannot be materialized in one Triton program.
    if Sk > _WIDE_SK:
        return _wide_forward(
            q,
            weights,
            k,
            query,
            key,
            softmax_scale,
            topk,
            loss_coeff,
            mask,
            sparse_loss,
            varlen_starts,
            varlen_ends,
            key_positions,
            query_valid_rows,
            calculate_per_token_loss,
            use_relu,
            non_compressed_lse,
        )

    # teacher query/key: the reference inserts a head axis for the 3-d form
    if query.dim() == 3:
        query = query.unsqueeze(1)
        key = key.unsqueeze(1)
    _, _, H, Dh = query.shape
    s_tq_s, s_tq_b, s_tq_h, s_tq_d = query.stride()
    s_tk_t, s_tk_b, s_tk_h, s_tk_d = key.stride()
    tk_head = key.shape[2] != 1 or H == 1

    K = min(int(topk), Sk)
    per_token = bool(calculate_per_token_loss)

    scale_v, scale_ptr, scale_is_ptr = _scalar_arg(softmax_scale)
    coeff_v, coeff_ptr, coeff_is_ptr = _scalar_arg(loss_coeff)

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
        varlen_starts = varlen_ends = None
        s_vs_s = s_ve_s = 0

    has_keypos = key_positions is not None and varlen
    kp = key_positions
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
        vr = None
        s_v_b, s_v_s = 0, 0

    has_lse = non_compressed_lse is not None
    s_l_b, s_l_h, s_l_s = non_compressed_lse.stride() if has_lse else (0, 0, 0)

    R = B * Sq

    topk_indices = torch.empty((B, Sq, K), device=device, dtype=torch.int64)
    if R == 0 or Sk == 0 or K == 0:
        return topk_indices, torch.zeros((), device=device, dtype=torch.float32)

    # The single-launch path is legal whenever the row denominator is derived
    # from the shape (no query_valid_rows) and loss_coeff is a host scalar.
    fuse = (not has_valid) and (not coeff_is_ptr)

    if fuse:
        out = torch.zeros((), device=device, dtype=torch.float32)
        part = out
        oscale = coeff_v / (1.0 if per_token else float(R))
    else:
        out = torch.empty((), device=device, dtype=torch.float32)
        part = torch.empty(R, device=device, dtype=torch.float32)
        oscale = 0.0

    # selection scores: contiguous [B, Sq, Sk] fp32, the tensor the reference ranks
    sc = torch.empty((B, Sq, Sk), device=device, dtype=torch.float32)

    # dummy pointers for the specialization-disabled branches
    d_f32 = sc
    d_i64 = topk_indices

    BLOCK_S = 16
    BLOCK_T = max(16, triton.next_power_of_2(Sk))
    BLOCK_DI = max(16, min(256, triton.next_power_of_2(Di)))
    BLOCK_DH = max(16, min(256, triton.next_power_of_2(Dh)))

    grid = (triton.cdiv(Sq, BLOCK_S), B)
    with torch_device_fn.device(device):
        _dsa_score_kernel[grid](
            q,
            weights,
            k,
            mask if mask_ok else sc,
            varlen_starts if varlen else d_i64,
            varlen_ends if varlen else d_i64,
            kp if has_keypos else d_i64,
            sc,
            Sq,
            Sk,
            Di,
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
            s_m_b,
            s_m_s,
            s_m_t,
            s_vs_s,
            s_ve_s,
            s_kp_t,
            I=I,
            BLOCK_S=BLOCK_S,
            BLOCK_T=BLOCK_T,
            BLOCK_DI=BLOCK_DI,
            USE_RELU=bool(use_relu),
            HAS_MASK=mask_ok,
            VARLEN=varlen,
            HAS_KEYPOS=has_keypos,
            num_warps=4,
            num_stages=1,
        )

        _, tidx = torch.topk(sc, K, dim=-1)

        _dsa_kl_kernel[grid](
            sc,
            tidx,
            mask if mask_ok else d_f32,
            non_compressed_lse if has_lse else d_f32,
            varlen_starts if varlen else d_i64,
            varlen_ends if varlen else d_i64,
            kp if has_keypos else d_i64,
            query,
            key,
            topk_indices,
            part,
            Sq,
            Sk,
            Dh,
            s_m_b,
            s_m_s,
            s_m_t,
            s_l_b,
            s_l_h,
            s_l_s,
            s_vs_s,
            s_ve_s,
            s_kp_t,
            s_tq_s,
            s_tq_b,
            s_tq_h,
            s_tq_d,
            s_tk_t,
            s_tk_b,
            s_tk_h,
            s_tk_d,
            tidx.stride(0),
            tidx.stride(1),
            tidx.stride(2),
            topk_indices.stride(0),
            topk_indices.stride(1),
            topk_indices.stride(2),
            scale_v,
            scale_ptr if scale_is_ptr else d_f32,
            oscale,
            H=H,
            K=K,
            BLOCK_S=BLOCK_S,
            BLOCK_T=BLOCK_T,
            BLOCK_DH=BLOCK_DH,
            HAS_MASK=mask_ok,
            VARLEN=varlen,
            HAS_KEYPOS=has_keypos,
            CAUSAL=(not mask_ok and not varlen),
            HAS_LSE=has_lse,
            TK_HEAD=tk_head,
            SPARSE=bool(sparse_loss),
            SCALE_IS_PTR=scale_is_ptr,
            FUSE_FINAL=fuse,
            num_warps=4,
            num_stages=1,
        )

        if not fuse:
            _dsa_final_kernel[(1,)](
                part,
                vr if has_valid else d_i64,
                out,
                R,
                Sq,
                s_v_b,
                s_v_s,
                coeff_v,
                coeff_ptr if coeff_is_ptr else d_f32,
                HAS_VALID=has_valid,
                PER_TOKEN=per_token,
                COEFF_IS_PTR=coeff_is_ptr,
                BLOCK=1024,
                num_warps=4,
                num_stages=1,
            )
    return topk_indices, out


def _wide_forward(
    q,
    weights,
    k,
    query,
    key,
    softmax_scale,
    topk,
    loss_coeff,
    mask,
    sparse_loss,
    varlen_starts,
    varlen_ends,
    key_positions,
    query_valid_rows,
    calculate_per_token_loss,
    use_relu,
    non_compressed_lse,
):
    Sq, B, I, Di = q.shape
    Sk = k.shape[0]
    device = q.device

    if query.dim() == 3:
        query = query.unsqueeze(1)
        key = key.unsqueeze(1)
    _, _, H, Dh = query.shape
    s_tq_s, s_tq_b, s_tq_h, s_tq_d = query.stride()
    s_tk_t, s_tk_b, s_tk_h, s_tk_d = key.stride()
    tk_head = key.shape[2] != 1 or H == 1

    K = min(int(topk), Sk)
    per_token = bool(calculate_per_token_loss)

    scale_v, scale_ptr, scale_is_ptr = _scalar_arg(softmax_scale)
    coeff_v, coeff_ptr, coeff_is_ptr = _scalar_arg(loss_coeff)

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
        varlen_starts = varlen_ends = None
        s_vs_s = s_ve_s = 0

    has_keypos = key_positions is not None and varlen
    kp = key_positions
    s_kp_t = kp.stride(0) if has_keypos else 0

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
        vr = None
        s_v_b, s_v_s = 0, 0

    has_lse = non_compressed_lse is not None
    s_l_b, s_l_h, s_l_s = non_compressed_lse.stride() if has_lse else (0, 0, 0)

    R = B * Sq
    HP = triton.next_power_of_2(H) if H > 1 else 1

    topk_indices = torch.empty((B, Sq, K), device=device, dtype=torch.int64)
    out = torch.empty((), device=device, dtype=torch.float32)
    if R == 0 or Sk == 0 or K == 0:
        return topk_indices, torch.zeros((), device=device, dtype=torch.float32)

    BLOCK_S = 16
    BLOCK_T = 256
    BLOCK_DI = max(16, min(256, triton.next_power_of_2(Di)))
    BLOCK_DH = max(16, min(256, triton.next_power_of_2(Dh)))
    BLOCK_NT = 128
    BLOCK_R = 128
    NT = triton.cdiv(Sk, BLOCK_T)

    sc = torch.empty((B, Sq, Sk), device=device, dtype=torch.float32)
    mi = torch.empty(R * NT, device=device, dtype=torch.float32)
    si = torch.empty(R * NT, device=device, dtype=torch.float32)
    mh = torch.empty(R * HP * NT, device=device, dtype=torch.float32)
    sh = torch.empty(R * HP * NT, device=device, dtype=torch.float32)
    lseu = torch.empty(R * HP, device=device, dtype=torch.float32)
    whb = torch.empty(R * HP, device=device, dtype=torch.float32)
    logzqb = torch.empty(R, device=device, dtype=torch.float32)
    dlogb = torch.empty(R, device=device, dtype=torch.float32)
    massb = torch.empty(R * NT, device=device, dtype=torch.float32)
    accb = torch.empty(R * NT, device=device, dtype=torch.float32)

    d_f32 = sc
    d_i64 = topk_indices

    g_s = triton.cdiv(Sq, BLOCK_S)
    grid = (g_s, B, NT)
    causal = not mask_ok and not varlen

    with torch_device_fn.device(device):
        _dsa_wscore_kernel[grid](
            q,
            weights,
            k,
            mask if mask_ok else d_f32,
            varlen_starts if varlen else d_i64,
            varlen_ends if varlen else d_i64,
            kp if has_keypos else d_i64,
            sc,
            Sq,
            Sk,
            Di,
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
            s_m_b,
            s_m_s,
            s_m_t,
            s_vs_s,
            s_ve_s,
            s_kp_t,
            I=I,
            BLOCK_S=BLOCK_S,
            BLOCK_T=BLOCK_T,
            BLOCK_DI=BLOCK_DI,
            USE_RELU=bool(use_relu),
            HAS_MASK=mask_ok,
            VARLEN=varlen,
            HAS_KEYPOS=has_keypos,
            num_warps=4,
            num_stages=1,
        )

        _, tidx = torch.topk(sc, K, dim=-1)

        _dsa_wstats_kernel[grid](
            sc,
            mask if mask_ok else d_f32,
            varlen_starts if varlen else d_i64,
            varlen_ends if varlen else d_i64,
            kp if has_keypos else d_i64,
            query,
            key,
            tidx,
            mi,
            si,
            mh,
            sh,
            Sq,
            Sk,
            Dh,
            NT,
            s_m_b,
            s_m_s,
            s_m_t,
            s_vs_s,
            s_ve_s,
            s_kp_t,
            s_tq_s,
            s_tq_b,
            s_tq_h,
            s_tq_d,
            s_tk_t,
            s_tk_b,
            s_tk_h,
            s_tk_d,
            tidx.stride(0),
            tidx.stride(1),
            tidx.stride(2),
            scale_v,
            scale_ptr if scale_is_ptr else d_f32,
            H=H,
            K=K,
            HP=HP,
            BLOCK_S=BLOCK_S,
            BLOCK_T=BLOCK_T,
            BLOCK_DH=BLOCK_DH,
            HAS_MASK=mask_ok,
            VARLEN=varlen,
            HAS_KEYPOS=has_keypos,
            CAUSAL=causal,
            TK_HEAD=tk_head,
            SPARSE=bool(sparse_loss),
            SCALE_IS_PTR=scale_is_ptr,
            num_warps=4,
            num_stages=1,
        )

        _dsa_wcomb_kernel[(triton.cdiv(R, BLOCK_R),)](
            mi,
            si,
            mh,
            sh,
            non_compressed_lse if has_lse else d_f32,
            logzqb,
            lseu,
            whb,
            dlogb,
            R,
            NT,
            Sq,
            s_l_b,
            s_l_h,
            s_l_s,
            H=H,
            HP=HP,
            HAS_LSE=has_lse,
            BLOCK_R=BLOCK_R,
            BLOCK_NT=BLOCK_NT,
            num_warps=4,
            num_stages=1,
        )

        _dsa_wloss_kernel[grid](
            sc,
            mask if mask_ok else d_f32,
            varlen_starts if varlen else d_i64,
            varlen_ends if varlen else d_i64,
            kp if has_keypos else d_i64,
            query,
            key,
            tidx,
            lseu,
            whb,
            logzqb,
            dlogb,
            massb,
            accb,
            Sq,
            Sk,
            Dh,
            NT,
            s_m_b,
            s_m_s,
            s_m_t,
            s_vs_s,
            s_ve_s,
            s_kp_t,
            s_tq_s,
            s_tq_b,
            s_tq_h,
            s_tq_d,
            s_tk_t,
            s_tk_b,
            s_tk_h,
            s_tk_d,
            tidx.stride(0),
            tidx.stride(1),
            tidx.stride(2),
            scale_v,
            scale_ptr if scale_is_ptr else d_f32,
            H=H,
            K=K,
            HP=HP,
            BLOCK_S=BLOCK_S,
            BLOCK_T=BLOCK_T,
            BLOCK_DH=BLOCK_DH,
            HAS_MASK=mask_ok,
            VARLEN=varlen,
            HAS_KEYPOS=has_keypos,
            CAUSAL=causal,
            TK_HEAD=tk_head,
            SPARSE=bool(sparse_loss),
            SCALE_IS_PTR=scale_is_ptr,
            num_warps=4,
            num_stages=1,
        )

        _dsa_wfinal_kernel[(1,)](
            sc,
            massb,
            accb,
            dlogb,
            tidx,
            topk_indices,
            vr if has_valid else d_i64,
            out,
            R,
            NT,
            Sq,
            Sk,
            s_v_b,
            s_v_s,
            tidx.stride(0),
            tidx.stride(1),
            tidx.stride(2),
            topk_indices.stride(0),
            topk_indices.stride(1),
            topk_indices.stride(2),
            coeff_v,
            coeff_ptr if coeff_is_ptr else d_f32,
            K=K,
            HAS_VALID=has_valid,
            PER_TOKEN=per_token,
            HAS_LSE=has_lse,
            COEFF_IS_PTR=coeff_is_ptr,
            BLOCK_R=BLOCK_R,
            BLOCK_NT=BLOCK_NT,
            num_warps=4,
            num_stages=1,
        )
    return topk_indices, out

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


"""Iluvatar compatibility for long FP16 Sinkhorn projections."""

from functools import lru_cache

import torch

from flag_train.megatron.fused_sinkhorn import (
    _fits_triton_tile,
    _prepare_sinkhorn,
    _project_torch,
)
from flag_train.megatron.fused_sinkhorn import fused_sinkhorn as _generic

__all__ = ["fused_sinkhorn"]


_COMPILED_MIN_ITERATIONS = 10


@lru_cache(maxsize=1)
def _compiled_project():
    # Iteration counts vary at runtime. Let Dynamo fall back after cache exhaustion.
    return torch.compile(_project_torch, dynamic=True)


class _CompiledSinkhorn(torch.autograd.Function):
    """Compatibility path for long low-precision normalization chains."""

    @staticmethod
    def forward(ctx, logits, num_iterations, eps):
        ctx.save_for_backward(logits)
        ctx.num_iterations = num_iterations
        ctx.eps = eps
        return _compiled_project()(logits.detach(), num_iterations, eps)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        (logits,) = ctx.saved_tensors
        with torch.enable_grad():
            source = logits.detach().requires_grad_(True)
            output = _compiled_project()(source, ctx.num_iterations, ctx.eps)
            (grad,) = torch.autograd.grad(output, source, grad_output)
        return grad, None, None


def fused_sinkhorn(input_logits, num_iterations, eps=1e-6):
    """Keep the generic kernels outside the FP16 long-chain compatibility path."""
    if input_logits.dtype != torch.float16:
        return _generic(input_logits, num_iterations, eps)
    logits, iterations, eps = _prepare_sinkhorn(input_logits, num_iterations, eps)
    if (
        iterations >= _COMPILED_MIN_ITERATIONS
        and logits.shape[-1] >= 8
        and _fits_triton_tile(logits, iterations)
        and logits.numel()
    ):
        return _CompiledSinkhorn.apply(logits, iterations, eps)
    return _generic(logits, iterations, eps)

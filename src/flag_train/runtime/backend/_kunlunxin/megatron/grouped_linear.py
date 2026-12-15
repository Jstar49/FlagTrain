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

"""Grouped linear with Kunlunxin's native low-precision GEMM rounding."""

import torch

from flag_train.megatron.grouped_linear import grouped_linear as _grouped_linear

__all__ = ["grouped_linear"]


def grouped_linear(inp, m_splits, weights, biases=None):
    if biases is None or inp.dtype not in (torch.float16, torch.bfloat16):
        return _grouped_linear(inp, m_splits, weights, biases)
    if inp.shape[0] == 0 or weights.shape[1] == 0:
        return inp.new_empty((inp.shape[0], weights.shape[1]))

    # On P800 the low-precision GEMM rounds before the bias is added.
    sizes = m_splits.tolist() if torch.is_tensor(m_splits) else m_splits
    chunks = inp.split(sizes)
    return torch.cat(
        [
            torch.mm(chunk, weights[i].T).add_(biases[i])
            for i, chunk in enumerate(chunks)
        ]
    )

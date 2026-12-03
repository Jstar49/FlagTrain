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

"""NVIDIA forward baseline using Transformer Engine's output-only L2 JIT helper."""

from functools import lru_cache

import torch
from torch._dynamo import config as dynamo_config

OP_NAME = "l2_normalization"
DTYPES = (torch.float32, torch.float16, torch.bfloat16)
IS_INPLACE = False

_EPS = 1e-6
_SHAPES = (
    (8, 64),
    (32, 128),
    (2, 16, 80),
    (1, 1),
    (31, 127),
    (128, 768),
    (512, 1024),
    (8, 128, 1536),
    (2048, 4096),
)


@lru_cache(maxsize=1)
def _upstream():
    from transformer_engine.pytorch.jit import l2normalization_fused

    return l2normalization_fused


def native():
    return _upstream()


def grid():
    return [{"shape": shape} for shape in _SHAPES]


def build_inputs(binding, dtype, device):
    shape = binding["shape"]
    rng = torch.Generator().manual_seed(42)
    x = torch.randn(shape, generator=rng, dtype=torch.float32).to(
        device=device, dtype=dtype
    )
    args = (x, _EPS)
    with dynamo_config.patch(
        recompile_limit=len(_SHAPES) * len(DTYPES), fail_on_recompile_limit_hit=True
    ):
        _upstream()(*args)
    return args, {}


def key_shape(binding):
    return list(binding["shape"])


def config(binding, dtype):
    shape = binding["shape"]
    return {
        "inputs": {
            "x": {"shape": list(shape), "dtype": str(dtype)},
            "eps": {"scalar": _EPS},
        },
        "stage": "forward",
    }

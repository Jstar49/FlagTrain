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


"""Time dsa_indexer_loss_auto_scaler using the same workload and reference as correctness."""

from functools import partial

import pytest
import torch

import flag_train
from benchmark.base import GenericBenchmark
from benchmark.cases import BenchmarkCasePlan
from benchmark.conftest import Config
from benchmark.consts import BenchMode
from tests.megatron.test_dsa_indexer_loss_auto_scaler import (
    CASES,
    DTYPES,
    OP_NAME,
    make_inputs,
    reference,
)


class OperatorBenchmark(GenericBenchmark):
    def set_more_shapes(self):
        return []

    def set_shapes(self, shape_file=None):
        self.shapes = [()]


def _shapes(case):
    n = case.rows
    h = case.width
    return {"output": [n, h], "indexer_loss": [], "loss_scale": []}


def _params(case):
    mode = case.variant
    return dict(loss_scale=1.0 if mode == "default" else 2.5)


def _plans(_shape, _dtype, *, stage):
    for case in CASES:
        if not case.correctness_only:
            yield BenchmarkCasePlan(
                shape=_shapes(case),
                params={**_params(case), "variant": case.variant, "stage": stage},
                builder_args=(case,),
            )


def _build(plan, dtype, device):
    output, loss, scale = make_inputs(plan.builder_args[0], dtype, device)
    return output.requires_grad_(), loss.requires_grad_(), {"loss_scale": scale}


def _run_benchmark(*, is_backward):
    bench = OperatorBenchmark(
        op_name=OP_NAME,
        torch_op=reference,
        dtypes=list(DTYPES),
        is_backward=is_backward,
        case_fn=partial(_plans, stage="backward" if is_backward else "forward"),
        build_inputs_fn=_build,
    )
    bench.set_train(flag_train.megatron.dsa_indexer_loss_auto_scaler)
    bench.run()


@pytest.mark.dsa_indexer_loss_auto_scaler
def test_dsa_indexer_loss_auto_scaler_benchmark(monkeypatch):
    # Forward only saves autograd state and aliases the input.
    monkeypatch.setattr(Config, "mode", BenchMode.WRAPPER)
    with torch.enable_grad():
        _run_benchmark(is_backward=False)


@pytest.mark.dsa_indexer_loss_auto_scaler_backward
def test_dsa_indexer_loss_auto_scaler_backward_benchmark():
    _run_benchmark(is_backward=True)

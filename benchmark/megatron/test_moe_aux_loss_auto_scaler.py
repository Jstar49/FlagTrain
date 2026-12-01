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


"""Time the host-side autograd setup in the MoE aux-loss scaler forward."""

import pytest
import torch

import flag_train
from benchmark.base import GenericBenchmark
from benchmark.cases import BenchmarkCasePlan
from benchmark.conftest import Config
from benchmark.consts import BenchMode
from tests.megatron.test_moe_aux_loss_auto_scaler import reference
from tests.megatron.test_moe_aux_loss_auto_scaler_backward import DTYPES

OP_NAME = "moe_aux_loss_auto_scaler"


class OperatorBenchmark(GenericBenchmark):
    def set_shapes(self, shape_file=None):
        self.shapes = [(1024, 256)]


def _cases(shape, _dtype):
    yield BenchmarkCasePlan(
        shape={"output": list(shape), "aux_loss": []},
        params={"stage": "forward"},
        builder_args=(shape,),
    )


def _build_inputs(plan, dtype, device):
    (shape,) = plan.builder_args
    output = torch.empty(shape, dtype=dtype, device=device, requires_grad=True)
    aux_loss = torch.zeros((), dtype=dtype, device=device, requires_grad=True)
    return output, aux_loss


@pytest.mark.moe_aux_loss_auto_scaler
def test_moe_aux_loss_auto_scaler_benchmark(monkeypatch):
    # Forward saves autograd state and returns the input without a device kernel.
    monkeypatch.setattr(Config, "mode", BenchMode.WRAPPER)
    bench = OperatorBenchmark(
        op_name=OP_NAME,
        torch_op=reference,
        dtypes=list(DTYPES),
        case_fn=_cases,
        build_inputs_fn=_build_inputs,
    )
    bench.set_train(flag_train.megatron.moe_aux_loss_auto_scaler)
    with torch.enable_grad():
        bench.run()

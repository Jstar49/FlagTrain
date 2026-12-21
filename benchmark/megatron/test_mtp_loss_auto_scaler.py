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


"""Time the MTP loss scaler autograd setup and backward separately."""

from functools import partial

import pytest
import torch

import flag_train
from benchmark.base import GenericBenchmark
from benchmark.cases import BenchmarkCasePlan
from benchmark.conftest import Config
from benchmark.consts import BenchMode
from tests.megatron.test_mtp_loss_auto_scaler import (
    DTYPES,
    OP_NAME,
    WORKLOADS,
    make_inputs,
    reference,
)


class MTPLossAutoScalerBenchmark(GenericBenchmark):
    def set_shapes(self, shape_file=None):
        self.shapes = list(WORKLOADS)

    def set_more_shapes(self):
        return []


def _cases(workload, dtype, *, stage):
    shape, scale = workload
    yield BenchmarkCasePlan(
        shape={"output": list(shape), "mtp_loss": [], "loss_scale": []},
        params={"loss_scale": scale, "stage": stage},
        builder_args=(shape, scale),
    )


def _build_inputs(plan, dtype, device):
    shape, scale = plan.builder_args
    output, mtp_loss, scale = make_inputs(shape, dtype, device, scale)
    return output.requires_grad_(), mtp_loss.requires_grad_(), {"loss_scale": scale}


def _run_benchmark(*, is_backward):
    bench = MTPLossAutoScalerBenchmark(
        op_name=OP_NAME,
        torch_op=reference,
        dtypes=list(DTYPES),
        is_backward=is_backward,
        case_fn=partial(_cases, stage="backward" if is_backward else "forward"),
        build_inputs_fn=_build_inputs,
    )
    bench.set_train(flag_train.megatron.mtp_loss_auto_scaler)
    bench.run()


@pytest.mark.mtp_loss_auto_scaler
def test_mtp_loss_auto_scaler_perf(monkeypatch):
    # Forward only saves autograd state and aliases the input.
    monkeypatch.setattr(Config, "mode", BenchMode.WRAPPER)
    with torch.enable_grad():
        _run_benchmark(is_backward=False)


@pytest.mark.mtp_loss_auto_scaler_backward
def test_mtp_loss_auto_scaler_backward_perf():
    _run_benchmark(is_backward=True)

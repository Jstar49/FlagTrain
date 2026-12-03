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


"""Time the in-place MLA RoPE forward and its input gradient."""

import math
import statistics
import time
from functools import partial

import pytest
import torch

import flag_train
from benchmark.base import GenericBenchmark
from benchmark.cases import BenchmarkCasePlan
from benchmark.conftest import Config
from tests.megatron.test_fused_mla_rope_inplace import (
    CASES,
    DTYPES,
    OP_NAME,
    _torch_reference,
    make_inputs,
    reference,
)


class MLARoPEBenchmark(GenericBenchmark):
    def set_shapes(self, shape_file=None):
        self.shapes = [()]


class OperatorBenchmark(MLARoPEBenchmark):
    def _prepare_profile_call(self, case):
        args, kwargs = self.unpack_to_args_kwargs(self.build_inputs(case))
        buffers = [args[0].clone() for _ in range(Config.profile_iterations)]
        captures = iter(buffers)
        return lambda: self.train_op(next(captures), *args[1:], **kwargs)

    def _warmup_profile_case(self, case):
        args, kwargs = self.unpack_to_args_kwargs(self.build_inputs(case))
        tensor = args[0]
        original = tensor.clone()
        for _ in range(Config.profile_warmup):
            tensor.copy_(original)
            self.train_op(*args, **kwargs)
        torch.get_device_module(tensor.device).synchronize()

    def get_latency(self, op, *args, _reference_candidate=False, **kwargs):
        t = args[0]
        original = t.clone()
        device = torch.get_device_module(t.device)
        if Config.mode.value == "cudagraph":
            pytest.fail(
                "In-place RoPE requires timing with restoration outside each sample"
            )
        wall_time = Config.mode.value in ("operator", "wrapper")

        def call_on_original():
            t.copy_(original)
            op(*args, **kwargs)

        def measure(count):
            if wall_time:
                samples = []
                for _ in range(count):
                    t.copy_(original)
                    device.synchronize()
                    start = time.perf_counter()
                    op(*args, **kwargs)
                    device.synchronize()
                    samples.append((time.perf_counter() - start) * 1000)
                return samples

            samples = []
            # Bound the number of outstanding device events for long budgets.
            pairs = [
                (device.Event(enable_timing=True), device.Event(enable_timing=True))
                for _ in range(min(count, 64))
            ]
            while len(samples) < count:
                batch = pairs[: count - len(samples)]
                for start, end in batch:
                    t.copy_(original)
                    start.record()
                    op(*args, **kwargs)
                    end.record()
                device.synchronize()
                samples.extend(start.elapsed_time(end) for start, end in batch)
            return samples

        try:
            # Exclude lazy compilation and estimate the cost of one call in ms.
            call_on_original()
            device.synchronize()
            estimate = statistics.median(measure(5))
            assert math.isfinite(estimate) and estimate > 0
            for _ in range(max(0, int(Config.warm_up / estimate))):
                call_on_original()
            device.synchronize()
            samples = measure(max(1, int(Config.repetition / estimate)))
            latency = statistics.median(samples)
            assert math.isfinite(latency) and latency > 0
            return latency
        finally:
            t.copy_(original)


def _shapes(case):
    n = case.rows
    h = case.width
    mode = case.variant
    return {
        "t": [n, 2, 3, h + 8] if mode == "dense" else [n, 3, h + 8],
        "cos": [2 * n, 1, 1, h],
        "sin": [2 * n, 1, 1, h],
        "cu_seqlens_q": None if mode == "dense" else [3],
    }


def _params(case):
    h = case.width
    mode = case.variant
    return dict(
        nope_dim=8,
        emb_dim=h,
        cp_rank=0,
        cp_size=1,
        rotary_interleaved=False,
        inverse=False,
        remove_interleaving=mode == "packed",
        position_ids=None,
    )


def _plans(_shape, _dtype, *, stage="call"):
    for case in CASES:
        if not case.correctness_only:
            yield BenchmarkCasePlan(
                shape=_shapes(case),
                params={**_params(case), "variant": case.variant, "stage": stage},
                builder_args=(case,),
            )


def _build(plan, dtype, device):
    args = make_inputs(plan.builder_args[0], dtype, device)
    return args


@pytest.mark.fused_mla_rope_inplace
def test_fused_mla_rope_inplace_benchmark():
    bench = OperatorBenchmark(
        op_name=OP_NAME,
        torch_op=reference,
        dtypes=list(DTYPES),
        is_backward=False,
        case_fn=_plans,
        build_inputs_fn=_build,
    )
    bench.op_name = OP_NAME
    bench.set_train(flag_train.megatron.fused_mla_rope_inplace)
    bench.run()


def _build_backward(plan, dtype, device):
    t, *rope_args = _build(plan, dtype, device)
    # Only t needs differentiation. RoPE tables and metadata are constants.
    return t, {"rope_args": rope_args}


def _apply_rope(op, t, rope_args):
    # The forward writes in place; make a non-leaf copy before building its graph.
    return op(t.clone(), *rope_args)


@pytest.mark.fused_mla_rope_inplace_backward
def test_fused_mla_rope_inplace_backward_benchmark():
    bench = MLARoPEBenchmark(
        op_name=OP_NAME,
        torch_op=partial(_apply_rope, _torch_reference),
        dtypes=list(DTYPES),
        is_backward=True,
        case_fn=partial(_plans, stage="backward"),
        build_inputs_fn=_build_backward,
    )
    bench.set_train(partial(_apply_rope, flag_train.megatron.fused_mla_rope_inplace))
    bench.run()

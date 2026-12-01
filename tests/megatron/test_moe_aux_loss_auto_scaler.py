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


import pytest
import torch

import flag_train
from flag_train.testing import assert_equal

from .test_moe_aux_loss_auto_scaler_backward import MoEAuxLossAutoScaler
from .test_moe_aux_loss_auto_scaler_backward import reference as backward_reference


class _TorchAuxLossAutoScaler(torch.autograd.Function):
    @staticmethod
    def forward(ctx, output, aux_loss, loss_scale):
        ctx.save_for_backward(aux_loss)
        ctx.loss_scale = loss_scale
        return output

    @staticmethod
    def backward(ctx, grad_output):
        (aux_loss,) = ctx.saved_tensors
        grad_output, grad_aux = backward_reference(
            grad_output, aux_loss, ctx.loss_scale
        )
        return grad_output, grad_aux, None


def reference(output, aux_loss, loss_scale=None):
    if MoEAuxLossAutoScaler is not None and loss_scale is None:
        return MoEAuxLossAutoScaler.apply(output, aux_loss)
    return _TorchAuxLossAutoScaler.apply(output, aux_loss, loss_scale)


@pytest.mark.moe_aux_loss_auto_scaler
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mode", ["default", "scalar", "updated_tensor"])
def test_moe_aux_loss_auto_scaler(dtype, mode, monkeypatch):
    device = flag_train.device
    values = torch.arange(12, device=device, dtype=torch.float32)
    output = values.to(dtype).reshape(3, 4).t().requires_grad_()
    aux_loss = torch.ones((2, 1), device=device, dtype=dtype, requires_grad=True)
    if mode == "default":
        if MoEAuxLossAutoScaler is not None:
            monkeypatch.setattr(MoEAuxLossAutoScaler, "main_loss_backward_scale", None)
        scale, expected_scale = None, 1.0
    elif mode == "scalar":
        scale, expected_scale = 2.5, 2.5
    else:
        scale = torch.tensor(1.0, device=device)
        expected_scale = 3.0

    expected = reference(output.detach().clone(), aux_loss.detach(), scale)
    actual = flag_train.megatron.moe_aux_loss_auto_scaler(output, aux_loss, scale)

    assert actual.data_ptr() == output.data_ptr()
    assert actual.stride() == output.stride()
    assert_equal(actual, expected)
    if mode == "updated_tensor":
        scale.fill_(expected_scale)
    grad = values.to(dtype).reshape(actual.shape)
    actual.backward(grad)
    assert_equal(output.grad, grad)
    assert_equal(aux_loss.grad, torch.full_like(aux_loss, expected_scale))

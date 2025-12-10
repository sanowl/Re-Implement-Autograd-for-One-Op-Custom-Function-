import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import gradcheck

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from custom_ops.custom_log_softmax import custom_log_softmax


def test_log_softmax_gradcheck():
    torch.manual_seed(0)
    input_tensor = torch.randn(3, 4, dtype=torch.double, requires_grad=True)

    def func(inp: torch.Tensor) -> torch.Tensor:
        return custom_log_softmax(inp, dim=-1)

    assert gradcheck(func, (input_tensor,), eps=1e-6, atol=1e-4)


class TinyNet(nn.Module):
    def __init__(self, in_features: int = 6, hidden: int = 10, num_classes: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.Tanh(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _run_step(model: nn.Module, inputs: torch.Tensor, targets: torch.Tensor, use_custom: bool) -> tuple[torch.Tensor, list[torch.Tensor]]:
    model.zero_grad()
    logits = model(inputs)
    if use_custom:
        log_probs = custom_log_softmax(logits, dim=-1)
    else:
        log_probs = F.log_softmax(logits, dim=-1)
    loss = F.nll_loss(log_probs, targets)
    loss.backward()
    grads = [param.grad.detach().clone() for param in model.parameters()]
    return loss.detach(), grads


def test_custom_log_softmax_matches_builtin_in_toy_network():
    torch.manual_seed(42)
    model_builtin = TinyNet()
    model_custom = TinyNet()
    model_custom.load_state_dict(model_builtin.state_dict())

    batch_size = 5
    inputs = torch.randn(batch_size, 6)
    targets = torch.randint(0, 4, (batch_size,), dtype=torch.long)

    builtin_loss, builtin_grads = _run_step(model_builtin, inputs.clone(), targets.clone(), use_custom=False)
    custom_loss, custom_grads = _run_step(model_custom, inputs.clone(), targets.clone(), use_custom=True)

    torch.testing.assert_close(custom_loss, builtin_loss, rtol=1e-6, atol=1e-6)
    for grad_custom, grad_builtin in zip(custom_grads, builtin_grads):
        torch.testing.assert_close(grad_custom, grad_builtin, rtol=1e-6, atol=1e-6)

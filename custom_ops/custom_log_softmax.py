"""Custom autograd implementation of a numerically stable log-softmax."""
from __future__ import annotations

import torch


class LogSoftmaxFunction(torch.autograd.Function):
    """Numerically stable log-softmax with manual backward."""

    @staticmethod
    def forward(ctx, input: torch.Tensor, dim: int = -1) -> torch.Tensor:
        if not torch.is_floating_point(input):
            raise TypeError("log_softmax only supports floating point tensors")
        log_sum_exp = torch.logsumexp(input, dim=dim, keepdim=True)
        log_softmax = input - log_sum_exp
        softmax = log_softmax.exp()
        ctx.save_for_backward(softmax)
        ctx.dim = dim
        return log_softmax

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        (softmax,) = ctx.saved_tensors
        dim = ctx.dim
        grad_sum = grad_output.sum(dim=dim, keepdim=True)
        grad_input = grad_output - softmax * grad_sum
        return grad_input, None


def custom_log_softmax(input: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Convenience wrapper around :class:`LogSoftmaxFunction`."""

    return LogSoftmaxFunction.apply(input, dim)


__all__ = ["custom_log_softmax", "LogSoftmaxFunction"]

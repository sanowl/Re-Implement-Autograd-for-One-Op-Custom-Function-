"""Custom autograd operators."""
from .custom_log_softmax import custom_log_softmax, LogSoftmaxFunction

__all__ = ["custom_log_softmax", "LogSoftmaxFunction"]

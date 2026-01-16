from __future__ import annotations
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from monitor.metrics import ChannelStats


class HookHandle:
    def __init__(self, handle):
        self.handle = handle

    def remove(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


def is_tracked_activation_module(m: nn.Module) -> bool:
    # Track ReLU outputs; easiest to interpret sparsity/energy.
    return isinstance(m, nn.ReLU)


def collect_named_modules(model: nn.Module) -> Dict[str, nn.Module]:
    return dict(model.named_modules())


def install_activation_and_grad_hooks(
    model: nn.Module,
    stats: Dict[str, ChannelStats],
    tracked: List[Tuple[str, nn.Module]],
) -> List[HookHandle]:
    """
    For each tracked module (ReLU), hook its output 'act'.
    Only collect stats during training/autograd-enabled forward.
    Also register a backward hook on the output tensor to accumulate grad stats.
    """
    handles: List[HookHandle] = []

    def make_fwd_hook(name: str):
        def fwd_hook(_module, _inp, out):
            # ---- Key fix: skip during eval/no_grad to avoid:
            # (1) RuntimeError on register_hook
            # (2) contaminating training stats with eval activations
            if not torch.is_grad_enabled():
                return

            if not torch.is_tensor(out):
                return
            if out.dim() != 4:
                return

            c = out.shape[1]
            if name not in stats:
                stats[name] = ChannelStats.create(num_channels=c)

            # activation stats
            stats[name].update_act(out)

            # grad stats (only if this tensor will actually receive grad)
            if out.requires_grad:
                def grad_hook(grad):
                    if grad is None:
                        return
                    stats[name].update_grad(grad)

                out.register_hook(grad_hook)

        return fwd_hook

    for name, m in tracked:
        h = m.register_forward_hook(make_fwd_hook(name))
        handles.append(HookHandle(h))

    return handles

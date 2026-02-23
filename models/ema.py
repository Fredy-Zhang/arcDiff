"""
Exponential Moving Average (EMA) for diffusion model weights.

Maintains a shadow copy of parameters updated each training step
for more stable sampling.

Based on DDIM (https://github.com/ermongroup/ddim):
  Song et al., "Denoising Diffusion Implicit Models", ICLR 2021.
"""

import torch.nn as nn


class EMAHelper:
    """
    EMA of model parameters: shadow = (1 - μ) * param + μ * shadow.

    Works with nn.DataParallel; operates on .module when wrapped.
    """

    def __init__(self, mu: float = 0.999) -> None:
        self.mu = mu
        self.shadow: dict[str, "torch.Tensor"] = {}

    def register(self, module: nn.Module) -> None:
        """Initialize shadow from current parameters."""
        m = module.module if isinstance(module, nn.DataParallel) else module
        for name, param in m.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, module: nn.Module) -> None:
        """Update shadow: shadow = (1-μ)*param + μ*shadow."""
        m = module.module if isinstance(module, nn.DataParallel) else module
        for name, param in m.named_parameters():
            if param.requires_grad:
                self.shadow[name].data = (
                    (1.0 - self.mu) * param.data + self.mu * self.shadow[name].data
                )

    def ema(self, module: nn.Module) -> None:
        """Copy shadow weights into module parameters."""
        m = module.module if isinstance(module, nn.DataParallel) else module
        for name, param in m.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.shadow[name].data)

    def ema_copy(self, module: nn.Module) -> nn.Module:
        """Return a new module with EMA weights (for sampling)."""
        m = module.module if isinstance(module, nn.DataParallel) else module
        device = getattr(m.config, "device", next(m.parameters()).device)
        module_copy = type(m)(m.config).to(device)
        module_copy.load_state_dict(m.state_dict())
        if isinstance(module, nn.DataParallel):
            module_copy = nn.DataParallel(module_copy)
        self.ema(module_copy)
        return module_copy

    def state_dict(self) -> dict:
        """Return shadow dict for checkpointing."""
        return self.shadow

    def load_state_dict(self, state_dict: dict) -> None:
        """Load shadow from checkpoint."""
        self.shadow = state_dict

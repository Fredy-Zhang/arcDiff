"""
arcDiff function utilities: optimizers, losses, denoising, checkpoints.

Based on DDIM (https://github.com/ermongroup/ddim):
  Song et al., "Denoising Diffusion Implicit Models", ICLR 2021.
"""

import torch.optim as optim


def get_optimizer(config, parameters):
    """
    Build optimizer from config.

    Args:
        config: Config namespace with optim.lr, optim.optimizer, etc.
        parameters: Model parameters to optimize.

    Returns:
        Optimizer instance.

    Raises:
        NotImplementedError: If optimizer type is not supported.
    """
    opt_name = config.optim.optimizer
    lr = config.optim.lr
    wd = getattr(config.optim, "weight_decay", 0.0)

    if opt_name == "Adam":
        return optim.Adam(
            parameters,
            lr=lr,
            weight_decay=wd,
            betas=(config.optim.beta1, 0.999),
            amsgrad=getattr(config.optim, "amsgrad", False),
            eps=config.optim.eps,
        )
    if opt_name == "RMSProp":
        return optim.RMSprop(parameters, lr=lr, weight_decay=wd)
    if opt_name == "SGD":
        return optim.SGD(parameters, lr=lr, momentum=0.9)

    raise NotImplementedError(f"Optimizer '{opt_name}' not supported")

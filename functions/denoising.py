"""
arcDiff denoising (reverse diffusion) samplers.

Implements ODE-style generalized steps and DDPM steps for sampling
from the trained diffusion model. Supports arc reparameterization
with dual (noise + image) model output.

Based on DDIM (https://github.com/ermongroup/ddim):
  Song et al., "Denoising Diffusion Implicit Models", ICLR 2021.
"""

from __future__ import annotations

import torch


def compute_alpha(beta: torch.Tensor, t: torch.LongTensor) -> torch.Tensor:
    """
    Compute cumulative product of (1 - beta) at timesteps t.

    Args:
        beta: Beta schedule (T,).
        t: Timestep indices (B,) in [0, T-1].

    Returns:
        Alpha_bar at t, shape (B, 1, 1, 1).
    """
    beta = torch.cat([torch.zeros(1, device=beta.device, dtype=beta.dtype), beta], dim=0)
    alpha_bar = (1 - beta).cumprod(dim=0)
    return alpha_bar.index_select(0, t + 1).view(-1, 1, 1, 1)


def generalized_steps(
    x: torch.Tensor,
    seq: list[int],
    model: torch.nn.Module,
    config,
    b: torch.Tensor,
    *,
    eta: float = 0.0,
    verbose: bool = False,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """
    ODE-style (generalized) reverse diffusion using arc reparameterization.

    Uses second-order correction when len(seq) <= 50. Model predicts
    (ε̂, x̂_0); update follows the tangent on the quarter-circular arc.

    Args:
        x: Initial noise (B, C, H, W).
        seq: Timestep sequence, e.g. [0, 100, 200, ..., 1000].
        model: arcDiff model (6-channel output: noise + image).
        config: Data config for inverse transform.
        b: Beta schedule (unused; η derived from t).
        eta: Variance scale (reserved for stochastic sampling).
        verbose: If True, print per-step stats.

    Returns:
        (x0_preds, xs): x0_preds = list of predicted x_0 per step;
                        xs = [x_init, x_{t-1}, ..., x_0].
    """
    del eta  # Reserved for future stochastic extension

    with torch.no_grad():
        n = x.size(0)
        seq_next = [0] + list(seq[:-1])
        x0_preds = []
        xs = [x]
        model_prev = None
        half_pi = torch.pi / 2

        for i, j in zip(reversed(seq), reversed(seq_next)):
            t = torch.ones(n, device=x.device, dtype=torch.float) * i
            next_t = torch.ones(n, device=x.device, dtype=torch.float) * j

            # η = (t/1000)·π/2; at = 1 - η normalized for ODE
            at = 1 - (t / 1000)[:, None, None, None]
            at_next = 1 - (next_t / 1000)[:, None, None, None]

            xt = xs[-1].to(x.device)
            et, x0_t = model(xt, t).chunk(2, dim=1)

            # ODE update: dx/dt along arc tangent
            if model_prev is None or len(seq) > 50:
                xt_next = xt - (at - at_next) * half_pi * (
                    torch.cos(at * half_pi) * x0_t - torch.sin(at * half_pi) * et
                )
                model_prev = (et, x0_t)
            else:
                additional_error = (
                    torch.sin(at * half_pi) * (model_prev[1] - x0_t) / (at - at_next)
                    + torch.cos(at * half_pi) * (model_prev[0] - et) / (at - at_next)
                )
                xt_next = (
                    xt
                    - (at - at_next)
                    * half_pi
                    * (torch.cos(at * half_pi) * x0_t - torch.sin(at * half_pi) * et)
                    + (at - at_next) * additional_error
                )
                model_prev = (et, x0_t)

            x0_preds.append(x0_t.cpu())
            xs.append(xt_next.cpu())

            if verbose:
                print(
                    i,
                    float(x0_t[0].max().cpu().numpy()),
                    float(xt_next[0].max().cpu().numpy()),
                    float(et[0].max().cpu().numpy()),
                )

    return x0_preds, xs


def ddpm_steps(
    x: torch.Tensor,
    seq: list[int],
    model: torch.nn.Module,
    b: torch.Tensor,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """
    DDPM-style stochastic reverse diffusion.

    Uses the standard DDPM update. For arcDiff (6-channel) models,
    the noise part is extracted via chunk(2); for standard DDPM (3-channel)
    the full output is treated as ε.

    Args:
        x: Initial noise (B, C, H, W).
        seq: Timestep sequence.
        model: Diffusion model (3 or 6 channels).
        b: Beta schedule.

    Returns:
        (xs, x0_preds): xs = trajectory of x_t; x0_preds = predicted x_0 per step.
    """
    with torch.no_grad():
        n = x.size(0)
        seq_next = [-1] + list(seq[:-1])
        xs = [x]
        x0_preds = []

        for i, j in zip(reversed(seq), reversed(seq_next)):
            t = torch.ones(n, device=x.device, dtype=torch.float) * i
            next_t = torch.ones(n, device=x.device, dtype=torch.float) * j

            at = compute_alpha(b, t.long())
            atm1 = compute_alpha(b, next_t.long())
            beta_t = 1 - at / atm1

            x_curr = xs[-1].to(x.device)
            output = model(x_curr, t)

            # arcDiff: 6 channels (noise, image); standard DDPM: 3 channels (noise only)
            if output.shape[1] == 6:
                e, _ = output.chunk(2, dim=1)
            else:
                e = output

            x0_from_e = (1.0 / at).sqrt() * x_curr - (1.0 / at - 1).sqrt() * e
            x0_from_e = torch.clamp(x0_from_e, -1, 1)
            x0_preds.append(x0_from_e.cpu())

            mean = (
                (atm1.sqrt() * beta_t) * x0_from_e
                + ((1 - beta_t).sqrt() * (1 - atm1)) * x_curr
            ) / (1.0 - at)
            noise = torch.randn_like(x_curr)
            mask = 1 - (t == 0).float().view(-1, 1, 1, 1)
            logvar = beta_t.log()
            sample = mean + mask * torch.exp(0.5 * logvar) * noise
            xs.append(sample.cpu())

    return xs, x0_preds

"""
arcDiff diffusion trainer and sampler.

Handles training, checkpointing, and sampling (FID, interpolation, sequence)
for the arcDiff denoising diffusion model with arc reparameterization
and dual image/noise estimation.

Based on DDIM (https://github.com/ermongroup/ddim):
  Song et al., "Denoising Diffusion Implicit Models", ICLR 2021.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.utils.data as data
import tqdm
import torchvision.utils as tvu

from datasets import data_transform, get_dataset, inverse_data_transform
from functions import get_optimizer
from functions.ckpt_util import get_ckpt_path
from functions.losses import loss_registry
from models.diffusion import Model
from models.ema import EMAHelper


def torch2hwcuint8(x: torch.Tensor, clip: bool = False) -> torch.Tensor:
    """
    Convert tensor from [-1, 1] to [0, 255] uint8 (H, W, C layout).

    Args:
        x: Image tensor in range [-1, 1].
        clip: If True, clamp to [-1, 1] before scaling.

    Returns:
        Tensor in [0, 255] range.
    """
    if clip:
        x = torch.clamp(x, -1, 1)
    return (x + 1.0) / 2.0


def clear_previous_models(model_list: list[str] | list[Path]) -> None:
    """
    Remove checkpoint files. Prefer this over shell commands for portability.

    Args:
        model_list: Paths to checkpoint files or directories to remove.
    """
    for path in model_list:
        p = Path(path)
        if p.exists():
            if p.is_dir():
                import shutil

                shutil.rmtree(p)
            else:
                p.unlink()


def get_beta_schedule(
    beta_schedule: str,
    *,
    beta_start: float,
    beta_end: float,
    num_diffusion_timesteps: int,
) -> np.ndarray:
    """
    Create the noise schedule (betas) for the diffusion process.

    Supported schedules: quad, linear, const, jsd, sigmoid, cosine.

    Args:
        beta_start: Starting beta value.
        beta_end: Ending beta value.
        num_diffusion_timesteps: Number of diffusion steps T.

    Returns:
        Array of shape (T,) with dtype float64.

    Raises:
        NotImplementedError: If beta_schedule is not supported.
    """

    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1 / (np.exp(-x) + 1)

    if beta_schedule == "quad":
        betas = np.linspace(
            beta_start**0.5, beta_end**0.5, num_diffusion_timesteps, dtype=np.float64
        ) ** 2
    elif beta_schedule == "linear":
        betas = np.linspace(
            beta_start, beta_end, num_diffusion_timesteps, dtype=np.float64
        )
    elif beta_schedule == "const":
        betas = beta_end * np.ones(num_diffusion_timesteps, dtype=np.float64)
    elif beta_schedule == "jsd":
        betas = 1.0 / np.linspace(
            num_diffusion_timesteps, 1, num_diffusion_timesteps, dtype=np.float64
        )
    elif beta_schedule == "sigmoid":
        betas = np.linspace(-6, 6, num_diffusion_timesteps)
        betas = _sigmoid(betas) * (beta_end - beta_start) + beta_start
    elif beta_schedule == "cosine":
        t = np.arange(num_diffusion_timesteps, dtype=np.float64)
        t_normalized = t / num_diffusion_timesteps
        t_next = t_normalized[1:]
        t_prev = t_normalized[:-1]
        betas = 1 - (np.cos(np.pi * t_next / 2) ** 2) / (np.cos(np.pi * t_prev / 2) ** 2)
        betas = np.concatenate([[betas[0]], betas]).astype(np.float64)
    else:
        raise NotImplementedError(f"Beta schedule '{beta_schedule}' not implemented")

    assert betas.shape == (num_diffusion_timesteps,)
    return betas


class Diffusion:
    """
    arcDiff diffusion model trainer and sampler.

    Manages training loop, checkpointing, EMA, and sampling via generalized
    or DDPM steps with configurable timestep schedules.
    """

    def __init__(
        self,
        args,
        config,
        device: torch.device | None = None,
    ) -> None:
        self.args = args
        self.config = config
        self.device = device or (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )

        self.model_var_type = config.model.var_type
        betas = get_beta_schedule(
            beta_schedule=config.diffusion.beta_schedule,
            beta_start=config.diffusion.beta_start,
            beta_end=config.diffusion.beta_end,
            num_diffusion_timesteps=config.diffusion.num_diffusion_timesteps,
        )
        self.betas = torch.from_numpy(betas).float().to(self.device)
        self.num_timesteps = self.betas.shape[0]

        alphas = 1.0 - self.betas
        alphas_cumprod = alphas.cumprod(dim=0)
        alphas_cumprod_prev = torch.cat(
            [torch.ones(1, device=self.device), alphas_cumprod[:-1]], dim=0
        )
        posterior_variance = (
            self.betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        )

        if self.model_var_type == "fixedlarge":
            self.logvar = self.betas.log()
        elif self.model_var_type == "fixedsmall":
            self.logvar = posterior_variance.clamp(min=1e-20).log()

    def _get_timestep_sequence(self):
        """Build the timestep sequence for sampling based on skip_type."""
        skip_type = getattr(self.args, "skip_type", "uniform")
        if skip_type == "quadratic":
            skip_type = "quad"

        if skip_type == "uniform":
            skip = self.num_timesteps // self.args.timesteps
            return list(range(0, self.num_timesteps, skip))
        if skip_type == "quad":
            seq = np.linspace(
                0, np.sqrt(self.num_timesteps * 0.8), self.args.timesteps
            ) ** 2
            return [int(s) for s in seq]
        raise NotImplementedError(f"skip_type '{skip_type}' not implemented")

    def train(self) -> None:
        """Run the training loop with optional resume from checkpoint."""
        args, config = self.args, self.config
        tb_logger = config.tb_logger

        dataset, _ = get_dataset(args, config)
        train_loader = data.DataLoader(
            dataset,
            batch_size=config.training.batch_size,
            shuffle=True,
            num_workers=config.data.num_workers,
        )

        model = Model(config).to(self.device)
        model = torch.nn.DataParallel(model)
        optimizer = get_optimizer(config, model.parameters())

        ema_helper = None
        if config.model.ema:
            ema_helper = EMAHelper(mu=config.model.ema_rate)
            ema_helper.register(model)

        start_epoch, step = 0, 0
        if args.resume_training:
            ckpt_path = os.path.join(args.log_path, "ckpt.pth")
            states = torch.load(ckpt_path, map_location=self.device)
            model.load_state_dict(states[0])

            states[1]["param_groups"][0]["eps"] = config.optim.eps
            optimizer.load_state_dict(states[1])
            start_epoch = states[2]
            step = states[3]
            if config.model.ema:
                ema_helper.load_state_dict(states[4])

        for epoch in range(start_epoch, config.training.n_epochs):
            data_start = time.time()
            data_time = 0.0

            for i, (x, _) in enumerate(train_loader):
                n = x.size(0)
                data_time += time.time() - data_start

                model.train()
                step += 1

                x = x.to(self.device)
                x = data_transform(config, x)
                e = torch.randn_like(x)
                t = torch.randint(
                    low=0, high=self.num_timesteps, size=(n // 2 + 1,)
                ).to(self.device)
                t = torch.cat([t, self.num_timesteps - t - 1], dim=0)[:n]

                loss = loss_registry[config.model.type](
                    model, x, t, e, self.betas, step
                )

                tb_logger.add_scalar("loss", loss.item(), global_step=step)
                logging.info(
                    "step: %d, loss: %.4f, data time: %.4f",
                    step, loss.item(), data_time / (i + 1),
                )

                optimizer.zero_grad()
                loss.backward()
                try:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), config.optim.grad_clip
                    )
                except Exception:
                    pass
                optimizer.step()

                if config.model.ema:
                    ema_helper.update(model)

                if step % config.training.snapshot_freq == 0 or step == 1:
                    states = [
                        model.state_dict(),
                        optimizer.state_dict(),
                        epoch,
                        step,
                    ]
                    if config.model.ema:
                        states.append(ema_helper.state_dict())

                    log_path = args.log_path
                    torch.save(states, os.path.join(log_path, f"ckpt_{step}.pth"))
                    torch.save(states, os.path.join(log_path, "ckpt.pth"))

                data_start = time.time()

    def sample(self) -> None:
        """Load model and run sampling (FID, interpolation, or sequence)."""
        model = Model(self.config)

        if not self.args.use_pretrained:
            ckpt_id = getattr(self.config.sampling, "ckpt_id", None)
            ckpt_name = "ckpt.pth" if ckpt_id is None else f"ckpt_{ckpt_id}.pth"
            ckpt_path = os.path.join(self.args.log_path, ckpt_name)

            states = torch.load(ckpt_path, map_location=self.config.device)
            model = torch.nn.DataParallel(model.to(self.device))
            model.load_state_dict(states[0], strict=True)

            if self.config.model.ema:
                ema_helper = EMAHelper(mu=self.config.model.ema_rate)
                ema_helper.register(model)
                ema_helper.load_state_dict(states[-1])
                ema_helper.ema(model)
        else:
            model = self._load_pretrained_ddpm(model)

        model.eval()

        if self.args.fid:
            self.sample_fid(model)
        elif self.args.interpolation:
            self.sample_interpolation(model)
        elif self.args.sequence:
            self.sample_sequence(model)
        else:
            raise NotImplementedError("No sample procedure defined (use --fid, --interpolation, or --sequence)")

    def _load_pretrained_ddpm(self, model: torch.nn.Module) -> torch.nn.Module:
        """Load pretrained DDPM checkpoint (e.g. from pytorch_diffusion)."""
        if self.config.data.dataset == "CIFAR10":
            name = "cifar10"
        elif self.config.data.dataset == "LSUN":
            name = f"lsun_{self.config.data.category}"
        else:
            raise ValueError(f"Pretrained model not available for {self.config.data.dataset}")

        ckpt_path = get_ckpt_path(f"ema_{name}")
        logging.info("Loading checkpoint %s", ckpt_path)
        model.load_state_dict(torch.load(ckpt_path, map_location=self.device))
        return torch.nn.DataParallel(model.to(self.device))

    def sample_fid(self, model: torch.nn.Module) -> None:
        """Generate samples for FID evaluation and save as images + npz."""
        config = self.config
        img_folder = Path(self.args.image_folder)
        img_id = len(list(img_folder.glob("*")))
        total_n_samples = 50_000
        n_rounds = (total_n_samples - img_id) // config.sampling.batch_size

        logging.info("Starting from image %d, generating %d rounds", img_id, n_rounds)
        all_images = []

        with torch.no_grad():
            for _ in tqdm.tqdm(
                range(n_rounds),
                desc="Generating image samples for FID evaluation",
            ):
                n = config.sampling.batch_size
                x = torch.randn(
                    n,
                    config.data.channels,
                    config.data.image_size,
                    config.data.image_size,
                    device=self.device,
                )

                x = self.sample_image(x, model, config)
                x = inverse_data_transform(config, x)

                # NCHW -> NHWC, [0,1] -> [0,255]
                y = (x * 255.0).clamp(0, 255).to(torch.uint8)
                y = y.permute(0, 2, 3, 1).contiguous()
                all_images.extend(y[i : i + 1].cpu().numpy() for i in range(n))

                for i in range(n):
                    tvu.save_image(
                        x[i],
                        img_folder / f"{img_id}.png",
                    )
                    img_id += 1

        arr = np.concatenate(all_images, axis=0)[:total_n_samples]
        logging.info("Final shape of total images: %s", arr.shape)
        np.savez(img_folder / f"samples_{total_n_samples}.npz", arr)

    def sample_sequence(self, model: torch.nn.Module) -> None:
        """Generate and save intermediate denoising steps for visualization."""
        config = self.config
        n_samples = 8

        x = torch.randn(
            n_samples,
            config.data.channels,
            config.data.image_size,
            config.data.image_size,
            device=self.device,
        )

        with torch.no_grad():
            x_trajectory = self.sample_image(x, model, config, last=False)

        x_list = [inverse_data_transform(config, y) for y in x_trajectory]

        for i, step_tensor in enumerate(x_list):
            for j in range(step_tensor.size(0)):
                tvu.save_image(
                    step_tensor[j],
                    os.path.join(self.args.image_folder, f"{j}_{i}.png"),
                )

    def sample_interpolation(self, model: torch.nn.Module) -> None:
        """Generate interpolations between two noise vectors via spherical linear interpolation."""

        def slerp(z1: torch.Tensor, z2: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
            cos_theta = (z1 * z2).sum() / (z1.norm() * z2.norm() + 1e-8)
            theta = torch.acos(cos_theta.clamp(-1, 1))
            return (
                torch.sin((1 - alpha) * theta) / (torch.sin(theta) + 1e-8) * z1
                + torch.sin(alpha * theta) / (torch.sin(theta) + 1e-8) * z2
            )

        config = self.config
        z1 = torch.randn(
            1, config.data.channels, config.data.image_size, config.data.image_size,
            device=self.device,
        )
        z2 = torch.randn(
            1, config.data.channels, config.data.image_size, config.data.image_size,
            device=self.device,
        )

        alphas = torch.arange(0.0, 1.01, 0.1, device=self.device)
        z_interp = torch.cat([slerp(z1, z2, a) for a in alphas], dim=0)

        batch_size = 8
        xs = []
        with torch.no_grad():
            for i in range(0, z_interp.size(0), batch_size):
                xs.append(
                    self.sample_image(
                        z_interp[i : i + batch_size], model, config
                    )
                )
        x = inverse_data_transform(config, torch.cat(xs, dim=0))

        for i in range(x.size(0)):
            tvu.save_image(x[i], os.path.join(self.args.image_folder, f"{i}.png"))

    def sample_image(
        self,
        x: torch.Tensor,
        model: torch.nn.Module,
        config,
        last: bool = True,
    ):
        """
        Run the reverse diffusion process to sample images from noise.

        Args:
            x: Initial noise tensor (B, C, H, W).
            model: The diffusion model.
            config: Experiment config.
            last: If True, return only the final image; else return full trajectory.

        Returns:
            Sampled image(s); shape depends on last.
        """
        seq = self._get_timestep_sequence()

        if self.args.sample_type == "generalized":
            from functions.denoising import generalized_steps

            x0_preds, xs_traj = generalized_steps(
                x, seq, model, config, self.betas, eta=self.args.eta
            )
        elif self.args.sample_type == "ddpm_noisy":
            from functions.denoising import ddpm_steps

            xs_traj, x0_preds = ddpm_steps(x, seq, model, self.betas)
        else:
            raise NotImplementedError(
                f"sample_type '{self.args.sample_type}' not implemented"
            )

        if last:
            return x0_preds[-1]
        return x0_preds

    def test(self) -> None:
        """Placeholder for evaluation. Override in subclasses."""
        pass

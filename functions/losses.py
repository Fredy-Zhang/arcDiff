"""
arcDiff loss functions for training.

Implements the noise estimation loss with arc reparameterization:
x_t = x_0·cos(η) + ε·sin(η), with gradient-matching terms for both
image and noise estimates.

Based on DDIM (https://github.com/ermongroup/ddim):
  Song et al., "Denoising Diffusion Implicit Models", ICLR 2021.
"""

import csv
import os

import torch
import torchvision.utils as tvu

# Index labels for debug visualization
_IMG_LABELS = {
    0: "noise",
    1: "estimate_noise",
    2: "image",
    3: "estimate_image",
    4: "mix_data",
    5: "estimate_mix_data",
}


def _inverse_transform_simple(x: torch.Tensor) -> torch.Tensor:
    """Rescale from [-1, 1] to [0, 1] and clamp. Used for debug output."""
    return torch.clamp((x + 1.0) / 2.0, 0.0, 1.0)


def _save_single_images(path: str, tensor: torch.Tensor, label_idx: int) -> None:
    """Save each image in a batch to individual files."""
    label = _IMG_LABELS[label_idx]
    for idx in range(tensor.shape[0]):
        tvu.save_image(tensor[idx], os.path.join(path, f"{label}-{idx}.png"))


def _record_intermediate_images(
    noise: torch.Tensor,
    image: torch.Tensor,
    e_noise: torch.Tensor,
    e_image: torch.Tensor,
    t: int,
    step0: int,
    step1: int,
    mix: torch.Tensor,
    e_mix: torch.Tensor,
    dataset_name: str = "cifar10",
) -> None:
    """
    Save intermediate training visuals for debugging (noise, image, mix).

    Called periodically during training when step % 2000 == 0.
    """
    store_dir = f"{dataset_name}_tmp_train"
    os.makedirs(store_dir, exist_ok=True)
    subdir = os.path.join(store_dir, f"{t}_{step0}_{step1}")
    os.makedirs(subdir, exist_ok=True)

    image = _inverse_transform_simple(image)
    e_image = _inverse_transform_simple(e_image)
    mix = _inverse_transform_simple(mix)
    e_mix = _inverse_transform_simple(e_mix)

    tensors = [noise, e_noise, image, e_image, mix, e_mix]
    for idx, tensor in enumerate(tensors):
        _save_single_images(subdir, tensor, idx)

    reorder = (
        torch.stack([image, e_image, noise, e_noise, mix, e_mix], dim=0)
        .permute(1, 0, 2, 3, 4)
        .reshape(-1, *image.shape[1:])
    )
    tvu.save_image(reorder, os.path.join(store_dir, f"{t}_{step0}_{step1}.png"), nrow=6)


def noise_estimation_loss(
    model: torch.nn.Module,
    x0: torch.Tensor,
    t: torch.LongTensor,
    e: torch.Tensor,
    b: torch.Tensor,
    step: int,
    keepdim: bool = False,
) -> torch.Tensor:
    """
    arcDiff loss: joint noise and image estimation with arc reparameterization.

    Forward: x_t = x_0·cos(η) + ε·sin(η), with η = (t/1000)·π/2.
    Loss combines: (1) noise MSE, (2) image MSE, (3) gradient (tangent) MSE.

    Args:
        model: U-Net predicting (ε̂, x̂_0) in 6 channels.
        x0: Clean images (B, C, H, W).
        t: Timesteps (B,).
        e: Gaussian noise (B, C, H, W).
        b: Beta schedule (unused here; η from t).
        step: Global training step (for periodic logging).
        keepdim: If True, return per-sample losses (B,).

    Returns:
        Scalar loss (or per-sample if keepdim).
    """
    eta = (t.float() / 1000.0).view(-1, 1, 1, 1) * (torch.pi / 2)
    x_t = x0 * torch.cos(eta) + e * torch.sin(eta)

    output, img = model(x_t, t.float()).chunk(2, dim=1)

    if keepdim:
        return (e - output).square().sum(dim=(1, 2, 3))

    # Gradient (tangent) matching: d/dη along the arc
    gradient_truth = -x0 * torch.sin(eta) + e * torch.cos(eta)
    gradient_estimate = -img * torch.sin(eta) + output * torch.cos(eta)

    # Periodic debug logging
    if step != 0 and step % 2000 == 0:
        _record_intermediate_images(
            e.to("cpu")[:2],
            x0.to("cpu")[:2],
            output.to("cpu")[:2],
            img.to("cpu")[:2],
            step,
            int(t[0]),
            int(t[1]),
            x_t.to("cpu")[:2],
            (img * torch.cos(eta) + output * torch.sin(eta)).to("cpu")[:2],
        )
        csv_path = "cifar10_tmp_train.csv"
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            with torch.no_grad():
                row = [
                    step,
                    (x0 - img).square().sum(dim=(1, 2, 3)).mean().cpu().numpy(),
                    (e - output).square().sum(dim=(1, 2, 3)).mean().cpu().numpy(),
                    (gradient_truth - gradient_estimate)
                    .square()
                    .sum(dim=(1, 2, 3))
                    .mean()
                    .cpu()
                    .numpy(),
                    (x_t - (img * torch.cos(eta) + output * torch.sin(eta)))
                    .square()
                    .sum(dim=(1, 2, 3))
                    .mean()
                    .cpu()
                    .numpy(),
                ]
                writer.writerow(row)

    noise_loss = (e - output).square().sum(dim=(1, 2, 3)).mean()
    image_loss = (x0 - img).square().sum(dim=(1, 2, 3)).mean()
    gradient_loss = (gradient_truth - gradient_estimate).square().sum(dim=(1, 2, 3)).mean()

    return noise_loss + image_loss + 0.5 * gradient_loss


loss_registry = {
    "simple": noise_estimation_loss,
}

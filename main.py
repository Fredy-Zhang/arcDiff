"""
arcDiff: Improving Denoising Diffusion Models via Simultaneous Estimation of Image and Noise.

Entry point for training, sampling, and evaluation of the arcDiff diffusion model.
Supports config-driven experiments with TensorBoard logging and reproducible sampling.

Based on DDIM (https://github.com/ermongroup/ddim):
  Song et al., "Denoising Diffusion Implicit Models", ICLR 2021.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import traceback
from typing import Any

import numpy as np
import torch
import torch.utils.tensorboard as tb
import yaml

from runners.diffusion import Diffusion

torch.set_printoptions(sci_mode=False)

# Default log format for all handlers
_LOG_FORMAT = "%(levelname)s - %(filename)s - %(asctime)s - %(message)s"


def _parse_verbose_level(verbose: str) -> int:
    """
    Parse and validate the verbose level string.

    Args:
        verbose: Log level name (info, debug, warning, critical).

    Returns:
        Corresponding logging integer level.

    Raises:
        ValueError: If the verbose level is not supported.
    """
    level = getattr(logging, verbose.upper(), None)
    if not isinstance(level, int):
        raise ValueError(f"Verbose level '{verbose}' not supported")
    return level


def _setup_logger(
    level: int,
    log_path: str | None = None,
) -> None:
    """
    Configure the root logger with stream and optionally file output.

    Args:
        level: Logging level (e.g., logging.INFO).
        log_path: If provided, also log to stdout.txt in this directory.
    """
    formatter = logging.Formatter(_LOG_FORMAT)
    logger = logging.getLogger()

    handler = logging.StreamHandler()
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    if log_path:
        file_handler = logging.FileHandler(os.path.join(log_path, "stdout.txt"))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    logger.setLevel(level)


def _confirm_overwrite(path: str, prompt: str, no_interaction: bool) -> bool:
    """
    Check if user agrees to overwrite an existing directory.

    Args:
        path: Path to the existing directory.
        prompt: Message to display (e.g., "Folder already exists. Overwrite? (Y/N)").
        no_interaction: If True, assume overwrite without prompting.

    Returns:
        True if overwrite is allowed, False otherwise.
    """
    if no_interaction:
        return True
    response = input(prompt)
    return response.upper() == "Y"


def _prepare_training_dirs(args: argparse.Namespace, config: argparse.Namespace) -> None:
    """
    Create or overwrite training directories (logs, tensorboard).

    On resume_training, existing directories are kept. Otherwise, prompts for
    overwrite if directories exist.

    Args:
        args: Parsed arguments with exp, doc, log_path, ni, resume_training.
        config: Config namespace; config.yml is written to log_path.
    """
    log_path = args.log_path
    tb_path = os.path.join(args.exp, "tensorboard", args.doc)

    if args.resume_training:
        os.makedirs(log_path, exist_ok=True)
    elif os.path.exists(log_path):
        if not _confirm_overwrite(
            log_path,
            "Folder already exists. Overwrite? (Y/N)",
            args.ni,
        ):
            print("Folder exists. Program halted.")
            sys.exit(0)
        shutil.rmtree(log_path)
        if os.path.exists(tb_path):
            shutil.rmtree(tb_path)
        os.makedirs(log_path)
    else:
        os.makedirs(log_path)

    config_path = os.path.join(log_path, "config.yml")
    with open(config_path, "w") as f:
        yaml.dump(_namespace_to_dict(config), f, default_flow_style=False)
    config.tb_logger = tb.SummaryWriter(log_dir=tb_path)


def _prepare_sample_dirs(args: argparse.Namespace) -> None:
    """
    Create or overwrite the image output directory for sampling.

    Args:
        args: Parsed arguments with exp, image_folder, ni, fid, interpolation.
    """
    base = os.path.join(args.exp, "image_samples")
    os.makedirs(base, exist_ok=True)
    args.image_folder = os.path.join(base, args.image_folder)

    if os.path.exists(args.image_folder):
        if args.fid or args.interpolation:
            return
        if not _confirm_overwrite(
            args.image_folder,
            f"Image folder {args.image_folder} already exists. Overwrite? (Y/N)",
            args.ni,
        ):
            print("Output image folder exists. Program halted.")
            sys.exit(0)
        shutil.rmtree(args.image_folder)
    os.makedirs(args.image_folder)


def _namespace_to_dict(ns: argparse.Namespace) -> dict[str, Any]:
    """Convert a Namespace (possibly nested) to a plain dict for YAML serialization."""
    result: dict[str, Any] = {}
    for key, value in vars(ns).items():
        if key == "tb_logger":
            continue  # Skip non-serializable TensorBoard logger
        result[key] = _namespace_to_dict(value) if isinstance(value, argparse.Namespace) else value
    return result


def dict2namespace(config: dict[str, Any]) -> argparse.Namespace:
    """
    Recursively convert a nested dictionary to an argparse.Namespace.

    Enables attribute-style access (e.g., config.model.dim) for YAML configs.

    Args:
        config: Nested dictionary (e.g., from YAML).

    Returns:
        Namespace with same structure; nested dicts become nested Namespaces.

    Example:
        >>> d = {"a": 1, "b": {"c": 2}}
        >>> ns = dict2namespace(d)
        >>> ns.a, ns.b.c
        (1, 2)
    """
    namespace = argparse.Namespace()
    for key, value in config.items():
        setattr(
            namespace,
            key,
            dict2namespace(value) if isinstance(value, dict) else value,
        )
    return namespace


def parse_args_and_config() -> tuple[argparse.Namespace, argparse.Namespace]:
    """
    Parse command-line arguments and load the experiment config.

    Handles:
        - Argument parsing and validation
        - Config file loading (from configs/)
        - Training/sampling directory setup
        - Logger and TensorBoard setup
        - Device and random seed configuration

    Returns:
        Tuple of (args, config) for use by the Diffusion runner.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If verbose level is invalid.
    """
    parser = argparse.ArgumentParser(description=__doc__)

    # Experiment
    parser.add_argument("--config", type=str, required=True, help="Config filename (under configs/)")
    parser.add_argument("--seed", type=int, default=1234, help="Random seed for reproducibility")
    parser.add_argument("--exp", type=str, default="exp", help="Base path for logs and outputs")
    parser.add_argument(
        "--doc",
        type=str,
        required=True,
        help="Experiment name; used as log subfolder name.",
    )
    parser.add_argument("--comment", type=str, default="", help="Short experiment description")

    # Modes
    parser.add_argument("--test", action="store_true", help="Run evaluation")
    parser.add_argument("--sample", action="store_true", help="Generate samples")
    parser.add_argument("--resume_training", action="store_true", help="Resume from existing checkpoint")

    # Sampling
    parser.add_argument(
        "-i",
        "--image_folder",
        type=str,
        default="images",
        help="Output folder name for generated images",
    )
    parser.add_argument("--fid", action="store_true", help="Compute FID during sampling")
    parser.add_argument("--interpolation", action="store_true", help="Run interpolation instead of sampling")

    # Sampling schedule
    parser.add_argument(
        "--sample_type",
        type=str,
        default="generalized",
        help="Sampling approach (generalized or ddpm_noisy)",
    )
    parser.add_argument(
        "--skip_type",
        type=str,
        default="uniform",
        help="Timestep skip schedule (uniform or quadratic)",
    )
    parser.add_argument("--timesteps", type=int, default=1000, help="Number of diffusion steps")
    parser.add_argument("--eta", type=float, default=0.0, help="Variance scale for sigma in sampling")

    # Other
    parser.add_argument("--use_pretrained", action="store_true", help="Load pretrained weights")
    parser.add_argument("--sequence", action="store_true", help="Generate image sequences")
    parser.add_argument(
        "--ni",
        action="store_true",
        help="No interaction; auto-overwrite. Use for batch/Slurm jobs.",
    )
    parser.add_argument(
        "--verbose",
        type=str,
        default="info",
        help="Logging verbosity (info, debug, warning, critical)",
    )

    args = parser.parse_args()
    args.log_path = os.path.join(args.exp, "logs", args.doc)

    # Load config
    config_path = os.path.join("configs", args.config)
    with open(config_path) as f:
        config_dict = yaml.safe_load(f)
    config = dict2namespace(config_dict)

    level = _parse_verbose_level(args.verbose)

    if args.test or args.sample:
        _setup_logger(level)
        if args.sample:
            _prepare_sample_dirs(args)
    else:
        _prepare_training_dirs(args, config)
        _setup_logger(level, args.log_path)

    # Device and reproducibility
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info("Using device: %s", device)
    config.device = device

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True

    return args, config


def main() -> int:
    """
    Run the arcDiff pipeline: train, sample, or test.

    Dispatches to the Diffusion runner based on parsed arguments.

    Returns:
        0 on success. Does not return on sys.exit() from directory conflicts.
    """
    args, config = parse_args_and_config()
    logging.info("Writing log file to %s", args.log_path)
    logging.info("Exp instance id = %s", os.getpid())
    logging.info("Exp comment = %s", args.comment)

    try:
        runner = Diffusion(args, config)
        if args.sample:
            runner.sample()
        elif args.test:
            runner.test()
        else:
            runner.train()
    except Exception:
        logging.error(traceback.format_exc())
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())

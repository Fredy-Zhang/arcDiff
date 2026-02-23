"""
Checkpoint utilities for downloading and resolving pretrained diffusion models.

Supports CIFAR10 and LSUN (bedroom, cat, church) from the Heidelberg hosting.

Based on DDIM (https://github.com/ermongroup/ddim):
  Song et al., "Denoising Diffusion Implicit Models", ICLR 2021.
"""

from __future__ import annotations

import hashlib
import os

import requests
from tqdm import tqdm

URL_MAP = {
    "cifar10": "https://heibox.uni-heidelberg.de/f/869980b53bf5416c8a28/?dl=1",
    "ema_cifar10": "https://heibox.uni-heidelberg.de/f/2e4f01e2d9ee49bab1d5/?dl=1",
    "lsun_bedroom": "https://heibox.uni-heidelberg.de/f/f179d4f21ebc4d43bbfe/?dl=1",
    "ema_lsun_bedroom": "https://heibox.uni-heidelberg.de/f/b95206528f384185889b/?dl=1",
    "lsun_cat": "https://heibox.uni-heidelberg.de/f/fac870bd988348eab88e/?dl=1",
    "ema_lsun_cat": "https://heibox.uni-heidelberg.de/f/0701aac3aa69457bbe34/?dl=1",
    "lsun_church": "https://heibox.uni-heidelberg.de/f/2711a6f712e34b06b9d8/?dl=1",
    "ema_lsun_church": "https://heibox.uni-heidelberg.de/f/44ccb50ef3c6436db52e/?dl=1",
}

CKPT_MAP = {
    "cifar10": "diffusion_cifar10_model/model-790000.ckpt",
    "ema_cifar10": "ema_diffusion_cifar10_model/model-790000.ckpt",
    "lsun_bedroom": "diffusion_lsun_bedroom_model/model-2388000.ckpt",
    "ema_lsun_bedroom": "ema_diffusion_lsun_bedroom_model/model-2388000.ckpt",
    "lsun_cat": "diffusion_lsun_cat_model/model-1761000.ckpt",
    "ema_lsun_cat": "ema_diffusion_lsun_cat_model/model-1761000.ckpt",
    "lsun_church": "diffusion_lsun_church_model/model-4432000.ckpt",
    "ema_lsun_church": "ema_diffusion_lsun_church_model/model-4432000.ckpt",
}

MD5_MAP = {
    "cifar10": "82ed3067fd1002f5cf4c339fb80c4669",
    "ema_cifar10": "1fa350b952534ae442b1d5235cce5cd3",
    "lsun_bedroom": "f70280ac0e08b8e696f42cb8e948ff1c",
    "ema_lsun_bedroom": "1921fa46b66a3665e450e42f36c2720f",
    "lsun_cat": "bbee0e7c3d7abfb6e2539eaf2fb9987b",
    "ema_lsun_cat": "646f23f4821f2459b8bafc57fd824558",
    "lsun_church": "eb619b8a5ab95ef80f94ce8a5488dae3",
    "ema_lsun_church": "fdc68a23938c2397caba4a260bc2445f",
}

_DEFAULT_CACHE = os.environ.get(
    "XDG_CACHE_HOME", os.path.expanduser("~/.cache")
)
_DEFAULT_ROOT = os.path.join(_DEFAULT_CACHE, "diffusion_models_converted")


def download(url: str, local_path: str, chunk_size: int = 1024) -> None:
    """
    Download a file from url to local_path with progress bar.

    Args:
        url: Source URL.
        local_path: Destination path.
        chunk_size: Bytes per chunk.
    """
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    with requests.get(url, stream=True, timeout=30) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with tqdm(total=total, unit="B", unit_scale=True) as pbar:
            with open(local_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=chunk_size):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))


def md5_hash(path: str) -> str:
    """Compute MD5 hash of file at path."""
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def get_ckpt_path(
    name: str,
    root: str | None = None,
    check: bool = False,
) -> str:
    """
    Resolve path to a pretrained checkpoint; download if missing.

    Args:
        name: Checkpoint key (e.g. 'ema_cifar10', 'ema_lsun_church').
        root: Cache directory; default: $XDG_CACHE_HOME/diffusion_models_converted
              or ~/.cache/diffusion_models_converted.
        check: If True, verify MD5 after download.

    Returns:
        Absolute path to the checkpoint file.

    Raises:
        AssertionError: If name not in URL_MAP or MD5 mismatch after download.
    """
    if "church_outdoor" in name:
        name = name.replace("church_outdoor", "church")
    assert name in URL_MAP, f"Unknown checkpoint '{name}'"

    root = root or _DEFAULT_ROOT
    path = os.path.join(root, CKPT_MAP[name])

    if not os.path.exists(path) or (check and md5_hash(path) != MD5_MAP[name]):
        print(f"Downloading {name} from {URL_MAP[name]} to {path}")
        download(URL_MAP[name], path)
        md5 = md5_hash(path)
        assert md5 == MD5_MAP[name], f"MD5 mismatch: {md5}"

    return path

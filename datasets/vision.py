"""
Re-export VisionDataset from torchvision for CelebA/LSUN compatibility.
"""

from torchvision.datasets.vision import VisionDataset

__all__ = ["VisionDataset"]

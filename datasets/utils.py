"""
Re-export Google Drive download utilities from torchvision for CelebA.
"""

from torchvision.datasets.utils import check_integrity, download_file_from_google_drive

__all__ = ["check_integrity", "download_file_from_google_drive"]

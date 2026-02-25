# arcDiff

**Improving Denoising Diffusion Models via Simultaneous Estimation of Image and Noise**

<p align="center">
  <a href="https://proceedings.mlr.press/v222/zhang24b/zhang24b.pdf">
    <img alt="Paper" src="https://img.shields.io/badge/Paper-PDF-blue">
  </a>
  <a href="https://proceedings.mlr.press/v222/zhang24b.html">
    <img alt="PMLR" src="https://img.shields.io/badge/PMLR-v222-2ea44f">
  </a>
  <a href="https://proceedings.mlr.press/v222/zhang24b.bib">
    <img alt="BibTeX" src="https://img.shields.io/badge/BibTeX-Download-orange">
  </a>
  <img alt="License" src="https://img.shields.io/badge/License-Apache%202.0-lightgrey">
</p>

Official implementation of **arcDiff**, a faster and higher-quality inverse diffusion method via:
1) **Arc reparameterization** of the diffusion trajectory, and  
2) **Dual estimation** of both clean image and noise.

---

## Overview

This repository implements two key contributions that improve denoising diffusion models:

<p align="center">
  <img src="assets/overviews.png" width="100%" alt="arcDiff overview: quarter-circular arc reparameterization and dual estimation network">
</p>

*Overview of arcDiff: (left) Diffusion process reparameterized on a quarter-circular arc between image $`x_0`$ and noise $`\epsilon`$; (right) U-Net simultaneously estimating both clean image $`\hat{x}_0`$ and noise $`\hat{\epsilon}`$ from noisy input $`x_t`$.*

### 1. Arc Reparameterization

We reparameterize the diffusion process using the angle η on a quarter-circular arc between the image and noise:

```math
\sqrt{\bar{\alpha}} = \cos(\eta)
```

This formulation:
- **Eliminates two singularities** in the standard diffusion formulation
- **Expresses diffusion evolution as a well-behaved ODE** (ordinary differential equation)
- **Enables effective use of higher-order ODE solvers** such as Runge-Kutta methods for faster sampling

### 2. Dual Estimation (Image + Noise)

Our network simultaneously estimates both:
- **Image (x₀)** — the clean image
- **Noise (ε)** — the noise component

Accurate estimation of both quantities is crucial at different stages of the inverse diffusion process. This dual estimation enables **more stable calculations** of the update step during sampling.

---

## Results

Together, these improvements lead to:
- **Faster generation** — ability to converge on high-quality images more quickly
- **Higher quality** — as measured by:
  - Fréchet Inception Distance (FID)
  - Spatial Fréchet Inception Distance (sFID)
  - Precision
  - Recall

### CIFAR-10

<p align="center">
  <img src="assets/cifar10.png" width="90%" alt="arcDiff sample results on CIFAR-10">
</p>

### CelebA

<p align="center">
  <img src="assets/celeba.png" width="90%" alt="arcDiff sample results on CelebA">
</p>

### LSUN Church

<p align="center">
  <img src="assets/church.png" width="90%" alt="arcDiff sample results on LSUN Church">
</p>

---

## Paper & Citation

If you find this work useful, please cite:

```bibtex
@article{zhang2023improving,
  title={Improving Denoising Diffusion Models via Simultaneous Estimation of Image and Noise},
  author={Zhang, Zhenkai and Ehinger, Krista A and Drummond, Tom},
  journal={arXiv preprint arXiv:2310.17167},
  year={2023}
}
```

---

## Installation

```bash
# Clone the repository
git clone https://github.com/your-org/arcDiff.git
cd arcDiff

# Install dependencies (coming soon)
pip install -r requirements.txt
```

---

## Usage

*(Usage instructions will be added as the codebase is developed.)*

---

## License

This project is licensed under the Apache License 2.0 — see the [LICENSE](LICENSE) file for details.

---

## Acknowledgements

This implementation is based on the [DDIM](https://github.com/ermongroup/ddim) codebase (Song et al., *Denoising Diffusion Implicit Models*, ICLR 2021). 

# Bayesian Inference of Hole Positions in the Antikythera Mechanism’s Calendar Ring

- S2 Coursework — MPhil in Data Intensive Science, University of Cambridge  
- Author: Saam Nazempour (sn665)  
- Supervisor: Dr. Christopher Moore  
- Date: March 2025  

---

## Overview

This repository contains the full implementation and analysis for the S2 coursework project, which applies **Bayesian inference** to reconstruct the geometry of the Antikythera mechanism’s fragmented calendar ring.

Using high-precision 2D coordinates of 81 surviving holes, we estimate the original number and configuration of holes on the ring. The project compares two competing noise models:

- **Isotropic**: Assumes uniform error in all directions  
- **Radial-Tangential (RT)**: Models directional noise aligned with the ring’s geometry  

Inference is performed via **Maximum Likelihood Estimation (MLE)** and **Hamiltonian Monte Carlo (HMC)** using the No-U-Turn Sampler (NUTS). Model comparison is conducted using residual analysis and **WAIC** scores.

---

# 📄 Read the Full Report

**[Click here to view the PDF](Report.pdf)**

---

## Repository Structure

| Path                         | Description                                                  |
|------------------------------|--------------------------------------------------------------|
| `dataverse_files/`           |  Data for project                                            |
| `Notebooks/`                 | Jupyter notebooks for analysis, sampling, and MLE fitting    |
| &nbsp;&nbsp;├ `MLE.ipynb`    | MLE pipeline using JAX and JAXopt                           |
| &nbsp;&nbsp;├ `HMC_RT.ipynb` | HMC with radial-tangential model via NumPyro                |
| &nbsp;&nbsp;├ `HMC_ISO.ipynb`| HMC with isotropic model                                    |
| &nbsp;&nbsp;└ `Analysis.ipynb`| Posterior analysis, residuals, and WAIC computation         |
| `Saved_Samples/`             | Posterior `.npz` files for RT and Isotropic models and MLE results     |
| `src/`                       | Source code modules                                          |
| &nbsp;&nbsp;├ `models.py`    | Likelihood and geometry models (RT + Iso)                   |
| &nbsp;&nbsp;├ `data.py`      | General utilities                                           |
| &nbsp;&nbsp;└ `sampling.py`  | NumPyro model definitions and HMC runners                   |
| `plots/`                     | Output plots                                                |
| `dev.ipynb`                  | Rough Development notebook for whole project                |
| `Report.pdf`                 | Final submitted report (2995 words)                         |
| `S2_Coursework.pdf`          | Official coursework document                                |
| `README.md`                  | This file                                                   |

---

## Quick Start

1. **Install Dependencies**

This project uses Python ≥3.10 and the following packages:

```bash
pip install jax jaxlib numpy matplotlib optax jaxopt numpyro
```

(Use GPU-accelerated JAX if available for better performance.)

2. **Run MLE Estimation**

```bash
# From within Notebooks/
jupyter notebook MLE.ipynb
```

This will optimize model parameters using gradient-based Adam + L-BFGS-B.

3. **Run HMC Sampling**

```bash
# RT model
jupyter notebook HMC_RT.ipynb

# Isotropic model
jupyter notebook HMC_ISO.ipynb
```

We can load in the posterior samples that we obtained from running the MCMC 40,000 over 6 chains and re-create the results in the paper.

4. **Analyze Results**

```bash
jupyter notebook Analysis.ipynb
```

Includes visualizations of posterior predictive distributions, residual errors, and WAIC comparison.

---

## Key Results

- **Estimated Hole Count**:  
  - RT: 355.26 ± 1.41  
  - Isotropic: 355.09 ± 3.97  

- **WAIC Scores**:  
  - RT Model: –422.42  
  - Isotropic Model: –283.36  

- **Conclusion**:  
  The RT model provides tighter uncertainty bounds and better predictive performance, thanks to its geometrically informed noise modeling.

---

## Tools and Libraries

- [JAX](https://github.com/google/jax) — Auto-diff + GPU acceleration  
- [NumPyro](https://num.pyro.ai/) — Probabilistic inference via NUTS  
- [Optax](https://github.com/deepmind/optax) — Optimizer library for JAX  
- [JAXopt](https://jaxopt.github.io/) — Optimization routines  
- `matplotlib`, `numpy`, `scipy` — Visualization and math  

---

## License

This repository was submitted for academic assessment as part of the MPhil in Data Intensive Science. Redistribution without permission is not permitted.


---

## Use of Generative AI

- I used Github's Copilot to help me automatically finish off some code blocks and also to quickly docstring my functions.

- I used LLMs (ChatGPT) to help me create professional looking plots and occasionally to help me debug errors when i implemented something incorrectly.

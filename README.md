### Antikythera Mechanism Coursework Project

## Overview

This project is part of the MPhil in Data Intensive Science coursework for Lent Term 2024. The goal is to analyze the hole locations on the Antikythera Mechanism's calendar ring using Bayesian inference and Hamiltonian Monte Carlo (HMC) to estimate the total number of holes originally present.

## Objective

The coursework involves:

1. Visualizing the Data: Plotting the measured hole locations from an X-ray image dataset.

2. Bayesian Modeling: Constructing a probabilistic model assuming the holes were initially arranged around a circular ring.

3. MCMC Inference: Using gradient-based Markov Chain Monte Carlo (MCMC) methods, particularly Hamiltonian Monte Carlo (HMC), to infer parameters such as:

4. The total number of holes (N)

The radius of the original ring (r)

The measurement error covariance structure ()

Translations and rotations of fractured sections

Likelihood Modeling: Implementing a Gaussian likelihood function, assuming independent measurement errors for each hole.

Parameter Optimization: Finding the maximum likelihood estimates (MLE) for two different covariance matrix assumptions:

An isotropic Gaussian distribution (single standard deviation )

A radial/tangential Gaussian distribution (separate standard deviations  and )

Posterior Sampling: Running HMC to sample from the posterior distribution and visualize predictive distributions.

Comparison of Models: Evaluating the effectiveness of the isotropic vs. radial/tangential covariance models using statistical and visual techniques.

Data Sources

The data used in this project comes from:

Public data release: Harvard Dataverse - Antikythera Mechanism

Reference Papers:

Budiselic et al. (2021) - Original lunar calendar hypothesis (DOI: 10.31235/osf.io/fzp8u)

Woan & Bayley (2024) - Bayesian reanalysis (arXiv:2403.00040)

Project Structure

|-- data/              # Contains measured hole locations and X-ray images
|-- src/               # Source code for Bayesian inference and HMC
|-- notebooks/         # Jupyter notebooks for exploration and visualization
|-- report/            # Final report in PDF format
|-- README.md          # This file

Installation & Dependencies

This project requires Python with the following packages:

pip install numpy pandas matplotlib scipy pymc3 jax

Running the Analysis

To execute the full analysis, run:

python src/main.py

Or open notebooks/analysis.ipynb for an interactive exploration.

Submission Guidelines

The final submission should be uploaded to GitLab before 23:59, Friday 4th April 2025.

Ensure all code follows good software development practices.

The final report should not exceed 3000 words.

University of Cambridge © 2025


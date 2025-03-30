import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import optax
from jax import jit, value_and_grad, hessian
from jaxopt import ScipyMinimize
import numpy as np
from models import nll_jax, nll_jax_iso
import pandas as pd
from statsmodels.tsa.stattools import acf
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

holes_dataset = pd.read_csv('../dataverse_files/1-Fragment_C_Hole_Measurements.csv')

x_measured = holes_dataset['Mean(X)'].values
y_measured = holes_dataset['Mean(Y)'].values
segment_indices = holes_dataset["Section ID"].values  # Extract segment assignments


optimizer = optax.adam(learning_rate=0.005)

# === Define Loss and Update ===
@jit
def loss_fn(params):
    return nll_jax(params, x_measured, y_measured, segment_indices)

@jit
def update(params, opt_state):
    loss, grads = value_and_grad(loss_fn)(params)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss

@jit
def loss_fn_iso(params):
    return nll_jax_iso(params, x_measured, y_measured, segment_indices)

@jit
def update_iso(params, opt_state):
    loss, grads = value_and_grad(loss_fn_iso)(params)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    params = optax.apply_updates(params, updates)
    return params, opt_state, loss



def compute_acf_and_thinning(samples, param_name, max_lag=200):
    """
    Computes the autocorrelation function (ACF) for a given parameter and suggests an optimal thinning factor.
    """
    acf_values = acf(samples, nlags=max_lag, fft=True)  # Compute ACF
    lag_threshold = np.where(acf_values < 0.15)[0]  # Find first lag where ACF < 0.15
    thinning_factor = lag_threshold[0] if len(lag_threshold) > 0 else max_lag  # Use first crossing or max lag

    # Define colors
    bar_color = "#1f77b4"  # Dark blue for ACF bars
    threshold_color = "#d62728"  # Red for threshold line
    thinning_color = "#2ca02c"  # Green for thinning factor line

    plt.figure(figsize=(5, 4), dpi=300)

    # Plot autocorrelation bars with better aesthetics
    plt.bar(range(len(acf_values)), acf_values, width=1, alpha=0.7, 
            color=bar_color, edgecolor="black", linewidth=0.6)

    # Draw threshold line
    plt.axhline(y=0.1, color=threshold_color, linestyle="--", linewidth=1.5, label="Threshold (0.1)")

    # Draw thinning factor line
    plt.axvline(x=thinning_factor, color=thinning_color, linestyle="--", linewidth=1.5, label=f"Thinning Factor: {thinning_factor}")

    # Labels and Title
    plt.xlabel("Lag", fontsize=14)
    plt.ylabel("Autocorrelation", fontsize=14)
    # plt.title(f"Autocorrelation of {param_name}", fontsize=16, pad=10)

    # Improve ticks and grid
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)

    # Legend with professional formatting
    plt.legend(fontsize=12, loc="upper right", frameon=True)

    plt.show()

    return thinning_factor




# Function to draw covariance ellipse
def draw_covariance_ellipse(ax, mean, cov, color, label):
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    angle = np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0])
    width, height = 2 * np.sqrt(eigenvalues)  # 1 std deviation
    ellipse = Ellipse(xy=mean, width=width, height=height, angle=np.degrees(angle),
                      edgecolor=color, fc='none', lw=2, label=label)
    ax.add_patch(ellipse)


# Function to plot covariance ellipses
def plot_covariance_ellipse(ax, mean, cov, color, label):
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    angle = np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0])
    width, height = 2 * np.sqrt(eigenvalues)  # 1 std deviation
    ellipse = Ellipse(xy=mean, width=width, height=height, angle=np.degrees(angle),
                      edgecolor=color, fc='none', lw=2, label=label)
    ax.add_patch(ellipse)



def draw_cov_ellipse(ax, mean, cov, edgecolor, label):
    vals, vecs = np.linalg.eigh(cov)
    angle = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    width, height = 2 * np.sqrt(vals)
    ellipse = Ellipse(
        xy=mean, width=width, height=height, angle=angle,
        edgecolor=edgecolor,
        facecolor='none',  # 👈 no fill
        lw=2.0,
        linestyle="--",
        alpha=0.8,         # 👈 stronger outline
        label=label,
        zorder=5           # 👈 above points
    )
    ax.add_patch(ellipse)



def compute_all_sample_residuals(posterior_samples, x_measured, y_measured, segment_indices):
    num_holes = len(x_measured)
    all_residuals = []

    # Extract posterior arrays
    N = posterior_samples["N"]  # shape: (num_samples,)
    r = posterior_samples["r"]
    x0 = posterior_samples["x0"]  # shape: (num_samples, 8)
    y0 = posterior_samples["y0"]
    alpha = posterior_samples["alpha"]

    for hole_idx in range(num_holes):
        segment_idx = segment_indices[hole_idx]

        # Slice parameters per sample
        N_hole = N
        r_hole = r
        x0_hole = x0[:, segment_idx]
        y0_hole = y0[:, segment_idx]
        alpha_hole = alpha[:, segment_idx]

        # Compute predicted phi and positions per sample
        phi = (2 * jnp.pi * ((hole_idx - 1) % N_hole)) / N_hole + alpha_hole
        x_pred = r_hole * jnp.cos(phi) + x0_hole
        y_pred = r_hole * jnp.sin(phi) + y0_hole

        # Actual position
        x_actual = x_measured[hole_idx]
        y_actual = y_measured[hole_idx]

        # Residuals: vector of Euclidean distances
        dx = x_pred - x_actual
        dy = y_pred - y_actual
        residuals = jnp.sqrt(dx**2 + dy**2)

        all_residuals.append(residuals)

    return all_residuals  # list of arrays, each of shape (num_samples,)





def log_likelihood_per_hole_rt(params, x_measured, y_measured, segment_indices):
    # Convert inputs to JAX arrays
    x_measured = jnp.asarray(x_measured)
    y_measured = jnp.asarray(y_measured)
    segment_indices = jnp.asarray(segment_indices)

    N, r, sigma_r, sigma_t = params[:4]
    s = 8
    x_0 = params[4:4+s]
    y_0 = params[4+s:4+2*s]
    alpha = params[4+2*s:4+3*s]

    N = jnp.abs(N)
    r = jnp.abs(r)
    sigma_r = jnp.maximum(jnp.abs(sigma_r), 1e-3)
    sigma_t = jnp.maximum(jnp.abs(sigma_t), 1e-3)

    # Pre-extract segment parameters per hole (before vmapping)
    x0_per_hole = x_0[segment_indices]
    y0_per_hole = y_0[segment_indices]
    alpha_per_hole = alpha[segment_indices]

    def single_point(i, x0_i, y0_i, alpha_i, x_i, y_i):
        phi = (2 * jnp.pi * (i - 1)) / N + alpha_i
        r_vec = jnp.array([r * jnp.cos(phi), r * jnp.sin(phi)])
        e_vec = r_vec + jnp.array([x0_i, y0_i]) - jnp.array([x_i, y_i])
        radial_error = jnp.dot(e_vec, jnp.array([jnp.cos(phi), jnp.sin(phi)]))
        tangential_error = jnp.dot(e_vec, jnp.array([jnp.sin(phi), -jnp.cos(phi)]))

        log_p = -jnp.log(2 * jnp.pi * sigma_r * sigma_t) \
                - (radial_error**2 / (2 * sigma_r**2)) \
                - (tangential_error**2 / (2 * sigma_t**2))
        return log_p

    # vmap over holes
    return jax.vmap(single_point)(
        jnp.arange(len(x_measured)),
        x0_per_hole,
        y0_per_hole,
        alpha_per_hole,
        x_measured,
        y_measured,
    )




def log_likelihood_per_hole_iso(params, x_measured, y_measured, segment_indices):
    x_measured = jnp.asarray(x_measured)
    y_measured = jnp.asarray(y_measured)
    segment_indices = jnp.asarray(segment_indices)

    N, r, sigma = params[:3]
    s = 8
    x_0 = params[3:3+s]
    y_0 = params[3+s:3+2*s]
    alpha = params[3+2*s:3+3*s]

    N = jnp.abs(N)
    r = jnp.abs(r)
    sigma = jnp.maximum(jnp.abs(sigma), 1e-3)

    x0_per_hole = x_0[segment_indices]
    y0_per_hole = y_0[segment_indices]
    alpha_per_hole = alpha[segment_indices]

    def single_point(i, x0_i, y0_i, alpha_i, x_i, y_i):
        phi = (2 * jnp.pi * (i - 1)) / N + alpha_i
        r_vec = jnp.array([r * jnp.cos(phi), r * jnp.sin(phi)])
        e_vec = r_vec + jnp.array([x0_i, y0_i]) - jnp.array([x_i, y_i])
        error_norm = jnp.dot(e_vec, e_vec)

        log_p = -jnp.log(2 * jnp.pi * sigma**2) - (error_norm / (2 * sigma**2))
        return log_p

    return jax.vmap(single_point)(
        jnp.arange(len(x_measured)),
        x0_per_hole,
        y0_per_hole,
        alpha_per_hole,
        x_measured,
        y_measured,
    )


def compute_waic(posterior_samples, loglik_fn, x_measured, y_measured, segment_indices):

    num_samples = posterior_samples["N"].shape[0]
    log_likelihood_matrix = []

    for i in range(num_samples):
        # Stack parameters into a flat vector
        if "sigma_r" in posterior_samples:
            # RT model
            params = jnp.concatenate([
                posterior_samples["N"][i:i+1],
                posterior_samples["r"][i:i+1],
                posterior_samples["sigma_r"][i:i+1],
                posterior_samples["sigma_t"][i:i+1],
                posterior_samples["x0"][i],
                posterior_samples["y0"][i],
                posterior_samples["alpha"][i]
            ])
        else:
            # Isotropic model
            params = jnp.concatenate([
                posterior_samples["N"][i:i+1],
                posterior_samples["r"][i:i+1],
                posterior_samples["sigma"][i:i+1],
                posterior_samples["x0"][i],
                posterior_samples["y0"][i],
                posterior_samples["alpha"][i]
            ])

        log_likelihood_i = loglik_fn(params, x_measured, y_measured, segment_indices)
        log_likelihood_matrix.append(log_likelihood_i)

    log_likelihood_matrix = jnp.stack(log_likelihood_matrix)  # shape: (num_samples, num_holes)

    # Compute WAIC terms
    lppd = jnp.log(jnp.mean(jnp.exp(log_likelihood_matrix), axis=0))
    p_waic = jnp.var(log_likelihood_matrix, axis=0)
    waic = -2 * (jnp.sum(lppd) - jnp.sum(p_waic))

    return float(waic)


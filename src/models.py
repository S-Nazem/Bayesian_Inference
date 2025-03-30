import jax
import jax.numpy as jnp
from jax import jit
import numpy as np


@jit
def nll_jax(params, x_measured, y_measured, segment_indices):
    """JAX-compatible Negative Log-Likelihood function."""

    # Ensure inputs are JAX arrays
    segment_indices = jnp.asarray(segment_indices)  # ✅ Convert segment indices
    x_measured = jnp.asarray(x_measured)  # ✅ Convert measurements
    y_measured = jnp.asarray(y_measured)  # ✅ Convert measurements # Convert to JAX array

    N, r, sigma_r, sigma_t = params[:4]
    s = 8  # Number of sections
    x_0 = params[4:4+s]
    y_0 = params[4+s:4+2*s]
    alpha = params[4+2*s:4+3*s]

    # Ensure parameters stay within valid ranges
    N = jnp.abs(N)
    r = jnp.abs(r)
    sigma_r = jnp.maximum(jnp.abs(sigma_r), 1e-3)  # Prevent zero
    sigma_t = jnp.maximum(jnp.abs(sigma_t), 1e-3)  # Prevent zero

    n = x_measured.shape[0]
    log_likelihood = -n * jnp.log(2 * jnp.pi * sigma_r * sigma_t)

    def single_term(i, log_likelihood):
        j = segment_indices[i]  # ✅ Now JAX-compatible
        phi_ij = (2 * jnp.pi * (i-1)) / N + alpha[j]
        r_ij = jnp.array([r * jnp.cos(phi_ij), r * jnp.sin(phi_ij)])
        # e_ij = r_ij - (jnp.array([x_measured[i], y_measured[i]]) - jnp.array([x_0[j], y_0[j]]))
        e_ij = r_ij + jnp.array([x_0[j], y_0[j]]) - jnp.array([x_measured[i], y_measured[i]])

        radial_error = jnp.dot(e_ij, jnp.array([jnp.cos(phi_ij), jnp.sin(phi_ij)]))
        tangential_error = jnp.dot(e_ij, jnp.array([jnp.sin(phi_ij), -jnp.cos(phi_ij)]))

        return log_likelihood - (radial_error**2 / (2 * sigma_r**2)) - (tangential_error**2 / (2 * sigma_t**2))

    log_likelihood = jax.lax.fori_loop(0, n, single_term, log_likelihood)

    return -log_likelihood  # Negative log-likelihood


@jit
def nll_jax_iso(params, x_measured, y_measured, segment_indices):
    """JAX-compatible Negative Log-Likelihood function for isotropic noise."""

    # Ensure inputs are JAX arrays
    segment_indices = jnp.asarray(segment_indices)
    x_measured = jnp.asarray(x_measured)
    y_measured = jnp.asarray(y_measured)

    N, r, sigma = params[:3]  # Isotropic model has only one sigma
    s = 8  # Number of sections
    x_0 = params[3:3+s]
    y_0 = params[3+s:3+2*s]
    alpha = params[3+2*s:3+3*s]

    # Ensure parameters stay within valid ranges
    N = jnp.abs(N)
    r = jnp.abs(r)
    sigma = jnp.maximum(jnp.abs(sigma), 1e-3)  # Prevent zero

    n = x_measured.shape[0]
    log_likelihood = -n * jnp.log(2 * jnp.pi * sigma**2)  # Isotropic likelihood

    def single_term(i, log_likelihood):
        j = segment_indices[i]  # Get segment index
        phi_ij = ((2 * jnp.pi * (i-1)) / N) + alpha[j]  # Expected angular position
        r_ij = jnp.array([r * jnp.cos(phi_ij), r * jnp.sin(phi_ij)])
        # e_ij = r_ij - (jnp.array([x_measured[i], y_measured[i]]) - jnp.array([x_0[j], y_0[j]]))
        e_ij = r_ij + jnp.array([x_0[j], y_0[j]]) - jnp.array([x_measured[i], y_measured[i]])

        error_norm = jnp.dot(e_ij, e_ij)  # Squared Euclidean distance (isotropic)

        return log_likelihood - (error_norm / (2*sigma**2))

    log_likelihood = jax.lax.fori_loop(0, n, single_term, log_likelihood)

    return -log_likelihood  # Negative log-likelihood
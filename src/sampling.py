import numpy as np
import numpyro
import jax.numpy as jnp
from numpyro import distributions as dist
from models import nll_jax, nll_jax_iso



# def hmc_model(x_measured, y_measured, segment_indices):
#     """
#     Bayesian model for hole locations using NumPyro with optimal initial positions.
#     """

#     N_opt, r_opt, sigma_r_opt, sigma_t_opt = final_params[:4]
#     x0_opt = final_params[4:4+8]
#     y0_opt = final_params[4+8:4+16]
#     alpha_opt = final_params[4+16:4+24]
#     alpha_opt = np.full(8, -147)

#     # Uniform Priors with bounds
#     N = numpyro.sample("N", dist.Uniform(N_opt-20, N_opt+20))
#     r = numpyro.sample("r", dist.Uniform(r_opt-10, r_opt+10))
#     sigma_r = numpyro.sample("sigma_r", dist.Uniform(0.001, 0.1))
#     sigma_t = numpyro.sample("sigma_t", dist.Uniform(0.06, 0.18))

#     x0 = numpyro.sample("x0", dist.Uniform(x0_opt - 20, x0_opt + 20))
#     y0 = numpyro.sample("y0", dist.Uniform(y0_opt - 20, y0_opt + 20))
#     alpha = numpyro.sample("alpha", dist.Uniform(alpha_opt-2, alpha_opt+2))

#     # Ensure parameters are properly reshaped
#     params = jnp.concatenate([
#         jnp.array([N, r, sigma_r, sigma_t]), 
#         x0.flatten(), 
#         y0.flatten(), 
#         alpha.flatten()
#     ])

#     # Compute log-likelihood using JAX function
#     neg_log_likelihood = nll_jax(params, x_measured, y_measured, segment_indices)

#     # Normalize likelihood to avoid numerical instability
#     scaled_neg_log_likelihood = neg_log_likelihood

#     # Apply likelihood to HMC
#     numpyro.factor("likelihood", -scaled_neg_log_likelihood)




def make_hmc_model(final_params):
    def hmc_model(x_measured, y_measured, segment_indices):
        N_opt, r_opt, sigma_r_opt, sigma_t_opt = final_params[:4]
        x0_opt = final_params[4:4+8]
        y0_opt = final_params[4+8:4+16]
        alpha_opt = final_params[4+16:4+24]
        alpha_opt = np.full(8, -147)

        # Priors
        N = numpyro.sample("N", dist.Uniform(N_opt-20, N_opt+20))
        r = numpyro.sample("r", dist.Uniform(r_opt-10, r_opt+10))
        sigma_r = numpyro.sample("sigma_r", dist.Uniform(0.001, 0.1))
        sigma_t = numpyro.sample("sigma_t", dist.Uniform(0.06, 0.18))
        x0 = numpyro.sample("x0", dist.Uniform(x0_opt - 20, x0_opt + 20))
        y0 = numpyro.sample("y0", dist.Uniform(y0_opt - 20, y0_opt + 20))
        alpha = numpyro.sample("alpha", dist.Uniform(alpha_opt - 2, alpha_opt + 2))

        params = jnp.concatenate([
            jnp.array([N, r, sigma_r, sigma_t]),
            x0.flatten(),
            y0.flatten(),
            alpha.flatten()
        ])

        # Use your JAX-based NLL
        neg_log_likelihood = nll_jax(params, x_measured, y_measured, segment_indices)
        numpyro.factor("likelihood", -neg_log_likelihood)

    return hmc_model






# def hmc_model_isotropic(x_measured, y_measured, segment_indices):
#     """
#     Bayesian model for hole locations using NumPyro with optimal initial positions.
#     """

#     N_opt, r_opt, sigma_opt = final_params_iso[:3]
#     x0_opt = final_params_iso[3:3+8]
#     y0_opt = final_params_iso[3+8:3+16]
#     alpha_opt = final_params_iso[3+16:3+24]
#     alpha_opt = np.full(8, -147)

#     # Uniform Priors with bounds
#     N = numpyro.sample("N", dist.Uniform(N_opt-20, N_opt+20))
#     r = numpyro.sample("r", dist.Uniform(r_opt-10, r_opt+10))
#     sigma = numpyro.sample("sigma", dist.Uniform(0.001, 2))

#     x0 = numpyro.sample("x0", dist.Uniform(x0_opt - 20, x0_opt + 20))
#     y0 = numpyro.sample("y0", dist.Uniform(y0_opt - 20, y0_opt + 20))
#     alpha = numpyro.sample("alpha", dist.Uniform(alpha_opt-2, alpha_opt+2))

#     # Ensure parameters are properly reshaped
#     params = jnp.concatenate([
#         jnp.array([N, r, sigma]), 
#         x0.flatten(), 
#         y0.flatten(), 
#         alpha.flatten()
#     ])

#     # Compute log-likelihood using JAX function
#     neg_log_likelihood = nll_jax_iso(params, x_measured, y_measured, segment_indices)

#     # Normalize likelihood to avoid numerical instability
#     scaled_neg_log_likelihood = neg_log_likelihood

#     # Apply likelihood to HMC
#     numpyro.factor("likelihood", -scaled_neg_log_likelihood)



def make_hmc_model_iso(final_params_iso):
    """
    Returns a NumPyro isotropic model function with priors centered on final_params_iso.
    """
    def hmc_model_iso(x_measured, y_measured, segment_indices):
        N_opt, r_opt, sigma_opt = final_params_iso[:3]
        x0_opt = final_params_iso[3:3+8]
        y0_opt = final_params_iso[3+8:3+16]
        alpha_opt = final_params_iso[3+16:3+24]
        # alpha_opt = np.full(8, -147)

        # Priors
        N = numpyro.sample("N", dist.Uniform(N_opt - 20, N_opt + 20))
        r = numpyro.sample("r", dist.Uniform(r_opt - 10, r_opt + 10))
        sigma = numpyro.sample("sigma", dist.Uniform(0.001, 2.0))

        x0 = numpyro.sample("x0", dist.Uniform(x0_opt - 20, x0_opt + 20))
        y0 = numpyro.sample("y0", dist.Uniform(y0_opt - 20, y0_opt + 20))
        alpha = numpyro.sample("alpha", dist.Uniform(alpha_opt - 2, alpha_opt + 2))

        params = jnp.concatenate([
            jnp.array([N, r, sigma]),
            x0.flatten(),
            y0.flatten(),
            alpha.flatten()
        ])

        neg_log_likelihood = nll_jax_iso(params, x_measured, y_measured, segment_indices)
        numpyro.factor("likelihood", -neg_log_likelihood)

    return hmc_model_iso




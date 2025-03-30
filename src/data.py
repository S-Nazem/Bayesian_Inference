import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import optax
from jax import jit, value_and_grad, hessian
from jaxopt import ScipyMinimize
import numpy as np
from models import nll_jax, nll_jax_iso
import pandas as pd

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
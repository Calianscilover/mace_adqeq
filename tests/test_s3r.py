"""Small numerical checks without external checkpoints or a GPU."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from flax.core import unfreeze

from mace_adqeq.qeq import QEqMultiHeadMLP, generate_solve_q_cg, predict_qeq_parameters


class S3RTests(unittest.TestCase):
    def test_split_readout_and_centering(self):
        model = QEqMultiHeadMLP()
        signal = jnp.array([-1., 0., 2.], dtype=jnp.float32)
        x = jnp.zeros((3, 256), dtype=jnp.float32).at[:, 0].set(signal)
        params = unfreeze(model.init(jax.random.PRNGKey(0), x)["params"])
        for trunk in ("chi_trunk", "j_eta_trunk"):
            self.assertEqual(params[f"{trunk}_dense_0"]["kernel"].shape, (256, 64))
            self.assertEqual(params[f"{trunk}_dense_1"]["kernel"].shape, (64, 64))

        for key, scale in (("chi", 1.), ("hardness", 2.), ("eta", -1.)):
            skip = params[f"{key}_skip"]
            skip["kernel"] = skip["kernel"].at[0, 0].set(scale)
        base = jnp.ones(3)
        values = predict_qeq_parameters(model, params, x, base, 5 * base, .6 * base)
        u = 2 * np.tanh(signal)
        np.testing.assert_allclose(values["chi"], 1 + (u - u.mean()), atol=1e-6)
        np.testing.assert_allclose(values["hardness"], 5 * np.exp(.15 * np.tanh(2 * signal)), rtol=1e-6)
        np.testing.assert_allclose(values["eta"], .6 * np.exp(-.15 * np.tanh(signal)), rtol=1e-6)

    def test_projected_cg_preserves_nonzero_total_charge(self):
        def energy(q, positions, box, pairs, eta, chi, hardness):
            return jnp.dot(q, chi + 0.5 * hardness * q)

        solve = generate_solve_q_cg(energy, tol=1e-10)
        initial = jnp.array([.5, -.25, .75], dtype=jnp.float64)
        chi = jnp.array([2., 4., 5.])
        hardness = jnp.array([7., 12., 10.])
        q = solve(initial, None, None, None, jnp.ones(3), chi, hardness)
        mu = (initial.sum() + (chi / hardness).sum()) / (1 / hardness).sum()
        np.testing.assert_allclose(q, (mu - chi) / hardness, atol=1e-10, rtol=0)
        np.testing.assert_allclose(q.sum(), initial.sum(), atol=1e-12, rtol=0)

# Copyright 2026 The GPflow Contributors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Any

import numpy as np
import pytest
import tensorflow as tf
import tensorflow_probability as tfp
from numpy.testing import assert_allclose

import gpflow
from gpflow.base import AnyNDArray
from gpflow.config import Config, as_context, default_float
from gpflow.likelihoods import Ordinal


@pytest.mark.parametrize(
    "bin_edges", [np.array([0.0]), np.array([-1.5, -0.5, 0.5, 1.5]), np.arange(-3.0, 4.0)]
)
@pytest.mark.parametrize("sigma", [0.5, 1.0, 2.5])
@pytest.mark.parametrize("float_type", [np.float32, np.float64])
def test_ordinal_probabilities_sum_to_one(
    bin_edges: AnyNDArray, sigma: float, float_type: Any
) -> None:
    """Class probabilities from `_make_phi` and `exp(log_prob)` must sum to 1 and agree."""
    with as_context(Config(float=float_type)):
        lik = Ordinal(bin_edges)
        lik.sigma.assign(sigma)
        f_arr = np.array([-50.0, -10.0, -2.0, -0.5, 0.0, 0.5, 2.0, 10.0, 50.0])[:, None]
        F = tf.constant(f_arr, dtype=default_float())
        X = tf.zeros_like(F)
        phi = lik._make_phi(F).numpy()
        lps = [lik.log_prob(X, F, tf.fill(F.shape, k)).numpy() for k in range(lik.num_bins)]
        probs = np.exp(np.stack(lps, axis=-1))
        atol = 1e-6 if float_type is np.float32 else 1e-12
        assert_allclose(np.sum(phi, axis=-1), 1.0, atol=atol, rtol=0.0)
        assert_allclose(np.sum(probs, axis=-1), 1.0, atol=atol, rtol=0.0)
        assert_allclose(probs, phi, atol=atol, rtol=0.0)
        assert np.all(phi >= 0.0)


@pytest.mark.parametrize("bin_edges", [np.array([-1.5, -0.5, 0.5, 1.5]), np.arange(-3.0, 4.0)])
def test_ordinal_predict_log_density_sums_to_one_and_matches_analytic(
    bin_edges: AnyNDArray,
) -> None:
    """Predictive probabilities must sum to 1 and match the Gaussian-convolved probit CDF."""
    lik = Ordinal(bin_edges)
    lik.sigma.assign(0.8)
    X = tf.zeros((6, 1), dtype=default_float())
    Fmu = tf.constant([[-4.0], [-1.2], [0.0], [0.7], [2.5], [6.0]], dtype=default_float())
    Fvar = tf.constant([[0.2], [0.5], [1.0], [0.3], [0.8], [0.4]], dtype=default_float())
    lps = [
        lik.predict_log_density(X, Fmu, Fvar, tf.fill(Fmu.shape, k)).numpy()
        for k in range(lik.num_bins)
    ]
    pred_probs = np.exp(np.stack(lps, axis=-1))
    assert_allclose(np.sum(pred_probs, axis=-1), 1.0, atol=1e-12, rtol=0.0)

    normal = tfp.distributions.Normal(tf.cast(0.0, tf.float64), tf.cast(1.0, tf.float64))
    cdf = normal.cdf((tf.cast(bin_edges, tf.float64) - Fmu) / tf.sqrt(tf.square(lik.sigma) + Fvar))
    cdf_np = cdf.numpy()
    expected = np.concatenate([cdf_np, np.ones((6, 1))], axis=1) - np.concatenate(
        [np.zeros((6, 1)), cdf_np], axis=1
    )
    assert_allclose(pred_probs, expected, atol=1e-4, rtol=1e-4)


def test_ordinal_conditional_moments() -> None:
    """Conditional mean and variance must match exact analytical moments without jitter bias."""
    lik = Ordinal(np.array([-2.0, -1.0, 0.0, 1.0, 2.0]))
    F = tf.constant([[-20.0], [0.0], [20.0]], dtype=default_float())
    X = tf.zeros_like(F)
    mean = lik.conditional_mean(X, F).numpy().ravel()
    var = lik.conditional_variance(X, F).numpy().ravel()
    assert_allclose(mean, [0.0, 2.5, 5.0], atol=1e-12, rtol=0.0)
    assert_allclose([var[0], var[2]], [0.0, 0.0], atol=1e-12, rtol=0.0)
    assert np.all(var >= 0.0)

    binary = Ordinal(np.array([0.0]))
    F_bin = tf.constant([[-2.0], [-0.3], [0.0], [1.4]], dtype=default_float())
    X_bin = tf.zeros_like(F_bin)
    normal = tfp.distributions.Normal(tf.cast(0.0, tf.float64), tf.cast(1.0, tf.float64))
    p1 = normal.cdf(F_bin).numpy()
    assert_allclose(binary.conditional_mean(X_bin, F_bin).numpy(), p1, atol=1e-12)
    assert_allclose(binary.conditional_variance(X_bin, F_bin).numpy(), p1 * (1.0 - p1), atol=1e-12)


@pytest.mark.parametrize("float_type", [np.float32, np.float64])
def test_ordinal_log_prob_gradients_finite_and_accurate(float_type: Any) -> None:
    """Log-prob gradients w.r.t. F and sigma must stay finite in tails and match FD."""
    with as_context(Config(float=float_type)):
        lik = Ordinal(np.array([-2.0, -1.0, 0.0, 1.0, 2.0]))
        lik.sigma.assign(1.2)
        f_arr = np.array([-50.0, -5.0, -1.5, 0.0, 0.5, 5.0, 50.0])[:, None]
        f_vals = tf.constant(f_arr, dtype=default_float())
        x_vals = tf.zeros_like(f_vals)
        eps = 1e-6 if float_type is np.float64 else 1e-3
        tol = 1e-5 if float_type is np.float64 else 2e-2
        for k in range(lik.num_bins):
            y_k = tf.fill(f_vals.shape, k)
            with tf.GradientTape() as tape:
                tape.watch(f_vals)
                lp = lik.log_prob(x_vals, f_vals, y_k)
            grad_f, grad_sigma = tape.gradient(lp, [f_vals, lik.sigma.unconstrained_variable])
            assert np.all(np.isfinite(lp.numpy()))
            assert np.all(np.isfinite(grad_f.numpy()))
            assert np.isfinite(grad_sigma.numpy())
            if k == 2:
                assert grad_f.numpy()[-1, 0] < -1.0
            fd_f = (
                lik.log_prob(x_vals, f_vals + eps, y_k).numpy()
                - lik.log_prob(x_vals, f_vals - eps, y_k).numpy()
            )[1:-1, None] / (2.0 * eps)
            assert_allclose(grad_f.numpy()[1:-1], fd_f, rtol=tol, atol=tol)


def test_ordinal_empty_bin_edges() -> None:
    """Single-bin Ordinal likelihood (empty bin_edges) yields prob 1 and zero gradients."""
    lik = Ordinal(np.array([], dtype=np.float64))
    F = tf.constant([[-3.0], [0.0], [3.0]], dtype=default_float())
    X, Y = tf.zeros_like(F), tf.zeros(F.shape, dtype=tf.int32)
    with tf.GradientTape() as tape:
        tape.watch(F)
        lp = lik.log_prob(X, F, Y)
    grad_f, grad_sigma = tape.gradient(lp, [F, lik.sigma.unconstrained_variable])
    assert_allclose(lp.numpy(), 0.0, atol=1e-12)
    assert_allclose(lik._make_phi(F).numpy(), 1.0, atol=1e-12)
    assert_allclose(lik.conditional_mean(X, F).numpy(), 0.0, atol=1e-12)
    assert_allclose(lik.conditional_variance(X, F).numpy(), 0.0, atol=1e-12)
    assert_allclose(grad_f.numpy(), 0.0, atol=1e-12)
    assert grad_sigma is None or np.allclose(grad_sigma.numpy(), 0.0, atol=1e-12)


def test_ordinal_vgp_predict_log_density_sums_to_one() -> None:
    """End-to-end regression test for #2117: VGP Ordinal predictive probabilities sum to 1."""
    X = np.linspace(0.0, 1.0, 16)[:, None]
    Y = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 3, 2, 1, 1, 0, 0], dtype=np.float64)[:, None]
    model = gpflow.models.VGP((X, Y), gpflow.kernels.Matern32(), Ordinal(np.linspace(-1.5, 1.5, 4)))
    gpflow.optimizers.Scipy().minimize(
        model.training_loss, model.trainable_variables, options=dict(maxiter=20)
    )
    Xtest = np.linspace(0.0, 1.0, 25)[:, None]
    lps = [model.predict_log_density((Xtest, np.full_like(Xtest, k))).numpy() for k in range(5)]
    assert_allclose(np.sum(np.exp(np.stack(lps, axis=0)), axis=0), 1.0, atol=1e-12, rtol=0.0)
